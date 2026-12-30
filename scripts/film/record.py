import json
import multiprocessing as mp
import pickle
import sys
from collections import deque

import numpy as np

from pace import OUT, ROOT

sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

FIX = {0: (1.0, -0.6, 1.0), 1: (1.0, 0.0, 1.5)}
CHIPS = range(18, 30)


def start():
    import adaptation_slot as AS

    AS._init()


def new_run(condition, seed):
    import adaptation_slot as AS

    from biocompute.train.tasks import make_task

    env, task = AS.env_for(condition), make_task("stand_push", 20.0, seed=int(seed))
    env.reset()
    return AS, env, AS._E["teacher"], task


def finish(env, poses, pushes):
    fell = env.fell_at
    return dict(q=np.array(poses, np.float32), push=pushes, surv=float(fell if fell >= 0 else 20.0))


def coached(condition, choice, seed, tail=1.4):
    AS, env, teacher, task = new_run(condition, seed)
    if kg := AS.CONDITIONS[condition].get("payload"):
        env.robot.model.body_mass[env.pelvis] += kg
    legs, bend, imu = FIX[choice]
    delay, poses, pushes, stop = deque([np.zeros(23, np.float32)]), [], [], None
    for s in range(1000):
        if (f := task.push_fn(s * env.dt)) is not None and stop is None:
            env.push(f)
            pushes.append((s, f.tolist()))
        poses.append(env.data.qpos.copy())
        o = env.observe()
        if imu != 1.0:
            o = o.copy()
            o[0:5] *= imu
        a = teacher(o)
        a[AS.LEGS] *= legs
        a[AS.KNEES] += bend * AS.KNEE_SIGN
        delay.append(a.astype(np.float32))
        if env.step(delay.popleft()).fell and stop is None:
            stop = s + int(tail / env.dt)
        if stop is not None and s >= stop:
            break
    return finish(env, poses, pushes)


def alarmed(hits, seed, tail=1.4):
    _, env, teacher, task = new_run("nominal", seed)
    delay, poses, pushes, stop = deque([np.zeros(23, np.float32)]), [], [], None
    due = active = None
    for s in range(1000):
        if (f := task.push_fn(s * env.dt)) is not None and stop is None:
            env.push(f)
            hit = bool(hits[len(pushes) % len(hits)])
            pushes.append((s, f.tolist(), hit))
            if hit:
                due = s + 2
        if due is not None and s >= due:
            active, due = 0, None
        poses.append(env.data.qpos.copy())
        o = env.observe()
        a = np.zeros(23, np.float32)
        if active is not None:
            a = teacher(o)
            active = None if active + 1 >= 75 else active + 1
        delay.append(np.asarray(a, np.float32))
        if env.step(delay.popleft()).fell and stop is None:
            stop = s + int(tail / env.dt)
        if stop is not None and s >= stop:
            break
    return finish(env, poses, pushes)


def replay(job):
    key, kind, args, saved, meta = job
    run = (coached if kind == "coached" else alarmed)(*args)
    return key, run | dict(saved=saved, meta=meta)


def one(pattern):
    return json.loads(next((ROOT / "outputs").glob(pattern)).read_text())


def jobs():
    block = one("app1_confirm_v2/jobs/app1_coached_s11_*.json")["blocks"][0]
    for t in range(5):
        x = block["trials"][t]
        meta = dict(cond=block["cond"], ch=x["chip_choice"], z=x["chip_z"], target=block["target"])
        yield ("s2", "coached", 11, t), "coached", (block["cond"], x["chip_choice"], x["push_seed"]), x["survived_s"], meta
    chip, episode = 14, 3
    r = one(f"app2_confirm_v2/jobs/app2c_live_plastic_std0_s{chip}_*.json")
    rare = [e for e in r["online_events"][150:] if e["is_dev"]]
    six = [rare[(episode * 6 + i) % len(rare)] for i in range(6)]
    hits = [e["chip_z_all7"] > r["thr_fa15_all7"] for e in six]
    yield ("s1", chip, episode), "alarmed", (hits, 40000 + 100 * chip + episode), r["reflex_surv_s"][episode], {}


def replies():
    runs = [r for c in CHIPS for r in one(f"v3_suite/exp1_transplant/jobs/v3_exp1_s{c}_*.json")["online_events"].values()]
    return {str(kind): [float(np.mean([np.mean(e["raw_all7"]) for r in runs for e in r[i:i + 30] if e["is_dev"] == kind]))
                        for i in range(0, 300, 30)] for kind in (0, 1)}


def nearest_link(pos, pre, post, cell, spot, stop_um):
    mine = post[pre == cell]
    p, v = pos[cell], pos[mine] - pos[cell]
    size = np.linalg.norm(v, axis=1)
    along = np.minimum(np.maximum(((spot - p) * v).sum(1) / size**2, 0), np.maximum(0, (size - stop_um) / size))
    gap = np.linalg.norm(p + along[:, None] * v - spot, axis=1)
    return int(mine[gap.argmin()]), float(gap.min())


def twin(rest_s=80, warm_s=30, isi_s=4):
    import torch
    import v3_common as V

    culture, plate = V.S19.configs_of(V.ARM_PARAMS, wells=4, seed=V.DEV_SEED)
    dev = V.SimulatedBiocomputer(culture, plate, keep_raster=True)
    c, n = dev.culture, culture.n_neurons
    pick = np.random.default_rng(1)
    exc, ib = c.excitatory[:n].cpu().numpy(), c.ib_mask[:n].cpu().numpy() > 0
    some = lambda m, k: np.sort(pick.choice(np.flatnonzero(m), k, replace=False))  # noqa: E731
    watch = np.r_[some(exc & ~ib, 60), some(exc & ib, 60), some(~exc, 30)]
    idx, volts, held, hit = torch.as_tensor(watch, device=c.device), [], [], []
    step, fired = c.substep, dev.mea.axon_fired

    def watched(i_ext=None):
        out = step(i_ext)
        volts.append(c.v[idx].clone())
        held.append(c.ib_p[idx].clone())
        return out

    def seen(amps):
        out = fired(amps)
        hit.append(out[0].cpu().numpy())
        return out

    for _ in range(warm_s):
        dev.step(1000.0)
    c.substep, dev.mea.axon_fired = watched, seen
    when, who, heard_t, heard_ch, t0 = [], [], [], [], c.t_ms
    sent = []
    for sec in range(rest_s + 8 * isi_s):
        if sec >= rest_s and (sec - rest_s) % isi_s == 0:
            e = (sec - rest_s) // isi_s
            dev.stimulate([e], [100.0], [400.0 / V.S1.F.MAX_PC])
            sent.append(sec * 1000.0 + 100.0)
        now, block = c.t_ms - t0, dev.step(1000.0)
        s, k = dev.last_raster[:, :n].nonzero(as_tuple=True)
        when.append((now + s.cpu().numpy() * dev.dt).astype(np.float32))
        who.append(k.cpu().numpy().astype(np.uint16))
        own = block.channels < 8
        heard_t.append((now + block.times_ms[own]).astype(np.float32))
        heard_ch.append(block.channels[own].astype(np.uint8))
    m = ((c.pre < n) & (c.post < n)).cpu().numpy()
    pre, post, pos = c.pre.cpu().numpy()[m], c.post.cpu().numpy()[m], c.pos[:n].cpu().numpy()
    spots = np.c_[dev.mea.xy[:8], np.zeros(8)]
    lit = [np.flatnonzero(h[e]) for e, h in enumerate(hit)]
    route = [[nearest_link(pos, pre, post, k, spots[e], plate.axon_term_um)[0] for k in ks] for e, ks in enumerate(lit)]
    volts, held = torch.stack(volts).cpu().numpy(), torch.stack(held).cpu().numpy()
    calm, holds = np.arange(60), 60 + np.arange(60)
    best = np.r_[calm[np.argsort((volts[1:, calm] - volts[:-1, calm] < -8).sum(0))[-8:]], holds[held[:, holds].max(0).argsort()[-8:]]]
    np.savez_compressed(
        OUT / "twin.npz",
        pos=pos, cluster=c.cluster[:n].numpy(), exc=exc, ib=ib, spots=spots, pre=pre.astype(np.uint16),
        post=post.astype(np.uint16), t=np.concatenate(when), cell=np.concatenate(who), heard_t=np.concatenate(heard_t),
        heard_ch=np.concatenate(heard_ch), watch=watch[best], volts=volts[:, best].astype(np.float16),
        held=held[:, best].astype(np.float16), sent=np.array(sent), rest_ms=rest_s * 1000.0,
        **{f"lit{e}": np.c_[ks, r] for e, (ks, r) in enumerate(zip(lit, route))},
    )
    print(f"twin: {rest_s} s of rest and 8 pulses, {len(np.concatenate(who))} spikes of {n} cells")


def early(name="stand_push_mea_grid256_s0", tail=1.6):
    from biocompute.loop import run_episode
    from biocompute.robot.asimov import AsimovEnv
    from biocompute.robot.teacher import Teacher
    from biocompute.train import dagger
    from biocompute.train.setup import Setup, build
    from biocompute.train.tasks import make_task

    saved = one(f"reservoir/{name}/summary.json")
    a = saved["args"]
    env, task = AsimovEnv(), make_task(a["task"], a["seconds"], seed=a["seed"])
    seen = dagger.teacher_observations(env, Teacher(), [task], seconds=a["seconds"])
    ctrl = build(Setup(**{k: tuple(v) if isinstance(v, list) else v for k, v in saved["setup"].items()}), seen)
    ctrl.readout = pickle.loads((ROOT / f"outputs/reservoir/{name}/readout.pkl").read_bytes())
    dagger.warm_up(ctrl)
    task, poses = make_task(a["task"], a["seconds"], seed=100), []
    run = run_episode(env, ctrl, 5.0, task.command_fn, latency_steps=a["latency"], stop_on_fall=False,
                      on_step=lambda step, e, c: poses.append(e.data.qpos.copy()))
    assert 0 < run.fell_at < 3.0, f"the early controller did not fall before the first shove: {run.fell_at}"
    print(f"early controller: falls after {run.fell_at:.1f} s, on file {saved['eval'][0]['survived_s']:.1f} s")
    return dict(q=np.array(poses[:int((run.fell_at + tail) / env.dt)], np.float32), push=[], surv=run.fell_at, meta={})


def robot():
    with mp.get_context("fork").Pool(2, start) as pool:
        runs = dict(pool.map(replay, list(jobs()), chunksize=1))
        pool.close()
        pool.join()
    wrong = [k for k, r in runs.items() if abs(r["surv"] - r["saved"]) > 0.011]
    assert not wrong, f"replayed runs differ from the saved ones: {wrong}"
    pickle.dump(runs | dict(reply=replies(), early=early()), open(OUT / "episodes.pkl", "wb"))
    print(f"{len(runs)} robot runs replayed; each falls at the saved time")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    robot()
    twin()


if __name__ == "__main__":
    main()
