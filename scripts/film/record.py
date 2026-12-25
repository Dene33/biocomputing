import json
import multiprocessing as mp
import pickle
import sys
from collections import deque

import numpy as np

from pace import OUT, ROOT

sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

FIX = {0: (1.0, -0.6, 1.0), 1: (1.0, 0.0, 1.5)}
CHIPS = range(6, 18)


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


def study1(arm, rep, chip):
    return one(f"app2_confirm_v2/jobs/app2c_{arm}_std{rep}_s{chip}_*.json")


def jobs():
    block = one("app1_confirm_v2/jobs/app1_coached_s11_*.json")["blocks"][0]
    for t in range(5):
        x = block["trials"][t]
        meta = dict(cond=block["cond"], ch=x["chip_choice"], z=x["chip_z"], target=block["target"])
        yield ("s2", "coached", 11, t), "coached", (block["cond"], x["chip_choice"], x["push_seed"]), x["survived_s"], meta
    chip, episode = 14, 3
    for arm in ("live_plastic", "stdp_off"):
        r = study1(arm, 0, chip)
        rare = [e for e in r["online_events"][150:] if e["is_dev"]]
        six = [rare[(episode * 6 + i) % len(rare)] for i in range(6)]
        hits = [e["chip_z_all7"] > r["thr_fa15_all7"] for e in six]
        yield ("s1", arm, chip, episode), "alarmed", (hits, 40000 + 100 * chip + episode), r["reflex_surv_s"][episode], {}


def replies(arm="live_plastic"):
    runs = [study1(arm, k, c)["online_events"] for c in CHIPS for k in (0, 1)]
    return {str(kind): [float(np.mean([sum(e["raw_all7"]) for r in runs for e in r[i:i + 30] if e["is_dev"] == kind]))
                        for i in range(0, 300, 30)] for kind in (0, 1)}


def main():
    with mp.get_context("fork").Pool(2, start) as pool:
        runs = dict(pool.map(replay, list(jobs()), chunksize=1))
        pool.close()
        pool.join()
    wrong = [k for k, r in runs.items() if abs(r["surv"] - r["saved"]) > 0.011]
    assert not wrong, f"replayed runs differ from the saved ones: {wrong}"
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(runs | dict(reply=replies()), open(OUT / "episodes.pkl", "wb"))
    print(f"{len(runs)} robot runs replayed; each falls at the saved time")


if __name__ == "__main__":
    main()
