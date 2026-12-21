from __future__ import annotations

import argparse
import json
import pickle
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import closed_loop_vestibular as clv  # noqa: E402
import drift_organoid as D  # noqa: E402
import stage1_v2 as S1  # noqa: E402
import stage2b_polish_v2 as S2B  # noqa: E402
import tier1_v2 as T1  # noqa: E402
import tier2_v2 as T2  # noqa: E402
import tier2_opt1_v2 as TO1  # noqa: E402

from biocompute.interface.decoders import LinearReadout, SpikeFeatures  # noqa: E402
from biocompute.interface.encoders import Encoder, ObsNormalizer  # noqa: E402
from biocompute.runguard import Guard, job_key  # noqa: E402

BUDGET_H = 1.2
ARM_NAME = "b2_a6_mid"
ARM_PARAMS = dict(S2B.B2_BASE)
DEAD_PARAMS = dict(S2B.B2_BASE) | {"w_ee_ns": 0.0, "w_ei_ns": 0.0, "w_ie_ns": 0.0, "w_ii_ns": 0.0}
PLAST_CFG = dict(TO1.PLAST_OPT1["rev_mir_is3"])
SEED_BASE = 9500
PROTO_MAP = dict(T2.PROTO_MAP)
SMOKE_MAP = dict(T2.SMOKE_MAP)
SETUPS = {
    "live_50hz": dict(dead=False, slots=(0.0,)),
    "dead_50hz": dict(dead=True, slots=(0.0,)),
    "live_200hz": dict(dead=False, slots=(0.0, 5.0, 10.0, 15.0)),
}
ARMS = {
    "live_50hz_edit": dict(setup="live_50hz", teacher="edit", stim=True, plastic=False),
    "live_50hz_plastic_edit": dict(setup="live_50hz", teacher="edit", stim=True, plastic=True),
    "live_50hz_plain": dict(setup="live_50hz", teacher="plain", stim=True, plastic=False),
    "live_200hz_edit": dict(setup="live_200hz", teacher="edit", stim=True, plastic=False),
    "dead_50hz_edit": dict(setup="dead_50hz", teacher="edit", stim=True, plastic=False),
    "silenced": dict(setup="live_50hz", teacher="edit", stim=False, plastic=False),
    "ideal_imu": dict(setup=None, teacher="plain", stim=False, plastic=False),
    "zero_action": dict(setup=None, teacher=None, stim=False, plastic=False),
}
PROTO_4B = dict(
    data="outputs/probe/teacher_data_20k.pkl", replay_steps=0, seconds=20.0, n_seeds=40,
    seed_base=SEED_BASE, warm_s=10.0, chunk_ms=1000.0, encoder_gain=0.5, spread=1.0,
    bins=2, taus_ms=(40.0, 160.0), preroll=5, warm_obs=50, dish_seed=0,
)
SMOKE_4B = dict(
    data="outputs/probe/teacher_data_20k.pkl", replay_steps=300, seconds=1.0, n_seeds=2,
    seed_base=SEED_BASE, warm_s=1.0, chunk_ms=500.0, encoder_gain=0.5, spread=1.0,
    bins=2, taus_ms=(40.0, 160.0), preroll=2, warm_obs=5, dish_seed=0,
)
RULE = dict(
    twin="Frozen Digital Twin v2.0 (b2_a6_mid + rev_mir_05, fs8_v2 4 organoids x 8 ch = 32 electrodes, zero retuning)",
    task="Application #4B — Track A Vestibular Relay (A1b affine edit + continuous live rev_mir_05 plasticity) ported "
         "from unrealistic v1 (gpu_20k, grid256 1x32, plasticity OFF) to hardware-realistic FinalSpark Digital Twin v2.0 "
         "on 40 fresh live MuJoCo Asimov 1 stand_push seeds (9500-9539, 20 s, 120-200 N pushes)",
    controls="live_50hz_edit vs live_50hz_plastic_edit (continuous non-reset rev_mir_05 across all 40 eps) vs "
             "live_50hz_plain vs live_200hz_edit (exact A1b 200 Hz pulse schedule) vs dead_50hz_edit (CNQX+APV w=0) "
             "vs silenced vs ideal_imu vs zero_action",
    gates="a1_v2_pass: live_50hz_edit (or live_200hz_edit) >= 34/40 full 20 s runs with silenced = 0/40; "
          "synaptic_necessity: live held-out R2 and survival strictly exceed dead (testing whether v1's dead>=live was "
          "a direct-current field artifact); plastic_stable: 0 runaways and finite bounded weights across 40 continuous "
          "episodes under rev_mir_05",
    cap_h=BUDGET_H,
)


def setup_stem(sname: str, pz: dict, model: dict) -> str:
    sp = SETUPS[sname]
    return job_key(f"app4b_setup_{sname}", {
        "params": DEAD_PARAMS if sp["dead"] else ARM_PARAMS, "slots": list(sp["slots"]),
        "data": pz["data"], "replay_steps": pz["replay_steps"], "warm_s": pz["warm_s"],
        "gain": pz["encoder_gain"], "spread": pz["spread"], "bins": pz["bins"],
        "taus": list(pz["taus_ms"]), "dish_seed": pz["dish_seed"], "model": model,
    })


def arm_stem(aname: str, pz: dict, model: dict) -> str:
    sp = ARMS[aname]
    return job_key(f"app4b_arm_{aname}", {
        "setup": setup_stem(sp["setup"], pz, model) if sp["setup"] else None,
        "arm": sp, "plast": PLAST_CFG if sp["plastic"] else None,
        "seconds": pz["seconds"], "n_seeds": pz["n_seeds"], "seed_base": pz["seed_base"],
    })


class V2Dish:
    def __init__(self, dev, enc: Encoder, feat: SpikeFeatures):
        self.device, self.encoder, self.features = dev, enc, feat
        self.last_block = None

    def reset_readout_state(self) -> None:
        self.encoder.reset()
        self.features.reset()

    def sense(self, obs: np.ndarray, stimulate: bool = True) -> np.ndarray:
        if stimulate:
            ch, tt, aa = self.encoder.pulses(obs, 20.0)
            if len(ch):
                self.device.stimulate(ch, tt, aa)
        b = self.device.step(20.0)
        self.last_block = b
        return self.features(b)


def build_v2_dish(sname: str, O: np.ndarray, pz: dict, model: dict):
    sp = SETUPS[sname]
    params = DEAD_PARAMS if sp["dead"] else ARM_PARAMS
    dev, wpack = S2B.build_dev_params(params, pz["dish_seed"], pz["warm_s"], pz["chunk_ms"], model)
    enc = Encoder(np.arange(dev.n_channels), mode="amplitude", slots_ms=sp["slots"],
                  normalizer=ObsNormalizer.fit(O), gain=pz["encoder_gain"], seed=pz["dish_seed"])
    enc.fit_axis(O, range(6), spread=pz["spread"])
    feat = SpikeFeatures(dev.mea.alive_channels, bins=pz["bins"], taus_ms=pz["taus_ms"])
    return V2Dish(dev, enc, feat), wpack


def eval_setup(sname: str, pz: dict, model: dict, out: Path) -> dict:
    st = setup_stem(sname, pz, model)
    p_pkl = out / "jobs" / f"{st}.pkl"
    p_json = out / "jobs" / f"{st}.json"
    if p_pkl.exists() and p_json.exists():
        return json.loads(p_json.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"app4b:setup:{sname}", out / "heartbeat")
    O = clv.load_replay(pz["data"], pz["replay_steps"])
    dish, _ = build_v2_dish(sname, O, pz, model)
    dev, cu = dish.device, dish.device.culture
    n = len(O)
    F = np.zeros((n, dish.features.dim), np.float32)
    w_ref = cu.w.clone()
    for i in range(n):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} at step {i}/{n}")
        F[i] = dish.sense(O[i], stimulate=True)
        if g.due():
            g.check(bool(torch.isfinite(cu.v).all() and torch.equal(cu.w, w_ref)), "setup state bad")
            g.beat(i + 1, n, phase="replay")
    C = F.shape[1] // 4
    cols = 3 * C
    zero_rows = float((F[:, :2 * C].sum(1) == 0).mean())
    T = O[:, :6]
    ep_start = [i for i in range(1, n) if np.abs(O[i, 9:55] - O[i - 1, 9:55]).max() > 0.5]
    split = min(ep_start, key=lambda i: abs(i - 0.8 * n)) if ep_start else int(0.8 * n)
    if not 0.6 * n <= split <= 0.9 * n:
        split = int(0.8 * n)
    ro = LinearReadout(cols, 6)
    cv = ro.fit_cv(F[:split, :cols], T[:split], alphas=np.logspace(-1, 5, 13), standardize_y=True)
    P = clv.rebuild_grav_z(ro.predict(F[split:, :cols]))
    held = clv.channel_stats(T[split:], P)
    stand = clv.standing_imu()
    held_stand = clv.channel_stats(T[split:], P, center=stand)
    rate = float((F[:, :2 * C] ** 2).sum(1).mean() / C / 0.02)
    aff_g, aff_a = held_stand.get("gain"), held_stand.get("intercept")
    edit_valid = bool(aff_g is not None and all(x is not None and 0.05 < x < 1.5 for x in aff_g))
    if not edit_valid:
        aff_g, aff_a = [1.0] * 5, [0.0] * 5
    obs0 = clv.standing_obs()
    for _ in range(pz["warm_obs"]):
        dish.sense(obs0, stimulate=True)
    row = {
        "kind": "setup", "setup": sname, "stem": st, "replay_steps": n, "split": int(split),
        "channels": int(C), "cols": int(cols), "alpha": float(cv["alpha"]),
        "cv_r2_train": round(float(cv["val_r2"]), 4), "mean_rate_hz": round(rate, 2),
        "zero_rows": round(zero_rows, 4), "held_out": held, "held_out_at_stand": held_stand,
        "edit_valid": edit_valid, "affine_gain": aff_g, "affine_icpt": aff_a,
        "stand_imu": np.round(stand, 5).tolist(), "wall_s": round(time.time() - t0, 1),
    }
    blob = {
        "row": row, "readout": {k: getattr(ro, k) for k in ("W", "mean", "std", "y_mean", "y_std")},
        "warm": dev.state(), "obs0": obs0, "cols": cols,
    }
    p_pkl.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = p_pkl.with_suffix(".tmp")
    tmp_p.write_bytes(pickle.dumps(blob))
    tmp_p.replace(p_pkl)
    clv.write_json(p_json, row)
    g.beat(n, n, force=True, wall_s=row["wall_s"], rate=row["mean_rate_hz"], r2=str(held.get("r2")))
    on_gpu = cu.device.type == "cuda"
    del dish, dev, cu, F
    if on_gpu:
        torch.cuda.empty_cache()
    return row


def eval_arm(aname: str, pz: dict, pz_map: dict, model: dict, out: Path) -> dict:
    from biocompute.loop import run_episode
    from biocompute.robot.asimov import AsimovEnv
    from biocompute.train.tasks import make_task

    st = arm_stem(aname, pz, model)
    p_json = out / "jobs" / f"{st}.json"
    if p_json.exists():
        return json.loads(p_json.read_text())
    sp = ARMS[aname]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"app4b:arm:{aname}", out / "heartbeat")
    env = AsimovEnv()
    dish = readout = cu = w_ref = wpack = None
    cols, obs0, gain, icpt, warm, center = 0, clv.standing_obs(), None, None, None, None
    rest_hz = 2.0
    if sp["setup"] is not None:
        blob = pickle.loads((out / "jobs" / f"{setup_stem(sp['setup'], pz, model)}.pkl").read_bytes())
        O = clv.load_replay(pz["data"], pz["replay_steps"])
        dish, wpack = build_v2_dish(sp["setup"], O, pz, model)
        cu = dish.device.culture
        readout = LinearReadout(blob["cols"], 6)
        for k, v in blob["readout"].items():
            setattr(readout, k, v)
        cols, obs0, warm = blob["cols"], blob["obs0"], blob["warm"]
        if sp["teacher"] == "edit":
            gain, icpt = blob["row"]["affine_gain"], blob["row"]["affine_icpt"]
        center = blob["row"].get("stand_imu")
        dish.device.load_state(warm)
        if sp["plastic"]:
            mp, targets = S2B.load_map_p(out, ARM_NAME, ARM_PARAMS, pz["dish_seed"], pz_map, model)
            rest_hz = max(float(np.mean(mp["rest_hz_per_organoid"])), 0.1)
            cu.plasticity = TO1.make_opt1_rules(PLAST_CFG, cu, targets.to(cu.device))
        else:
            cu.plasticity = None
            w_ref = cu.w.clone()
    W = None if sp["teacher"] is None else (
        clv.teacher_weights(gain, icpt) if sp["teacher"] == "edit" else clv.teacher_weights(None)
    )
    ctl = clv.VestibularController(dish, readout, cols, W, sp["stim"], obs0)
    seeds = list(range(pz["seed_base"], pz["seed_base"] + pz["n_seeds"]))
    episodes = []
    runaways = 0
    weight_trace = []
    for si, sd in enumerate(seeds):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} at ep {si}/{len(seeds)}")
        if dish is not None and not sp["plastic"]:
            dish.device.load_state(warm)
            cu.torch_gen.manual_seed(7 * sd + 1)
            dish.device.mea.gen.manual_seed(7 * sd + 2)
        task = make_task("stand_push", pz["seconds"], seed=sd)
        ep = run_episode(env, ctl, pz["seconds"], task.command_fn, push_fn=task.push_fn, clip=1e6)
        survived = float(ep.fell_at) if ep.fell_at >= 0 else float(pz["seconds"])
        erow = {
            "seed": sd, "survived_s": round(survived, 2), "full": bool(ep.fell_at < 0), "steps": int(ep.steps),
        }
        if dish is not None:
            rate_ep = ctl.spikes / len(dish.features.channels) / max(ep.steps * 0.02, 0.02)
            erow["rate_hz"] = round(float(rate_ep), 2)
            if not sp["plastic"]:
                g.check(bool(torch.equal(cu.w, w_ref)), "weights moved with plasticity off")
            else:
                g.check(bool(torch.isfinite(cu.v).all() and torch.isfinite(cu.w).all()), "plastic state non-finite")
                g.check(bool((cu.w >= 0).all()), "negative weights")
                if not bool(torch.isfinite(cu.v).all()) or rate_ep > 250.0:
                    runaways += 1
                if (si + 1) % 10 == 0 or si == len(seeds) - 1:
                    ws = T1.weight_snapshot(cu, *wpack)
                    weight_trace.append({"ep": si + 1, "ee_gt10": ws["ee_gt10"], "ee_ratio": ws["ee_ratio"],
                                         "ie_ratio": ws["ie_ratio"], "ie_p99": ws["ie_p99"]})
        if ctl.decoded and sp["setup"] is not None:
            erow["channel"] = clv.channel_stats(np.array(ctl.true), np.array(ctl.decoded), center=center)
        episodes.append(erow)
        if g.due():
            g.beat(si + 1, len(seeds), phase=aname, surv=erow["survived_s"])
    surv = np.array([e["survived_s"] for e in episodes], float)
    full = int(sum(e["full"] for e in episodes))
    cl = [e["channel"] for e in episodes if "channel" in e and "gain" in e["channel"]]
    rates = [e["rate_hz"] for e in episodes if "rate_hz" in e]
    res = {
        "kind": "arm", "arm": aname, "stem": st, "n": len(episodes), "full": full,
        "full_frac": round(full / max(len(episodes), 1), 4),
        "mean_s": round(float(surv.mean()), 2),
        "se_s": round(float(surv.std(ddof=1) / np.sqrt(len(surv))), 2) if len(surv) > 1 else 0.0,
        "first10_full": int(sum(e["full"] for e in episodes[:10])),
        "last10_full": int(sum(e["full"] for e in episodes[-10:])),
        "first10_mean_s": round(float(surv[:10].mean()), 2),
        "last10_mean_s": round(float(surv[-10:].mean()), 2),
        "rate_hz_median": round(float(np.median(rates)), 2) if rates else None,
        "rate_hz_first10": round(float(np.mean(rates[:10])), 2) if rates else None,
        "rate_hz_last10": round(float(np.mean(rates[-10:])), 2) if rates else None,
        "cl_gain_median": np.round(np.nanmedian([[np.nan if x is None else x for x in c["gain"]] for c in cl], 0), 3).tolist() if cl else None,
        "cl_noise_median": np.round(np.nanmedian([[np.nan if x is None else x for x in c["noise"]] for c in cl], 0), 3).tolist() if cl else None,
        "runaways": runaways,
        "weights": T1.weight_snapshot(cu, *wpack) if (dish is not None and sp["plastic"]) else None,
        "weight_trace": weight_trace,
        "survived_s": [e["survived_s"] for e in episodes],
        "wall_s": round(time.time() - t0, 1),
    }
    clv.write_json(p_json, res)
    g.beat(len(seeds), len(seeds), force=True, wall_s=res["wall_s"], full=f"{full}/{len(seeds)}", mean_s=res["mean_s"])
    if dish is not None:
        on_gpu = cu.device.type == "cuda"
        del dish, cu
        if on_gpu:
            torch.cuda.empty_cache()
    return res


def score_4b(setups: dict, arms: dict, pz: dict) -> dict:
    if any(arms.get(k) is None for k in ARMS):
        return {"tested": False, "a1_v2_pass": False}
    bar = int(np.ceil(0.85 * pz["n_seeds"]))
    l50, l200, lp = arms["live_50hz_edit"], arms["live_200hz_edit"], arms["live_50hz_plastic_edit"]
    d50, sil = arms["dead_50hz_edit"], arms["silenced"]
    s_l50, s_d50, s_l200 = setups["live_50hz"], setups["dead_50hz"], setups["live_200hz"]
    a1_50_ok = bool(l50["full"] >= bar and sil["full"] == 0)
    a1_200_ok = bool(l200["full"] >= bar and sil["full"] == 0)
    l50_r2 = float(np.mean(s_l50["held_out"]["r2"]))
    d50_r2 = float(np.mean(s_d50["held_out"]["r2"]))
    l200_r2 = float(np.mean(s_l200["held_out"]["r2"]))
    diff_s = np.asarray(l50["survived_s"], float) - np.asarray(d50["survived_s"], float)
    d_mean, d_p = T2.paired_ttest_gt0(diff_s)
    diff_200 = np.asarray(l200["survived_s"], float) - np.asarray(d50["survived_s"], float)
    d200_mean, d200_p = T2.paired_ttest_gt0(diff_200)
    plastic_ok = bool(lp["runaways"] == 0 and lp["weights"] is not None and lp["weights"]["ie_ratio"] <= 1.5)
    return {
        "tested": True,
        "bar_full": f">= {bar}/{pz['n_seeds']} and silenced = 0/{pz['n_seeds']}",
        "a1_50hz_pass": a1_50_ok,
        "a1_200hz_pass": a1_200_ok,
        "a1_v2_pass": bool(a1_50_ok or a1_200_ok),
        "plastic_stable": plastic_ok,
        "synaptic_necessity": {
            "live_50hz_mean_r2": round(l50_r2, 4),
            "live_200hz_mean_r2": round(l200_r2, 4),
            "dead_50hz_mean_r2": round(d50_r2, 4),
            "dead_zero_rows": s_d50["zero_rows"],
            "live50_minus_dead_s": [d_mean, d_p],
            "live200_minus_dead_s": [d200_mean, d200_p],
        },
        "setups": {k: {kk: v[kk] for kk in ("mean_rate_hz", "zero_rows", "cv_r2_train", "edit_valid",
                                            "affine_gain", "held_out")} for k, v in setups.items()},
        "table": {k: {kk: v[kk] for kk in ("n", "full", "full_frac", "mean_s", "se_s", "first10_full",
                                           "last10_full", "first10_mean_s", "last10_mean_s", "rate_hz_median",
                                           "rate_hz_first10", "rate_hz_last10", "cl_gain_median",
                                           "cl_noise_median", "runaways", "weights", "weight_trace")}
                  for k, v in arms.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/app4b_vestibular_v2")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    import faulthandler

    faulthandler.register(signal.SIGUSR1)
    torch.set_num_threads(4)
    out = Path(a.out) / "smoke" if a.smoke else Path(a.out)
    if a.smoke and not a.score_only:
        shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    model = dict(S1.SMOKE_MODEL) if a.smoke else {}
    pz_map = dict(SMOKE_MAP) if a.smoke else dict(PROTO_MAP)
    pz = dict(SMOKE_4B) if a.smoke else dict(PROTO_4B)

    def load_json(stem: str):
        p = out / "jobs" / f"{stem}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def seed_map_cached() -> bool:
        if a.smoke or a.score_only:
            return False
        st = S2B.map_stem_p(ARM_NAME, ARM_PARAMS, pz["dish_seed"], pz_map, model)
        dst = out / "jobs"
        exts = (".json", ".rest_raw.npy")
        if all((dst / f"{st}{e}").exists() for e in exts):
            return True
        for src in (Path("outputs/app1_asimov_adapt_v2/jobs"), Path("outputs/tier2_opt1_v2/jobs")):
            if all((src / f"{st}{e}").exists() for e in exts):
                dst.mkdir(parents=True, exist_ok=True)
                for e in exts:
                    shutil.copy2(src / f"{st}{e}", dst / f"{st}{e}")
                return True
        return False

    def save_now():
        setups = {k: load_json(setup_stem(k, pz, model)) for k in SETUPS}
        arms = {k: load_json(arm_stem(k, pz, model)) for k in ARMS}
        all_rows = [r for r in list(setups.values()) + list(arms.values()) if r is not None]
        mr = load_json(S2B.map_stem_p(ARM_NAME, ARM_PARAMS, pz["dish_seed"], pz_map, model))
        if mr:
            all_rows.append(mr)
        res = score_4b(setups, arms, pz)
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        summary = {
            "rule": RULE, "arm": ARM_NAME, "params": ARM_PARAMS, "plast": PLAST_CFG,
            "proto": pz, "gpu_h": gpu_h, "used_h": uh, "result": res,
            "a1_v2_pass": bool(res.get("a1_v2_pass")),
        }
        clv.write_json(out / "app4b_vestibular.json", summary)
        return summary

    if not a.score_only:
        used_h = 0.0
        if not seed_map_cached():
            r = S2B._safe_map_p((ARM_NAME, ARM_PARAMS, pz["dish_seed"], pz_map, model, str(out)))
            used_h = S1.add_budget(out, [r])
        for sn in SETUPS:
            if not a.smoke and used_h >= BUDGET_H:
                break
            r = eval_setup(sn, pz, model, out)
            used_h = S1.add_budget(out, [r])
            save_now()
        for an in ARMS:
            if not a.smoke and used_h >= BUDGET_H:
                break
            r = eval_arm(an, pz, pz_map, model, out)
            used_h = S1.add_budget(out, [r])
            save_now()

    summary = save_now()
    tb = (summary["result"].get("table") or {})
    print(json.dumps({
        "a1_v2_pass": summary["a1_v2_pass"], "gpu_h": summary["gpu_h"], "used_h": summary["used_h"],
        "full": {k: f"{tb[k]['full']}/{tb[k]['n']} ({tb[k]['mean_s']}s)" for k in ARMS if k in tb},
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()
