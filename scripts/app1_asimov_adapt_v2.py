from __future__ import annotations

import argparse
import json
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adaptation_slot as AS  # noqa: E402
import closed_loop_vestibular as clv  # noqa: E402
import drift_organoid as D  # noqa: E402
import stage1_v2 as S1  # noqa: E402
import stage2b_polish_v2 as S2B  # noqa: E402
import tier1_v2 as T1  # noqa: E402
import tier2_v2 as T2  # noqa: E402
import tier2_opt1_v2 as TO1  # noqa: E402

from biocompute.runguard import Guard, job_key  # noqa: E402

BUDGET_H = 8.5
ARM_NAME = "b2_a6_mid"
ARM_PARAMS = dict(S2B.B2_BASE)
PLAST_NAME = "rev_mir_05"
PLAST_CFG = dict(TO1.PLAST_OPT1["rev_mir_is3"])
SEEDS = (0, 1, 2, 3, 4, 5)
MODES = ("frozen", "coached", "random", "none")
FIXES = {
    0: {"name": "knee_fix", "corr": (1.0, -0.6, 1.0)},
    1: {"name": "payload_fix", "corr": (1.0, 0.0, 1.5)},
}
UNCORR = (1.0, 0.0, 1.0)
CONDS = {0: "knees_0.45", 1: "payload_20kg"}
PROTO_MAP = dict(T2.PROTO_MAP)
SMOKE_MAP = dict(T2.SMOKE_MAP)
PROTO_APP1 = dict(TO1.PROTO_2C_OPT1) | {"clip_z": 3.0, "scale_floor": 1.0, "push_seed_base": 7000, "ret_seed_base": 8000}
SMOKE_APP1 = dict(TO1.SMOKE_2C_OPT1) | {"clip_z": 3.0, "scale_floor": 1.0, "push_seed_base": 7000, "ret_seed_base": 8000}
RULE = dict(
    twin="Frozen Digital Twin v2.0 (b2_a6_mid + rev_mir_05, zero retuning) as a 4-organoid FinalSpark chip (wells=4, 32 ch) "
         "across n=6 independent chips (seeds 0-5 = 24 organoids; seeds 2-5 unseen during plasticity tuning)",
    task="Route 1 closed-loop coached adaptation on live Asimov 1 in MuJoCo (adaptation_slot stand_push, 20 s bouts, "
         "120-200 N pushes every 3 s): hidden body perturbation flips unannounced between Block 0 and Block 1 "
         "(counterbalanced: even seeds knees_0.45 -> payload_20kg; odd seeds payload_20kg -> knees_0.45), with mutually fatal "
         "fixes knee_fix=(1.0,-0.6,1.0) vs payload_fix=(1.0,0.0,1.5) and uncorrected teacher baseline ~0-7% standing",
    readout="Fixed zero-training chip readout calibrated from 30 open-loop baseline probes (plasticity OFF): per-organoid "
            "median bias & robust MAD scale (floor 1.0), clipped z-score z_w = clip((a_w-b_w-bias_w)/scale_w, -3, +3), "
            "chip score = mean(z_w) across valid organoids (majority vote also logged); choice 0 if chip_z > 0 else 1",
    coaching="Oracle-free fall-contingent wrong-wire suppression: chip chooses fix -> live Asimov 1 runs 20 s stand_push -> "
             "if Asimov stands (20 s), 0 pulses; if Asimov falls (<20 s), deliver 15 causal +10 ms pairs @ 2 Hz (500 ms ISI, "
             "400 pC) to the error-causing wire chip_choice across the chip, followed by 16 s IB-sAHP recovery; controls: "
             "frozen (plasticity OFF, identical fall-triggered pulses), random (plasticity ON, fall-yoked random wire {0,1}), "
             "none (plasticity ON, 0 coaching pulses), and uncorrected teacher on exact same push seeds",
    gates="app1_pass: 0 runaways across all 6 chips & 4 arms, none calm (0.35<=none_online_acc<=0.65), coached live Asimov 1 "
          "full-20s standing survival (last 15 trials/block, pooled B0+B1) >= 0.65 with BOTH Block 0 > 0.55 and Block 1 "
          "(unannounced reversal) > 0.55, AND coached beats ALL THREE controls (frozen, random, none) on live Asimov 1 "
          "standing survival (one-sided paired t-test p < 0.05 across n=6 chips); 60 s frozen washout retention survival, "
          "choice accuracy, chip z-shift, and single-organoid vs 4-organoid ensemble boost reported alongside",
    cap_h=BUDGET_H,
)


def block_schedule(seed: int) -> tuple[tuple[str, int], tuple[str, int]]:
    if seed % 2 == 0:
        return (CONDS[0], 0), (CONDS[1], 1)
    return (CONDS[1], 1), (CONDS[0], 0)


def stem_app1(mode: str, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"app1_{mode}_s{seed}",
                   {"params": ARM_PARAMS, "plast": PLAST_CFG if mode != "frozen" else {"rule": "off"},
                    "mode": mode, "seed": seed, "proto": pz, "model": model})


def stem_uncorr(seeds: tuple[int, ...], pz: dict) -> str:
    return job_key("app1_uncorr_mujoco", {"seeds": list(seeds), "block_trials": pz["block_trials"],
                                          "ret_n": pz["ret_n"], "push_base": pz["push_seed_base"],
                                          "ret_base": pz["ret_seed_base"]})


def _ensure_robot():
    if "teacher" not in AS._E:
        AS._init()


def run_mujoco_trial(cond: str, corr: tuple[float, float, float], push_seed: int) -> float:
    _ensure_robot()
    return float(AS.episode((cond, corr, int(push_seed))))


def eval_uncorr_baseline(seeds: tuple[int, ...], pz: dict, out: Path) -> dict:
    st = stem_uncorr(seeds, pz)
    path = out / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    by_seed = {}
    for sd in seeds:
        sched = block_schedule(sd)
        blks = []
        for bi, (cond, target) in enumerate(sched):
            surv = [round(run_mujoco_trial(cond, UNCORR, pz["push_seed_base"] + 100 * sd + 30 * bi + ti), 2)
                    for ti in range(pz["block_trials"])]
            k_ev = min(pz["eval_last"], len(surv))
            blks.append({"block": bi, "cond": cond, "target": target,
                         "full_late": round(float(np.mean([s >= AS.SECONDS for s in surv[-k_ev:]])), 4),
                         "mean_s_late": round(float(np.mean(surv[-k_ev:])), 2),
                         "full_all": round(float(np.mean([s >= AS.SECONDS for s in surv])), 4),
                         "mean_s_all": round(float(np.mean(surv)), 2)})
        by_seed[str(sd)] = blks
    res = {"kind": "uncorr_mujoco", "stem": st, "seeds": list(seeds), "by_seed": by_seed,
           "wall_s": round(time.time() - t0, 1)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(path)
    return res


def eval_app1(job: tuple) -> dict:
    mode, seed, pz, pz_map, model, out = job
    st = stem_app1(mode, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = S2B.load_map_p(Path(out), ARM_NAME, ARM_PARAMS, seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    valid_w = [w for w, q in enumerate(quads) if q is not None]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"app1:{mode}:s{seed}", Path(out) / "heartbeat")
    dev, wpack = S2B.build_dev_params(ARM_PARAMS, seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    amp = pz["charge_pc"] / S1.F.MAX_PC
    rng = np.random.default_rng(9000 + seed)
    cal_diffs = np.zeros((pz["cal_n"], 4), float)
    probe_dur = pz["probe_reps"] * pz["probe_isi_ms"]
    cal_gap = max(100.0, pz["cal_isi_ms"] - probe_dur)
    for i in range(pz["cal_n"]):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} in cal at {i}/{pz['cal_n']}")
        a, b_ = T2.dual_probe_trial(dev, quads, pz["probe_reps"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp)
        cal_diffs[i] = a - b_
        dev.step(cal_gap)
    bias = np.median(cal_diffs, axis=0)
    mad = np.median(np.abs(cal_diffs - bias), axis=0)
    scale = np.maximum(1.4826 * mad, float(pz["scale_floor"]))
    clip_z = float(pz["clip_z"])

    def decide(a_arr: np.ndarray, b_arr: np.ndarray) -> tuple[int, int, float, list[int], list[float]]:
        raw = (a_arr - b_arr) - bias
        z = np.clip(raw / scale, -clip_z, clip_z)
        org_ch = [0 if raw[w] > 0 else (1 if raw[w] < 0 else int(rng.integers(2))) for w in range(4)]
        if not valid_w:
            ch = int(rng.integers(2))
            return ch, ch, 0.0, org_ch, [round(float(x), 3) for x in z]
        cz = float(np.mean([z[w] for w in valid_w]))
        chip_ch = 0 if cz > 0 else (1 if cz < 0 else int(rng.integers(2)))
        votes0 = sum(1 for w in valid_w if org_ch[w] == 0)
        votes1 = len(valid_w) - votes0
        maj_ch = 0 if votes0 > votes1 else (1 if votes1 > votes0 else chip_ch)
        return chip_ch, maj_ch, cz, org_ch, [round(float(x), 3) for x in z]

    c.plasticity = None if mode == "frozen" else TO1.make_opt1_rules(PLAST_CFG, c, targets.to(c.device))
    sched = block_schedule(seed)
    runaway = False
    dropped0 = dev.pulses_dropped
    blocks_out = []
    for bi, (cond, target) in enumerate(sched):
        if runaway:
            break
        trials = []
        for ti in range(pz["block_trials"]):
            if clv.stop_requested():
                raise clv.Stopped(f"{st} in b{bi} t{ti}/{pz['block_trials']}")
            a, b_ = T2.dual_probe_trial(dev, quads, pz["probe_reps"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp)
            chip_ch, maj_ch, chip_z, org_ch, org_z = decide(a, b_)
            push_seed = pz["push_seed_base"] + 100 * seed + 30 * bi + ti
            surv_s = run_mujoco_trial(cond, FIXES[chip_ch]["corr"], push_seed)
            fell = surv_s < AS.SECONDS
            fb_wire = None
            if mode == "none" or not fell:
                rem_ms = pz["fb_s"] * 1000.0
                n_fb = max(1, int(round(rem_ms / pz["chunk_ms"])))
                for _ in range(n_fb):
                    dev.step(rem_ms / n_fb)
            else:
                fb_wire = int(rng.integers(2)) if mode == "random" else int(chip_ch)
                rem_ms = pz["fb_s"] * 1000.0 - pz["fb_reps"] * pz["fb_isi_ms"]
                for _ in range(pz["fb_reps"]):
                    chs, tts, amps = [], [], []
                    for w in valid_w:
                        q = quads[w]
                        chs.extend([8 * w + q["enc"][fb_wire], 8 * w + q["dec"][fb_wire]])
                        tts.extend([0.0, 10.0])
                        amps.extend([amp, amp])
                    if chs:
                        T2.deliver_pulses(dev, chs, tts, amps)
                    dev.step(pz["fb_isi_ms"])
                if rem_ms > 0:
                    dev.step(rem_ms)
            trials.append({
                "t": ti, "push_seed": push_seed, "chip_choice": chip_ch, "maj_choice": maj_ch,
                "chip_z": round(chip_z, 4), "org_choices": org_ch, "org_z": org_z,
                "survived_s": round(surv_s, 2), "fell": bool(fell), "fb_wire": fb_wire,
            })
            n_rec = max(1, int(round(pz["recover_s"] * 1000.0 / pz["chunk_ms"])))
            rec_ms = pz["recover_s"] * 1000.0 / n_rec
            rec_spk = 0
            for _ in range(n_rec):
                rec_spk += len(dev.step(rec_ms).channels)
            rec_hz = rec_spk / (dev.n_channels * pz["recover_s"])
            if rec_hz > D.RUNAWAY * max(float(np.mean(rest_hz)), 0.1):
                runaway = True
                break
            if g.due():
                g.check(bool(torch.isfinite(c.v).all() and torch.isfinite(c.w).all()), "culture state has NaN/Inf")
                g.check(bool((c.w >= 0).all()), "negative weights")
                g.beat(bi * pz["block_trials"] + ti, 2 * pz["block_trials"], phase=f"b{bi}_{cond}")
        w_blk = T1.weight_snapshot(c, *wpack)
        ret_trials = []
        if not runaway:
            T2.step_quiet(dev, pz["wash_s"], pz["chunk_ms"], g, st, f"wash_b{bi}")
            saved_p = c.plasticity
            c.plasticity = None
            ret_gap = max(100.0, pz["ret_isi_ms"] - probe_dur)
            for ri in range(pz["ret_n"]):
                a, b_ = T2.dual_probe_trial(dev, quads, pz["probe_reps"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp)
                chip_ch, maj_ch, chip_z, org_ch, _ = decide(a, b_)
                rseed = pz["ret_seed_base"] + 100 * seed + 20 * bi + ri
                rsurv = run_mujoco_trial(cond, FIXES[chip_ch]["corr"], rseed)
                ret_trials.append({"r": ri, "push_seed": rseed, "chip_choice": chip_ch, "maj_choice": maj_ch,
                                   "chip_z": round(chip_z, 4), "org_choices": org_ch,
                                   "survived_s": round(rsurv, 2), "fell": bool(rsurv < AS.SECONDS)})
                dev.step(ret_gap)
            c.plasticity = saved_p
        k_ev = min(pz["eval_last"], len(trials))
        late = trials[-k_ev:] if k_ev else []
        n_falls = sum(int(x["fell"]) for x in trials)
        n_fb = sum(int(x["fb_wire"] is not None) for x in trials)
        org_acc_late = ([round(float(np.mean([x["org_choices"][w] == target for x in late])), 4) for w in valid_w]
                        if late and valid_w else [])
        blocks_out.append({
            "block": bi, "cond": cond, "target": target,
            "acc_all": round(float(np.mean([x["chip_choice"] == target for x in trials])), 4) if trials else 0.5,
            "acc_late": round(float(np.mean([x["chip_choice"] == target for x in late])), 4) if late else 0.5,
            "maj_acc_late": round(float(np.mean([x["maj_choice"] == target for x in late])), 4) if late else 0.5,
            "org_acc_late_mean": round(float(np.mean(org_acc_late)), 4) if org_acc_late else 0.5,
            "org_acc_late": org_acc_late,
            "full_all": round(float(np.mean([not x["fell"] for x in trials])), 4) if trials else 0.0,
            "full_late": round(float(np.mean([not x["fell"] for x in late])), 4) if late else 0.0,
            "mean_s_late": round(float(np.mean([x["survived_s"] for x in late])), 2) if late else 0.0,
            "chip_z_late": round(float(np.mean([x["chip_z"] for x in late])), 4) if late else 0.0,
            "falls": n_falls, "fb_trials": n_fb, "fb_pairings": n_fb * pz["fb_reps"],
            "ret_acc": round(float(np.mean([x["chip_choice"] == target for x in ret_trials])), 4) if ret_trials else 0.5,
            "ret_maj_acc": round(float(np.mean([x["maj_choice"] == target for x in ret_trials])), 4) if ret_trials else 0.5,
            "ret_full": round(float(np.mean([not x["fell"] for x in ret_trials])), 4) if ret_trials else 0.0,
            "ret_mean_s": round(float(np.mean([x["survived_s"] for x in ret_trials])), 2) if ret_trials else 0.0,
            "ret_chip_z": round(float(np.mean([x["chip_z"] for x in ret_trials])), 4) if ret_trials else 0.0,
            "weights": w_blk,
            "trials": trials,
            "ret_trials": ret_trials,
        })
    g.check(dev.pulses_dropped == dropped0, f"{dev.pulses_dropped - dropped0} pulses dropped")
    res = {
        "kind": "app1_adapt", "arm": ARM_NAME, "plast": "off" if mode == "frozen" else PLAST_NAME,
        "mode": mode, "seed": seed, "stem": st, "valid_wells": valid_w, "runaway": runaway,
        "bias": [round(float(x), 4) for x in bias], "scale": [round(float(x), 4) for x in scale],
        "blocks": blocks_out, "weights": T1.weight_snapshot(c, *wpack), "wall_s": round(time.time() - t0, 1),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(path)
    g.beat(1, 1, force=True, wall_s=res["wall_s"])
    on_gpu = c.device.type == "cuda"
    del dev, c
    if on_gpu:
        torch.cuda.empty_cache()
    return res


def _safe_app1(job):
    try:
        return eval_app1(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def score_app1(rows_by_mode: dict, uncorr_row: dict | None, seeds: tuple[int, ...]) -> dict:
    if any(rows_by_mode[m].get(sd) is None for m in MODES for sd in seeds):
        return {"tested": False, "pass": False}

    def chip_metrics(r: dict) -> dict:
        b0, b1 = r["blocks"][0], r["blocks"][1]
        s0 = 1.0 if b0["target"] == 0 else -1.0
        s1 = -s0
        return {
            "full_late": 0.5 * (b0["full_late"] + b1["full_late"]),
            "b0_full": b0["full_late"], "b1_full": b1["full_late"],
            "mean_s_late": 0.5 * (b0["mean_s_late"] + b1["mean_s_late"]),
            "acc_late": 0.5 * (b0["acc_late"] + b1["acc_late"]),
            "b0_acc": b0["acc_late"], "b1_acc": b1["acc_late"],
            "maj_acc_late": 0.5 * (b0["maj_acc_late"] + b1["maj_acc_late"]),
            "org_acc_late": 0.5 * (b0["org_acc_late_mean"] + b1["org_acc_late_mean"]),
            "z_shift": 0.5 * (s0 * b0["chip_z_late"] + s1 * b1["chip_z_late"]),
            "ret_full": 0.5 * (b0["ret_full"] + b1["ret_full"]),
            "ret_b0_full": b0["ret_full"], "ret_b1_full": b1["ret_full"],
            "ret_mean_s": 0.5 * (b0["ret_mean_s"] + b1["ret_mean_s"]),
            "ret_acc": 0.5 * (b0["ret_acc"] + b1["ret_acc"]),
            "ret_z_shift": 0.5 * (s0 * b0["ret_chip_z"] + s1 * b1["ret_chip_z"]),
            "falls": b0["falls"] + b1["falls"],
            "fb_pairings": b0["fb_pairings"] + b1["fb_pairings"],
        }

    by_m = {m: [chip_metrics(rows_by_mode[m][sd]) for sd in seeds] for m in MODES}
    agg = {}
    for m in MODES:
        ms = by_m[m]
        ws = [rows_by_mode[m][sd]["weights"] for sd in seeds]
        agg[m] = {
            "full_late": round(float(np.mean([x["full_late"] for x in ms])), 4),
            "b0_full": round(float(np.mean([x["b0_full"] for x in ms])), 4),
            "b1_full": round(float(np.mean([x["b1_full"] for x in ms])), 4),
            "mean_s_late": round(float(np.mean([x["mean_s_late"] for x in ms])), 2),
            "acc_late": round(float(np.mean([x["acc_late"] for x in ms])), 4),
            "b0_acc": round(float(np.mean([x["b0_acc"] for x in ms])), 4),
            "b1_acc": round(float(np.mean([x["b1_acc"] for x in ms])), 4),
            "maj_acc_late": round(float(np.mean([x["maj_acc_late"] for x in ms])), 4),
            "org_acc_late": round(float(np.mean([x["org_acc_late"] for x in ms])), 4),
            "z_shift": round(float(np.mean([x["z_shift"] for x in ms])), 4),
            "ret_full": round(float(np.mean([x["ret_full"] for x in ms])), 4),
            "ret_b0_full": round(float(np.mean([x["ret_b0_full"] for x in ms])), 4),
            "ret_b1_full": round(float(np.mean([x["ret_b1_full"] for x in ms])), 4),
            "ret_mean_s": round(float(np.mean([x["ret_mean_s"] for x in ms])), 2),
            "ret_acc": round(float(np.mean([x["ret_acc"] for x in ms])), 4),
            "ret_z_shift": round(float(np.mean([x["ret_z_shift"] for x in ms])), 4),
            "mean_falls": round(float(np.mean([x["falls"] for x in ms])), 1),
            "mean_fb_pairings": round(float(np.mean([x["fb_pairings"] for x in ms])), 1),
            "per_chip_full": [round(x["full_late"], 4) for x in ms],
            "per_chip_acc": [round(x["acc_late"], 4) for x in ms],
            "per_chip_ret_full": [round(x["ret_full"], 4) for x in ms],
            "per_chip_ret_z": [round(x["ret_z_shift"], 4) for x in ms],
            "weights": {"ee_gt10": round(float(np.mean([w["ee_gt10"] for w in ws])), 4),
                        "ee_ratio": round(float(np.mean([w["ee_ratio"] for w in ws])), 4),
                        "ie_ratio": round(float(np.mean([w["ie_ratio"] for w in ws])), 4),
                        "ie_p99": round(float(max(w["ie_p99"] for w in ws)), 2)},
        }

    def cmp(metric: str, ctrl: str) -> list:
        a_v = np.asarray([x[metric] for x in by_m["coached"]], float)
        b_v = np.asarray([x[metric] for x in by_m[ctrl]], float)
        d, p = T2.paired_ttest_gt0(a_v - b_v)
        return [d, p, int((a_v > b_v).sum())]

    runaways = sum(int(bool(rows_by_mode[m][sd].get("runaway"))) for m in MODES for sd in seeds)
    vs_full = {c_: cmp("full_late", c_) for c_ in ("frozen", "random", "none")}
    vs_s = {c_: cmp("mean_s_late", c_) for c_ in ("frozen", "random", "none")}
    vs_acc = {c_: cmp("acc_late", c_) for c_ in ("frozen", "random", "none")}
    vs_ret_full = {c_: cmp("ret_full", c_) for c_ in ("frozen", "random", "none")}
    vs_ret_z = {c_: cmp("ret_z_shift", c_) for c_ in ("frozen", "random", "none")}
    none_calm = bool(0.35 <= agg["none"]["acc_late"] <= 0.65)
    c_ag = agg["coached"]
    pass_ok = bool(
        runaways == 0 and none_calm
        and c_ag["full_late"] >= 0.65 and c_ag["b0_full"] > 0.55 and c_ag["b1_full"] > 0.55
        and all(vs_full[c_][0] > 0 and vs_full[c_][1] < 0.05 for c_ in ("frozen", "random", "none"))
    )
    uncorr_out = None
    if uncorr_row:
        uf = [0.5 * (uncorr_row["by_seed"][str(sd)][0]["full_late"] + uncorr_row["by_seed"][str(sd)][1]["full_late"])
              for sd in seeds if str(sd) in uncorr_row["by_seed"]]
        us = [0.5 * (uncorr_row["by_seed"][str(sd)][0]["mean_s_late"] + uncorr_row["by_seed"][str(sd)][1]["mean_s_late"])
              for sd in seeds if str(sd) in uncorr_row["by_seed"]]
        if uf:
            uncorr_out = {"full_late": round(float(np.mean(uf)), 4), "mean_s_late": round(float(np.mean(us)), 2)}
    return {
        "tested": True, "pass": pass_ok, "runaways": runaways, "none_calm": none_calm,
        "uncorrected": uncorr_out, "by_mode": agg,
        "coached_vs_ctrl_full": vs_full, "coached_vs_ctrl_s": vs_s, "coached_vs_ctrl_acc": vs_acc,
        "coached_vs_ctrl_ret_full": vs_ret_full, "coached_vs_ctrl_ret_z": vs_ret_z,
        "ensemble_boost_over_single_org": round(c_ag["acc_late"] - c_ag["org_acc_late"], 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/app1_asimov_adapt_v2")
    ap.add_argument("--workers", type=int, default=1)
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
    pz = dict(SMOKE_APP1) if a.smoke else dict(PROTO_APP1)
    seeds = (0,) if a.smoke else SEEDS
    used_h = 0.0

    def run_and_budget(fn, jobs):
        nonlocal used_h
        if a.score_only or not jobs:
            return []
        res = S1.run_pool(fn, jobs, a.workers)
        used_h = S1.add_budget(out, res)
        return res

    def load_json(stem: str):
        p = out / "jobs" / f"{stem}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def seed_map_from_opt1(sd: int) -> bool:
        if a.smoke or a.score_only:
            return False
        st = S2B.map_stem_p(ARM_NAME, ARM_PARAMS, sd, pz_map, model)
        src_dir, dst_dir = Path("outputs/tier2_opt1_v2/jobs"), out / "jobs"
        exts = (".json", ".rest_raw.npy")
        if all((dst_dir / f"{st}{e}").exists() for e in exts):
            return True
        if all((src_dir / f"{st}{e}").exists() for e in exts):
            dst_dir.mkdir(parents=True, exist_ok=True)
            for e in exts:
                shutil.copy2(src_dir / f"{st}{e}", dst_dir / f"{st}{e}")
            return True
        return False

    def save_now():
        all_rows = []
        quads_out = {}
        for sd in seeds:
            mr = load_json(S2B.map_stem_p(ARM_NAME, ARM_PARAMS, sd, pz_map, model))
            if mr:
                all_rows.append(mr)
                quads_out[str(sd)] = sum(q is not None for q in mr.get("quads", []))
        uncorr_r = load_json(stem_uncorr(seeds, pz))
        if uncorr_r:
            all_rows.append(uncorr_r)
        rows_m = {m: {} for m in MODES}
        for m in MODES:
            for sd in seeds:
                r = load_json(stem_app1(m, sd, pz, model))
                rows_m[m][sd] = r
                if r:
                    all_rows.append(r)
        res_all = score_app1(rows_m, uncorr_r, seeds)
        unseen_seeds = tuple(sd for sd in seeds if sd >= 2)
        res_unseen = score_app1(rows_m, uncorr_r, unseen_seeds) if unseen_seeds else {"tested": False}
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        summary = {
            "rule": RULE, "arm": ARM_NAME, "params": ARM_PARAMS, "plast": PLAST_CFG,
            "seeds": list(seeds), "proto": {"map": pz_map, "app1": pz},
            "gpu_h": gpu_h, "used_h": uh, "quads": quads_out,
            "result_all": res_all, "result_unseen_s2_5": res_unseen,
            "pass": bool(res_all.get("pass")),
        }
        (out / "app1_asimov_adapt.json").write_text(json.dumps(summary, indent=1))
        return summary

    if not a.score_only:
        map_jobs = [(ARM_NAME, ARM_PARAMS, sd, pz_map, model, str(out)) for sd in seeds if not seed_map_from_opt1(sd)]
        run_and_budget(S2B._safe_map_p, map_jobs)
        eval_uncorr_baseline(seeds, pz, out)
        save_now()
        for sd in seeds:
            for m in MODES:
                if not a.smoke and used_h >= BUDGET_H:
                    break
                run_and_budget(_safe_app1, [(m, sd, pz, pz_map, model, str(out))])
                save_now()

    summary = save_now()
    ra = summary["result_all"]
    print(json.dumps({
        "pass": summary["pass"], "gpu_h": summary["gpu_h"], "used_h": summary["used_h"],
        "quads": summary["quads"],
        "coached_full": ((ra.get("by_mode") or {}).get("coached") or {}).get("full_late"),
        "frozen_full": ((ra.get("by_mode") or {}).get("frozen") or {}).get("full_late"),
        "random_full": ((ra.get("by_mode") or {}).get("random") or {}).get("full_late"),
        "none_full": ((ra.get("by_mode") or {}).get("none") or {}).get("full_late"),
        "uncorrected_full": (ra.get("uncorrected") or {}).get("full_late"),
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()
