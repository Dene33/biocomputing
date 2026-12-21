from __future__ import annotations

import argparse
import itertools
import json
import math
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cartpole_replication as CP  # noqa: E402
import closed_loop_vestibular as clv  # noqa: E402
import drift_organoid as D  # noqa: E402
import stage1_v2 as S1  # noqa: E402
import stage2b_polish_v2 as S2B  # noqa: E402
import tier1_v2 as T1  # noqa: E402
import tier2_v2 as T2  # noqa: E402
import tier2_opt1_v2 as TO1  # noqa: E402

from biocompute.runguard import Guard, job_key  # noqa: E402

BUDGET_H = 4.6
ARM_NAME = "b2_a6_mid"
ARM_PARAMS = dict(S2B.B2_BASE)
PLAST_NAME = "rev_mir_05"
PLAST_CFG = dict(TO1.PLAST_OPT1["rev_mir_is3"])
SEEDS = (0, 1, 2, 3)
DRIFT_ARMS = ("rev_mir_05", "off")
MODES = ("adaptive", "adaptive_coach", "frozen", "random", "null")
PROTO_MAP = dict(T2.PROTO_MAP)
SMOKE_MAP = dict(T2.SMOKE_MAP)
PROTO_4A = dict(
    warm_s=30.0, drift_s=600.0, cal_s=120.0, cycle_min=15.0, charge_pc=400.0,
    chunk_ms=1000.0, clip_z=3.0, sd_floor=0.5, step_ms=200.0,
)
SMOKE_4A = dict(
    warm_s=1.0, drift_s=12.0, cal_s=4.0, cycle_min=0.15, charge_pc=400.0,
    chunk_ms=500.0, clip_z=3.0, sd_floor=0.5, step_ms=200.0,
)
RULE = dict(
    twin="Frozen Digital Twin v2.0 (b2_a6_mid + rev_mir_05, wells=4 FinalSpark chip, zero retuning) across n=4 "
         "independent chips (seeds 0-3 = 16 organoids; seeds 2-3 unseen during plasticity tuning)",
    task="Application #4A — Published Organoid Benchmark Replication: Robbins et al. (2026) Cart-Pole + exact "
         "B-cartpole 10-min open-loop drift test head-to-head against v1 meltdown (a51c67a: 6->45 Hz in 20 s, "
         "decoders 30-100 Hz in 10 eps, cross-gain 7.5-24.6)",
    part1="Exact 10-min Robbins angle-rate open-loop drift (hz = [(7*(0.15-+sin(th)))^2], 400 pC pulses, random "
          "th in [-12,+12] deg/s) comparing rev_mir_05 vs off across all 4 chips (16 organoids)",
    part2="Full 15-min closed-loop Robbins Cart-Pole cycles (STEP_S=0.3, LIMIT=16 deg, PROFICIENT_S=20.85 s, "
          "per-organoid clipped-z pooled chip readout, fresh calibrated state per mode): adaptive (faithful Robbins "
          "12-pair fb bandit) vs adaptive_coach (mechanistically matched fall-direction rev_mir_05 wrong-wire causal "
          "suppression, exact same 4-burst energy & trigger) vs frozen (plasticity OFF + Robbins bandit) vs random "
          "(2 random fb electrodes, energy-matched) vs null (plasticity ON, zero training)",
    gates="drift_pass: 0 runaways, rev_mir_05 last-min rate_vs_off in [0.67, 1.50], ie_ratio <= 1.50, and >= 75% "
          "separated organoids at min 10 (vs v1 0% meltdown); robbins_pass / coach_pass: 0 runaways, p90_s > 20.85 s, "
          "and mean_s or p90_s significantly beating frozen, random, and null (p < 0.05, one-sided paired t-test)",
    cap_h=BUDGET_H,
)


def stem_drift(arm: str, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"app4a_drift_{arm}_s{seed}", {
        "params": ARM_PARAMS, "plast": PLAST_CFG if arm != "off" else {"rule": "off"},
        "seed": seed, "drift_s": pz["drift_s"], "warm_s": pz["warm_s"],
        "charge_pc": pz["charge_pc"], "model": model,
    })


def stem_cycle(mode: str, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"app4a_cp_{mode}_s{seed}", {
        "params": ARM_PARAMS, "plast": PLAST_CFG if mode != "frozen" else {"rule": "off"},
        "mode": mode, "seed": seed, "proto": pz, "model": model,
    })


def sched_chip(dev, quads: list, th: float, last: list[float], amp: float, step_ms: float) -> list[int]:
    hz = [(7.0 * (0.15 - math.sin(th))) ** 2, (7.0 * (0.15 + math.sin(th))) ** 2]
    ch, tt, n = [], [], [0, 0]
    now = float(dev.culture.t_ms)
    for k, f in enumerate(hz):
        if f <= 1e-6:
            continue
        nxt = max(last[k] + 1000.0 / f, now)
        while nxt < now + step_ms:
            for w, q in enumerate(quads):
                if q is not None:
                    ch.append(8 * w + q["enc"][k])
                    tt.append(nxt - now)
            last[k] = nxt
            nxt += 1000.0 / f
            n[k] += 1
    if ch:
        dev.stimulate(np.asarray(ch, int), np.asarray(tt, float), np.full(len(ch), amp, float))
    return n


def dec_counts_per_org(ch: np.ndarray, quads: list) -> np.ndarray:
    y = np.zeros((4, 2), float)
    for w, q in enumerate(quads):
        if q is not None:
            y[w, 0] = float((ch == 8 * w + q["dec"][0]).sum())
            y[w, 1] = float((ch == 8 * w + q["dec"][1]).sum())
    return y


def eval_drift(job: tuple) -> dict:
    arm, seed, pz, pz_map, model, out = job
    st = stem_drift(arm, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = S2B.load_map_p(Path(out), ARM_NAME, ARM_PARAMS, seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    valid_w = [w for w, q in enumerate(quads) if q is not None]
    fbs = [(q.get("fb") or [e for e in range(8) if e not in q["enc"] and e not in q["dec"]]) if q is not None else []
           for q in quads]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"app4a:drift:{arm}:s{seed}", Path(out) / "heartbeat")
    dev, wpack = S2B.build_dev_params(ARM_PARAMS, seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    c.plasticity = TO1.make_opt1_rules(PLAST_CFG, c, targets.to(c.device)) if arm != "off" else None
    amp = pz["charge_pc"] / S1.F.MAX_PC
    rng = np.random.default_rng(100 + seed)
    last = [-1e9, -1e9]
    n_reads = int(round(pz["drift_s"] * 1000.0 / pz["step_ms"]))
    X, Y, N_org = [], [], []
    th = 0.0
    runaway = False
    for i in range(n_reads):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} at {i}/{n_reads}")
        if i % 5 == 0:
            th = math.radians(rng.uniform(-12.0, 12.0))
        X.append(sched_chip(dev, quads, th, last, amp, pz["step_ms"]))
        b = dev.step(pz["step_ms"])
        Y.append(dec_counts_per_org(b.channels, quads))
        N_org.append([int(((b.channels >= 8 * w) & (b.channels < 8 * w + 8)).sum()) for w in range(4)])
        if (i + 1) % 150 == 0:
            recent = np.asarray(N_org[-150:], float).sum() / (dev.n_channels * 150.0 * pz["step_ms"] / 1000.0)
            if recent > D.RUNAWAY * max(float(np.mean(rest_hz)), 0.1):
                runaway = True
                break
        if g.due():
            g.check(bool(torch.isfinite(c.v).all() and torch.isfinite(c.w).all()), "non-finite drift state")
            g.check(bool((c.w >= 0).all()), "negative weights")
            g.beat(i + 1, n_reads, phase="drift")
    Xa = np.asarray(X, float)
    Ya = np.asarray(Y, float)
    Na = np.asarray(N_org, float)
    step_s = pz["step_ms"] / 1000.0
    per_min = max(1, int(round(60.0 / step_s)))
    hz_org = Na / 8.0 / step_s
    last_n = min(per_min, len(hz_org))
    org_rows = []
    for w in range(4):
        r0 = max(float(rest_hz[w]), 1e-6)
        rr_end = float(hz_org[-last_n:, w].mean() / r0) if len(hz_org) else 0.0
        n_mins = len(hz_org) // per_min
        rr_60 = [round(float(hz_org[m * per_min:(m + 1) * per_min, w].mean() / r0), 3) for m in range(n_mins)]
        dec_end_hz = [round(float(Ya[-last_n:, w, k].mean() / step_s), 2) for k in (0, 1)] if len(Ya) else [0.0, 0.0]
        if quads[w] is None or len(Xa) < 10:
            org_rows.append({"w": w, "valid": False, "rate_ratio": round(rr_end, 3), "rate_ratio_60s": rr_60,
                             "dec_end_hz": dec_end_hz, "gain_end": None, "specific_end": False})
            continue
        gs = [np.round(CP.gains(Xa[k:k + per_min], Ya[k:k + per_min, w]), 3).tolist()
              for k in range(0, len(Xa) - per_min + 1, per_min)] or [np.round(CP.gains(Xa, Ya[:, w]), 3).tolist()]
        end = np.asarray(gs[-1], float)
        sep = bool(all(end[k, k] >= 2.0 * abs(end[k, 1 - k]) and abs(end[k, 1 - k]) <= 1.0 and end[k, k] > 0.0
                       for k in (0, 1)))
        org_rows.append({"w": w, "valid": True, "rate_ratio": round(rr_end, 3), "rate_ratio_60s": rr_60,
                         "dec_end_hz": dec_end_hz, "gain_60s": gs, "gain_end": gs[-1], "specific_end": sep})
    weights = T1.weight_snapshot(c, *wpack)
    res = {
        "kind": "drift", "arm": arm, "seed": seed, "stem": st, "valid_wells": valid_w,
        "runaway": runaway, "reads": len(Xa), "org_rows": org_rows, "weights": weights,
        "wall_s": round(time.time() - t0, 1),
    }
    clv.write_json(path, res)
    g.beat(1, 1, force=True, wall_s=res["wall_s"])
    on_gpu = c.device.type == "cuda"
    del dev, c
    if on_gpu:
        torch.cuda.empty_cache()
    return res


def eval_cycle(job: tuple) -> dict:
    mode, seed, pz, pz_map, model, out = job
    st = stem_cycle(mode, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = S2B.load_map_p(Path(out), ARM_NAME, ARM_PARAMS, seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    valid_w = [w for w, q in enumerate(quads) if q is not None]
    fbs = [(q.get("fb") or [e for e in range(8) if e not in q["enc"] and e not in q["dec"]]) if q is not None else []
           for q in quads]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"app4a:cp:{mode}:s{seed}", Path(out) / "heartbeat")
    dev, wpack = S2B.build_dev_params(ARM_PARAMS, seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    c.plasticity = None
    amp = pz["charge_pc"] / S1.F.MAX_PC
    rng = np.random.default_rng(900 + seed)
    last = [-1e9, -1e9]
    cal_reads = max(5, int(round(pz["cal_s"] * 1000.0 / pz["step_ms"])))
    cal_Y, cal_S = [], []
    th = 0.0
    for i in range(cal_reads):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} cal {i}/{cal_reads}")
        if i % 5 == 0:
            th = math.radians(rng.uniform(-12.0, 12.0))
        sched_chip(dev, quads, th, last, amp, pz["step_ms"])
        b = dev.step(pz["step_ms"])
        cal_Y.append(dec_counts_per_org(b.channels, quads))
        cal_S.append(math.sin(th))
    cal_Ya = np.asarray(cal_Y, float)
    cal_Sa = np.asarray(cal_S, float)
    mu = cal_Ya.mean(0)
    sd = np.maximum(cal_Ya.std(0), float(pz["sd_floor"]))
    clip_z = float(pz["clip_z"])
    z_cal = np.clip((cal_Ya - mu[None]) / sd[None], -clip_z, clip_z)
    z_chip = z_cal[:, valid_w].mean(1) if valid_w else np.zeros((len(cal_Ya), 2))
    diff_z = z_chip[:, 0] - z_chip[:, 1]
    reflex_r_z = float(np.corrcoef(diff_z, -cal_Sa)[0, 1]) if diff_z.std() > 1e-9 else 0.0
    y_sum = cal_Ya[:, valid_w].sum(1) if valid_w else np.zeros((len(cal_Ya), 2))
    diff_s = y_sum[:, 0] - y_sum[:, 1]
    reflex_r_sum = float(np.corrcoef(diff_s, -cal_Sa)[0, 1]) if diff_s.std() > 1e-9 else 0.0

    c.plasticity = None if mode == "frozen" else TO1.make_opt1_rules(PLAST_CFG, c, targets.to(c.device))
    pairs = list(itertools.permutations(range(4), 2))
    agent = {"pairs": pairs, "values": np.ones(len(pairs)), "traces": np.zeros(len(pairs)), "last": None}
    limit_ms = float(pz["cycle_min"]) * 60000.0
    t_ms = 0.0
    last = [-1e9, -1e9]
    steps_all, ep_dec_hz, ep_all_hz = [], [], []
    n_train = 0
    runaway = False
    r_vec = np.zeros(2, float)

    while t_ms < limit_ms and not runaway:
        env = CP.CartPole(rng)
        ep_steps, ep_cnt, ep_tot = 0, np.zeros(2, float), 0
        while True:
            if clv.stop_requested():
                raise clv.Stopped(f"{st} cycle t={t_ms / 1000:.0f}s")
            sched_chip(dev, quads, env.s[2], last, amp, pz["step_ms"])
            b = dev.step(pz["step_ms"])
            y_w = dec_counts_per_org(b.channels, quads)
            z_w = np.clip((y_w - mu) / sd, -clip_z, clip_z)
            zc = z_w[valid_w].mean(0) if valid_w else np.zeros(2, float)
            r_vec = 0.2 * r_vec + 0.8 * zc
            ep_cnt += y_w[valid_w].mean(0) if valid_w else 0.0
            ep_tot += len(b.channels)
            t_ms += pz["step_ms"]
            ep_steps += 1
            done = env.step(-(r_vec[0] - r_vec[1]))
            if done or t_ms >= limit_ms:
                break
        steps_all.append(ep_steps)
        ep_s = max(ep_steps * pz["step_ms"] / 1000.0, 0.2)
        ep_dec_hz.append((ep_cnt / ep_s).tolist())
        hz_now = ep_tot / (dev.n_channels * ep_s)
        ep_all_hz.append(round(float(hz_now), 2))
        if hz_now > D.RUNAWAY * max(float(np.mean(rest_hz)), 0.1):
            runaway = True
            break
        change = float(np.mean(steps_all[-5:]) - np.mean(steps_all[-20:]))
        if mode in ("adaptive", "frozen") and agent["last"] is not None:
            agent["traces"] *= 0.3
            agent["traces"][agent["last"]] += 1.0
            agent["values"] += 0.3 * (change - agent["values"]) * agent["traces"]
            np.maximum(agent["values"], 0.1, out=agent["values"])
        if t_ms >= limit_ms:
            break
        chs, tts = [], []
        if not change > 0.0 and valid_w:
            if mode in ("adaptive", "frozen"):
                p = agent["values"] / agent["values"].sum()
                agent["last"] = int(rng.choice(len(p), p=p))
                ia, ib = agent["pairs"][agent["last"]]
                n_train += 1
                for rep in range(4):
                    for w in valid_w:
                        fb = fbs[w]
                        chs.extend([8 * w + fb[ia], 8 * w + fb[ib]])
                        tts.extend([rep * 100.0, rep * 100.0 + 10.0])
            elif mode == "random":
                n_train += 1
                for rep in range(4):
                    for w in valid_w:
                        fb = fbs[w]
                        ia, ib = rng.choice(len(fb), 2, replace=False)
                        chs.extend([8 * w + fb[int(ia)], 8 * w + fb[int(ib)]])
                        tts.extend([rep * 100.0, rep * 100.0 + 10.0])
            elif mode == "adaptive_coach":
                n_train += 1
                wrong_k = 0 if env.s[2] > 0.0 else 1
                for rep in range(4):
                    for w in valid_w:
                        q = quads[w]
                        chs.extend([8 * w + q["enc"][wrong_k], 8 * w + q["dec"][wrong_k]])
                        tts.extend([rep * 100.0, rep * 100.0 + 10.0])
        if chs:
            dev.stimulate(np.asarray(chs, int), np.asarray(tts, float), np.full(len(chs), amp, float))
        dev.step(400.0)
        for _ in range(6):
            dev.step(500.0)
        t_ms += 3400.0
        if g.due():
            g.check(bool(torch.isfinite(c.v).all() and torch.isfinite(c.w).all()), "non-finite cycle state")
            g.check(bool((c.w >= 0).all()), "negative weights")
            g.beat(round(t_ms / 1000.0, 1), round(limit_ms / 1000.0, 1), phase=mode, eps=len(steps_all))

    t_arr = np.asarray(steps_all, float) * CP.STEP_S
    half = len(t_arr) // 2
    p90 = float(np.percentile(t_arr, 90)) if len(t_arr) else 0.0
    p90_late = float(np.percentile(t_arr[half:], 90)) if len(t_arr) else 0.0
    weights = T1.weight_snapshot(c, *wpack)
    res = {
        "kind": "cycle", "mode": mode, "seed": seed, "stem": st, "valid_wells": valid_w,
        "runaway": runaway, "reflex_r_z": round(reflex_r_z, 3), "reflex_r_sum": round(reflex_r_sum, 3),
        "episodes": len(t_arr), "mean_s": round(float(t_arr.mean()), 2) if len(t_arr) else 0.0,
        "p90_s": round(p90, 2), "late_mean_s": round(float(t_arr[half:].mean()), 2) if len(t_arr) else 0.0,
        "late_p90_s": round(p90_late, 2), "proficient": bool(p90 > CP.PROFICIENT_S),
        "late_proficient": bool(p90_late > CP.PROFICIENT_S), "trainings": n_train,
        "dec_hz_first10": np.round(np.mean(ep_dec_hz[:10], 0), 2).tolist() if ep_dec_hz else [0.0, 0.0],
        "dec_hz_last10": np.round(np.mean(ep_dec_hz[-10:], 0), 2).tolist() if ep_dec_hz else [0.0, 0.0],
        "all_hz_first10": round(float(np.mean(ep_all_hz[:10])), 2) if ep_all_hz else 0.0,
        "all_hz_last10": round(float(np.mean(ep_all_hz[-10:])), 2) if ep_all_hz else 0.0,
        "weights": weights, "steps": [int(s) for s in steps_all], "wall_s": round(time.time() - t0, 1),
    }
    clv.write_json(path, res)
    g.beat(1, 1, force=True, wall_s=res["wall_s"], mean_s=res["mean_s"], p90_s=res["p90_s"])
    on_gpu = c.device.type == "cuda"
    del dev, c
    if on_gpu:
        torch.cuda.empty_cache()
    return res


def _safe_drift(job):
    try:
        return eval_drift(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def _safe_cycle(job):
    try:
        return eval_cycle(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def score_drift(drows: dict, seeds: tuple[int, ...]) -> dict:
    if any(drows.get((arm, sd)) is None for arm in DRIFT_ARMS for sd in seeds):
        return {"tested": False, "pass": False}
    runaways = sum(int(bool(drows[(arm, sd)]["runaway"])) for arm in DRIFT_ARMS for sd in seeds)
    vs_off, rr_rev, rr_off, sep_rev, sep_off, dec_rev, dec_off = [], [], [], [], [], [], []
    ws = []
    for sd in seeds:
        r_on, r_of = drows[("rev_mir_05", sd)], drows[("off", sd)]
        ws.append(r_on["weights"])
        for o_on, o_of in zip(r_on["org_rows"], r_of["org_rows"]):
            if not o_on["valid"]:
                continue
            rr_rev.append(o_on["rate_ratio"])
            rr_off.append(o_of["rate_ratio"])
            vs_off.append(o_on["rate_ratio"] / max(o_of["rate_ratio"], 1e-6))
            sep_rev.append(int(o_on["specific_end"]))
            sep_off.append(int(o_of["specific_end"]))
            dec_rev.extend(o_on["dec_end_hz"])
            dec_off.extend(o_of["dec_end_hz"])
    mean_vs = float(np.mean(vs_off)) if vs_off else 0.0
    sep_frac = float(np.mean(sep_rev)) if sep_rev else 0.0
    ie_max = max(w["ie_ratio"] for w in ws)
    passed = bool(runaways == 0 and (2.0 / 3.0) <= mean_vs <= 1.50 and ie_max <= 1.50 and sep_frac >= 0.75)
    return {
        "tested": True, "pass": passed, "runaways": runaways, "n_orgs": len(vs_off),
        "rate_ratio_rev": round(float(np.mean(rr_rev)), 3) if rr_rev else 0.0,
        "rate_ratio_off": round(float(np.mean(rr_off)), 3) if rr_off else 0.0,
        "rate_vs_off_mean": round(mean_vs, 3),
        "rate_vs_off_range": [round(float(min(vs_off)), 3), round(float(max(vs_off)), 3)] if vs_off else [0.0, 0.0],
        "dec_end_hz_rev": round(float(np.mean(dec_rev)), 2) if dec_rev else 0.0,
        "dec_end_hz_off": round(float(np.mean(dec_off)), 2) if dec_off else 0.0,
        "specific_rev": f"{sum(sep_rev)}/{len(sep_rev)}",
        "specific_off": f"{sum(sep_off)}/{len(sep_off)}",
        "specific_frac_rev": round(sep_frac, 4),
        "weights_rev": {
            "ee_gt10": round(float(np.mean([w["ee_gt10"] for w in ws])), 4),
            "ee_ratio": round(float(np.mean([w["ee_ratio"] for w in ws])), 4),
            "ie_ratio": round(float(np.mean([w["ie_ratio"] for w in ws])), 4),
            "ie_p99": round(float(max(w["ie_p99"] for w in ws)), 2),
        },
    }


def score_cycles(crows: dict, seeds: tuple[int, ...]) -> dict:
    if any(crows.get((m, sd)) is None for m in MODES for sd in seeds):
        return {"tested": False, "robbins_pass": False, "coach_pass": False}
    runaways = sum(int(bool(crows[(m, sd)]["runaway"])) for m in MODES for sd in seeds)
    by_mode = {}
    for m in MODES:
        rs = [crows[(m, sd)] for sd in seeds]
        ws = [r["weights"] for r in rs]
        by_mode[m] = {
            "mean_s": round(float(np.mean([r["mean_s"] for r in rs])), 2),
            "p90_mean_s": round(float(np.mean([r["p90_s"] for r in rs])), 2),
            "p90_median_s": round(float(np.median([r["p90_s"] for r in rs])), 2),
            "late_mean_s": round(float(np.mean([r["late_mean_s"] for r in rs])), 2),
            "late_p90_mean_s": round(float(np.mean([r["late_p90_s"] for r in rs])), 2),
            "proficient_share": round(float(np.mean([r["proficient"] for r in rs])), 4),
            "late_proficient_share": round(float(np.mean([r["late_proficient"] for r in rs])), 4),
            "episodes_mean": round(float(np.mean([r["episodes"] for r in rs])), 1),
            "trainings_mean": round(float(np.mean([r["trainings"] for r in rs])), 1),
            "all_hz_first10": round(float(np.mean([r["all_hz_first10"] for r in rs])), 2),
            "all_hz_last10": round(float(np.mean([r["all_hz_last10"] for r in rs])), 2),
            "per_chip_mean_s": [r["mean_s"] for r in rs],
            "per_chip_p90_s": [r["p90_s"] for r in rs],
            "weights": {
                "ee_gt10": round(float(np.mean([w["ee_gt10"] for w in ws])), 4),
                "ee_ratio": round(float(np.mean([w["ee_ratio"] for w in ws])), 4),
                "ie_ratio": round(float(np.mean([w["ie_ratio"] for w in ws])), 4),
                "ie_p99": round(float(max(w["ie_p99"] for w in ws)), 2),
            },
        }

    def cmp_arm(target: str) -> dict:
        out_c = {}
        for metric in ("mean_s", "p90_s", "late_mean_s", "late_p90_s"):
            a_v = np.asarray([crows[(target, sd)][metric] for sd in seeds], float)
            out_c[metric] = {}
            for ctrl in ("frozen", "random", "null"):
                b_v = np.asarray([crows[(ctrl, sd)][metric] for sd in seeds], float)
                d, p = T2.paired_ttest_gt0(a_v - b_v)
                out_c[metric][ctrl] = [d, p, int((a_v > b_v).sum())]
        return out_c

    vs_rob = cmp_arm("adaptive")
    vs_cch = cmp_arm("adaptive_coach")

    def beats_all(vs: dict, m_name: str) -> bool:
        prof = by_mode[m_name]["p90_mean_s"] > CP.PROFICIENT_S
        beat_m = all(vs["mean_s"][c_][0] > 0 and vs["mean_s"][c_][1] < 0.05 for c_ in ("frozen", "random", "null"))
        beat_p = all(vs["p90_s"][c_][0] > 0 and vs["p90_s"][c_][1] < 0.05 for c_ in ("frozen", "random", "null"))
        return bool(runaways == 0 and prof and (beat_m or beat_p))

    return {
        "tested": True, "runaways": runaways,
        "robbins_pass": beats_all(vs_rob, "adaptive"),
        "coach_pass": beats_all(vs_cch, "adaptive_coach"),
        "reflex_r_z_mean": round(float(np.mean([crows[("null", sd)]["reflex_r_z"] for sd in seeds])), 3),
        "reflex_r_sum_mean": round(float(np.mean([crows[("null", sd)]["reflex_r_sum"] for sd in seeds])), 3),
        "by_mode": by_mode, "vs_adaptive": vs_rob, "vs_adaptive_coach": vs_cch,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/app4a_cartpole_v2")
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
    pz = dict(SMOKE_4A) if a.smoke else dict(PROTO_4A)
    seeds = (0,) if a.smoke else SEEDS
    b_init = out / "budget.json"
    used_h = float(json.loads(b_init.read_text()).get("gpu_s", 0.0)) / 3600.0 if (not a.smoke and b_init.exists()) else 0.0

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

    def seed_map_cached(sd: int) -> bool:
        if a.smoke or a.score_only:
            return False
        st = S2B.map_stem_p(ARM_NAME, ARM_PARAMS, sd, pz_map, model)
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
        all_rows, quads_out = [], {}
        for sd in seeds:
            mr = load_json(S2B.map_stem_p(ARM_NAME, ARM_PARAMS, sd, pz_map, model))
            if mr:
                all_rows.append(mr)
                quads_out[str(sd)] = sum(q is not None for q in mr.get("quads", []))
        drows, crows = {}, {}
        for sd in seeds:
            for arm in DRIFT_ARMS:
                r = load_json(stem_drift(arm, sd, pz, model))
                drows[(arm, sd)] = r
                if r:
                    all_rows.append(r)
            for m in MODES:
                r = load_json(stem_cycle(m, sd, pz, model))
                crows[(m, sd)] = r
                if r:
                    all_rows.append(r)
        res_drift = score_drift(drows, seeds)
        res_cp = score_cycles(crows, seeds)
        unseen = tuple(sd for sd in seeds if sd >= 2)
        res_cp_unseen = score_cycles(crows, unseen) if unseen else {"tested": False}
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        summary = {
            "rule": RULE, "arm": ARM_NAME, "params": ARM_PARAMS, "plast": PLAST_CFG,
            "seeds": list(seeds), "proto": {"map": pz_map, "app4a": pz},
            "gpu_h": gpu_h, "used_h": uh, "quads": quads_out,
            "part1_drift": res_drift, "part2_cartpole": res_cp,
            "part2_cartpole_unseen_s2_3": res_cp_unseen,
            "drift_pass": bool(res_drift.get("pass")),
            "robbins_pass": bool(res_cp.get("robbins_pass")),
            "coach_pass": bool(res_cp.get("coach_pass")),
        }
        clv.write_json(out / "app4a_cartpole.json", summary)
        return summary

    if not a.score_only:
        map_jobs = [(ARM_NAME, ARM_PARAMS, sd, pz_map, model, str(out)) for sd in seeds if not seed_map_cached(sd)]
        run_and_budget(S2B._safe_map_p, map_jobs)
        save_now()
        for sd in seeds:
            for arm in DRIFT_ARMS:
                if not a.smoke and used_h >= BUDGET_H:
                    break
                run_and_budget(_safe_drift, [(arm, sd, pz, pz_map, model, str(out))])
                save_now()
        for sd in seeds:
            for m in MODES:
                if not a.smoke and used_h >= BUDGET_H:
                    break
                run_and_budget(_safe_cycle, [(m, sd, pz, pz_map, model, str(out))])
                save_now()

    summary = save_now()
    bm = (summary["part2_cartpole"].get("by_mode") or {})
    print(json.dumps({
        "drift_pass": summary["drift_pass"], "robbins_pass": summary["robbins_pass"],
        "coach_pass": summary["coach_pass"], "gpu_h": summary["gpu_h"], "used_h": summary["used_h"],
        "mean_s": {m: (bm.get(m) or {}).get("mean_s") for m in MODES},
        "p90_s": {m: (bm.get(m) or {}).get("p90_mean_s") for m in MODES},
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()
