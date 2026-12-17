from __future__ import annotations

import argparse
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
import closed_loop_vestibular as clv  # noqa: E402
import drift_organoid as D  # noqa: E402
import stage1_v2 as S1  # noqa: E402
import stage19_v2 as S19  # noqa: E402
import tier1_v2 as T1  # noqa: E402
import tier2_v2 as T2  # noqa: E402

from biocompute.culture.plasticity import STDP, Chain, Heterosynaptic, InhibitoryScaling  # noqa: E402
from biocompute.device import SimulatedBiocomputer  # noqa: E402
from biocompute.runguard import Guard, job_key  # noqa: E402

BUDGET_H = 4.5
ARM_NAME = T1.ARM_NAME
ARM_PARAMS = dict(T1.ARM_PARAMS)
SEEDS = (0, 1)
ARMS_IS = ("mult_is3", "mult_is1", "rev_is3")
CL_ARMS = ("mult_is3", "mult_is1", "rev_is3")
PLAST_IS = {
    "off": {"rule": "off"},
    "mult_is3": {"rule": "pair", "stdp_scale": 0.05, "multiplicative": True, "het_beta": 1e-3,
                 "inh_scaling_eta": 3e-6, "inh_tau_ms": 20000.0, "w_max_inh": 14.0},
    "mult_is1": {"rule": "pair", "stdp_scale": 0.05, "multiplicative": True, "het_beta": 1e-3,
                 "inh_scaling_eta": 1e-6, "inh_tau_ms": 20000.0, "w_max_inh": 14.0},
    "rev_is3": {"rule": "reversed", "stdp_scale": 0.50, "multiplicative": False, "het_beta": 1e-3,
                "inh_scaling_eta": 3e-6, "inh_tau_ms": 20000.0, "w_max_inh": 14.0},
}
PROTO_STAB = dict(warm_s=30.0, task_s=600.0, minute_s=60.0, slot_ms=500.0, pulse_gap_ms=10.0, charge_pc=400.0,
                  chunk_ms=1000.0)
SMOKE_STAB = dict(warm_s=1.0, task_s=30.0, minute_s=7.5, slot_ms=500.0, pulse_gap_ms=10.0, charge_pc=400.0,
                  chunk_ms=500.0)
RULE = dict(
    model="m1_r155 (exact Stage 1.9 winner, zero retuning) across seeds 0 and 1 (8 organoids, 8/8 quads)",
    mechanism="replace spike-pair Vogels iSTDP (istdp_eta=0.0025) with slow rate-based InhibitoryScaling on I->E "
              "(tau_rate_ms=20000, every_ms=200, w_max_inh=14.0, eta=3e-6 or 1e-6) alongside unchanged STDP + "
              "Heterosynaptic(beta=1e-3)",
    tests="Part 1: 10-min open-loop stability (off, mult_is3, mult_is1, rev_is3) with per-minute weight traces; "
          "Part 2: Test 2B paired conditioning (ltp_pair, ltd_pair, unpaired, off; 200 pairings @ 1 Hz + 30 s washout); "
          "Part 3: Test 2C closed-loop coached 2-block reversal (coached, random_coached, none, frozen_coached + 30 s "
          "frozen retention)",
    gates="10-min stability: 0 runaways, 0 takeovers, score_plast ok=True on pooled & seed=1, ee_gt10>=0.05, ie_p99<=3.0; "
          "2B pair_pass: timing diff Delta_sel(ltp)-Delta_sel(ltd)>0.05 (p<0.05, >=6/8 same sign) AND ltp_pair>0 beating "
          "both off & unpaired (p<0.05); "
          "2C coached pass: online>=0.60 & >=+0.10 above frozen/random/none (p<0.05, >=6/8 wins) AND 30 s frozen "
          "retention>=0.58 beating frozen/random (p<0.05)",
    cap_h=BUDGET_H,
)


def is_rev_arm(arm_name: str) -> bool:
    return PLAST_IS[arm_name].get("rule") == "reversed"


def pair_lag_of(arm_name: str) -> float:
    return 12.0 if is_rev_arm(arm_name) else 10.0


def pair_spec_is(arm_name: str, cond: str, enc_ch: int, dec_ch: int, amp: float,
                 unpaired_ms: float) -> tuple[list[int], list[float], list[float]]:
    if cond == "unpaired":
        return [enc_ch, dec_ch], [0.0, unpaired_ms], [amp, amp]
    lag = pair_lag_of(arm_name)
    dec_first = (cond == "ltp_pair") if is_rev_arm(arm_name) else (cond == "ltd_pair")
    if dec_first:
        return [dec_ch, enc_ch], [0.0, lag], [amp, amp]
    return [enc_ch, dec_ch], [0.0, lag], [amp, amp]


def make_is_rules(arm_cfg: dict, culture, targets):
    if arm_cfg["rule"] == "off":
        return None
    base = dict(D.BASE[arm_cfg["rule"]])
    k = arm_cfg["stdp_scale"] * (culture.cfg.w_ee_ns / culture.cfg.w_max if arm_cfg["rule"] == "reversed" else 1.0)
    base["a_plus"], base["a_minus"] = base["a_plus"] * k, base["a_minus"] * k
    rules = [STDP(**base, multiplicative=arm_cfg["multiplicative"], istdp_eta=0.0, w_max_inh=arm_cfg["w_max_inh"])]
    if arm_cfg.get("het_beta"):
        rules.append(Heterosynaptic(beta=arm_cfg["het_beta"]))
    if arm_cfg.get("inh_scaling_eta"):
        rules.append(InhibitoryScaling(eta=arm_cfg["inh_scaling_eta"], tau_rate_ms=arm_cfg["inh_tau_ms"],
                                       every_ms=200.0, w_max_inh=arm_cfg["w_max_inh"]))
    for r in rules:
        if hasattr(r, "set_targets"):
            r.set_targets(culture, targets)
    return Chain(*rules)


def stem_stab(arm_name: str, cfg: dict, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"is_stab_{arm_name}_s{seed}", {"params": ARM_PARAMS, "arm": arm_name, "plast": cfg, "seed": seed,
                                                   "proto": pz, "model": model})


def stem_2b(arm_name: str, cfg: dict, cond: str, target: int, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"is_2b_{arm_name}_{cond}_w{target}_s{seed}",
                   {"params": ARM_PARAMS, "arm": arm_name, "plast": cfg, "cond": cond, "target": target, "seed": seed,
                    "proto": pz, "model": model})


def stem_2c(arm_name: str, cfg: dict, mode: str, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"is_2c_{arm_name}_{mode}_s{seed}",
                   {"params": ARM_PARAMS, "arm": arm_name, "plast": cfg, "mode": mode, "seed": seed, "proto": pz,
                    "model": model})


def eval_stab(job: tuple) -> dict:
    arm_name, cfg, seed, pz, pz_map, model, out = job
    st = stem_stab(arm_name, cfg, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = T2.load_map(Path(out), seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"is_stab:{arm_name}:s{seed}", Path(out) / "heartbeat")
    dev, wpack = T2.build_dev(seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    c.plasticity = make_is_rules(cfg, c, targets.to(c.device))
    n_slots = int(round(pz["task_s"] * 1000.0 / pz["slot_ms"]))
    slots_per_min = max(1, int(round(pz["minute_s"] * 1000.0 / pz["slot_ms"])))
    amp = pz["charge_pc"] / S1.F.MAX_PC
    et, ec, st_t, st_k, mtrace = [], [], [], [], []
    t_start = float(c.t_ms)
    runaway = False
    for i in range(n_slots):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} at slot {i}/{n_slots}")
        k = i % 2
        chans = [8 * w + q["enc"][k] for w, q in enumerate(quads) if q is not None]
        if chans:
            st_t.append(float(c.t_ms))
            st_k.append(k)
            n = len(chans)
            T2.deliver_pulses(dev, chans * 2, [0.0] * n + [pz["pulse_gap_ms"]] * n, [amp] * (2 * n))
        at = float(c.t_ms)
        b = dev.step(pz["slot_ms"])
        et.append(at + b.times_ms)
        ec.append(b.channels.astype(np.int16))
        if (i + 1) % slots_per_min == 0:
            mtrace.append({"min": (i + 1) // slots_per_min} | T1.weight_snapshot(c, *wpack))
        if g.due():
            g.check(bool(torch.isfinite(c.v).all() and torch.isfinite(c.w).all()), "culture state has NaN/Inf")
            g.check(bool((c.w >= 0).all()), "negative weights")
            g.beat(i, n_slots, phase="task")
            if i >= 20 and rest_hz:
                cur_hz = len(b.channels) / (dev.n_channels * pz["slot_ms"] / 1000.0)
                if cur_hz > D.RUNAWAY * max(float(np.mean(rest_hz)), 0.1):
                    runaway = True
                    break
    T = np.concatenate(et) if et else np.zeros(0, float)
    CH = np.concatenate(ec).astype(int) if ec else np.zeros(0, int)
    o = np.argsort(T, kind="stable")
    T, CH = T[o], CH[o]
    st_t_a, st_k_a = np.asarray(st_t, float), np.asarray(st_k, int)
    mins = max(1, int(round(pz["task_s"] / pz["minute_s"])))
    wells = []
    for w, q in enumerate(quads):
        m = (CH >= 8 * w) & (CH < 8 * w + 8)
        dur = max((float(c.t_ms) - t_start) / 1000.0, 1e-6)
        task_hz = float(m.sum() / (8.0 * dur))
        ratio = task_hz / max(rest_hz[w], 0.05)
        rec = {"well": w, "quad": q, "rest_hz": round(rest_hz[w], 4), "task_hz": round(task_hz, 4),
               "rate_ratio": round(ratio, 3)}
        if q is not None and len(st_t_a):
            dec = [8 * w + d for d in q["dec"]]
            mg = D.minute_gains(T, CH, st_t_a, st_k_a, dec, t_start, pz["minute_s"] * 1000.0, mins)
            tail = np.nanmean(mg[-min(3, mins):], axis=0)
            rec |= {"own": [round(float(tail[0, 0]), 3), round(float(tail[1, 1]), 3)],
                    "cross": [round(float(abs(tail[0, 1])), 3), round(float(abs(tail[1, 0])), 3)]}
        wells.append(rec)
    res = {"kind": "stab", "arm": arm_name, "seed": seed, "stem": st, "runaway": runaway,
           "weights": T1.weight_snapshot(c, *wpack), "minute_trace": mtrace, "wells": wells,
           "wall_s": round(time.time() - t0, 1)}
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


def _safe_stab(job):
    try:
        return eval_stab(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def eval_2b_is(job: tuple) -> dict:
    arm_name, cfg, cond, target, seed, pz, pz_map, model, out = job
    st = stem_2b(arm_name, cfg, cond, target, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = T2.load_map(Path(out), seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"is2b:{arm_name}:{cond}:w{target}:s{seed}", Path(out) / "heartbeat")
    dev, wpack = T2.build_dev(seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    amp = pz["charge_pc"] / S1.F.MAX_PC
    pre_dec, pre_all7 = T2.balanced_probe(dev, quads, pz["probe_n"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp, g,
                                          st, "pre")
    c.plasticity = make_is_rules(cfg, c, targets.to(c.device))
    runaway = False
    recent = []
    for i in range(pz["n_pair"]):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} at pair {i}/{pz['n_pair']}")
        chs, tts, amps = [], [], []
        for w, q in enumerate(quads):
            if q is None:
                continue
            ch, tt, am = pair_spec_is(arm_name, cond, 8 * w + q["enc"][target], 8 * w + q["dec"][target], amp,
                                      pz["unpaired_ms"])
            chs.extend(ch)
            tts.extend(tt)
            amps.extend(am)
        T2.deliver_pulses(dev, chs, tts, amps)
        b = dev.step(pz["pair_isi_ms"])
        recent.append(len(b.channels))
        if (i + 1) % 25 == 0:
            hz = sum(recent[-25:]) / (dev.n_channels * 25.0 * pz["pair_isi_ms"] / 1000.0)
            if hz > D.RUNAWAY * max(float(np.mean(rest_hz)), 0.1):
                runaway = True
                break
        if g.due():
            g.check(bool(torch.isfinite(c.v).all() and torch.isfinite(c.w).all()), "culture state has NaN/Inf")
            g.check(bool((c.w >= 0).all()), "negative weights")
            g.beat(i, pz["n_pair"], phase="pair")
    weights = T1.weight_snapshot(c, *wpack)
    if not runaway:
        T2.step_quiet(dev, pz["wash_s"], pz["chunk_ms"], g, st, "wash")
        post_dec, post_all7 = T2.balanced_probe(dev, quads, pz["probe_n"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp,
                                                g, st, "post")
    else:
        post_dec, post_all7 = [[0.0, 0.0]] * 4, [[0.0, 0.0]] * 4
    res = {"kind": "2b", "arm": arm_name, "cond": cond, "target": target, "seed": seed, "stem": st, "runaway": runaway,
           "weights": weights, "pre_dec": pre_dec, "post_dec": post_dec, "pre_all7": pre_all7, "post_all7": post_all7,
           "wall_s": round(time.time() - t0, 1)}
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


def _safe_2b_is(job):
    try:
        return eval_2b_is(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def eval_2c_is(job: tuple) -> dict:
    arm_name, cfg, mode, seed, pz, pz_map, model, out = job
    st = stem_2c(arm_name, cfg, mode, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = T2.load_map(Path(out), seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"is2c:{arm_name}:{mode}:s{seed}", Path(out) / "heartbeat")
    dev, wpack = T2.build_dev(seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    amp = pz["charge_pc"] / S1.F.MAX_PC
    rng = np.random.default_rng(5000 + seed)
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
    is_frozen = mode.startswith("frozen_")
    c.plasticity = None if is_frozen else make_is_rules(cfg, c, targets.to(c.device))
    pair_arm = "rev_is3" if mode == "frozen_coached_rev" else ("mult_is3" if mode == "frozen_coached_mult" else arm_name)
    runaway = False
    blocks_out = []
    for bi, target in enumerate((0, 1)):
        if runaway:
            break
        trial_choices, trial_scores, trial_fb = [], [], []
        for ti in range(pz["block_trials"]):
            if clv.stop_requested():
                raise clv.Stopped(f"{st} in b{bi} t{ti}/{pz['block_trials']}")
            a, b_ = T2.dual_probe_trial(dev, quads, pz["probe_reps"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp)
            scores = (a - b_) - bias
            choices = [0 if scores[w] > 0 else (1 if scores[w] < 0 else int(rng.integers(2))) for w in range(4)]
            trial_choices.append(choices)
            trial_scores.append([round(float(x), 3) for x in scores])
            fb_given = [0] * 4
            if mode == "none":
                dev.step(pz["fb_s"] * 1000.0)
            else:
                rem_ms = pz["fb_s"] * 1000.0 - pz["fb_reps"] * pz["fb_isi_ms"]
                act_k = []
                for w, q in enumerate(quads):
                    if q is None:
                        act_k.append(None)
                    elif mode == "random_coached":
                        if rng.random() < 0.5:
                            act_k.append(int(rng.integers(2)))
                            fb_given[w] = 1
                        else:
                            act_k.append(None)
                    elif choices[w] == target:
                        act_k.append(None)
                    else:
                        act_k.append(target)
                        fb_given[w] = 1
                for _ in range(pz["fb_reps"]):
                    chs, tts, amps = [], [], []
                    for w, k_a in enumerate(act_k):
                        if k_a is None:
                            continue
                        q = quads[w]
                        ch, tt, am = pair_spec_is(pair_arm, "ltp_pair", 8 * w + q["enc"][k_a], 8 * w + q["dec"][k_a],
                                                  amp, 100.0)
                        chs.extend(ch)
                        tts.extend(tt)
                        amps.extend(am)
                    T2.deliver_pulses(dev, chs, tts, amps)
                    dev.step(pz["fb_isi_ms"])
                if rem_ms > 0:
                    dev.step(rem_ms)
            trial_fb.append(fb_given)
            rec_b = dev.step(pz["recover_s"] * 1000.0)
            rec_hz = len(rec_b.channels) / (dev.n_channels * pz["recover_s"])
            if rec_hz > D.RUNAWAY * max(float(np.mean(rest_hz)), 0.1):
                runaway = True
                break
            if g.due():
                g.check(bool(torch.isfinite(c.v).all() and torch.isfinite(c.w).all()), "culture state has NaN/Inf")
                g.check(bool((c.w >= 0).all()), "negative weights")
                g.beat(bi * pz["block_trials"] + ti, 2 * pz["block_trials"], phase=f"cl_b{bi}")
        w_blk = T1.weight_snapshot(c, *wpack)
        ret_acc, ret_score = [0.5] * 4, [0.0] * 4
        if not runaway:
            T2.step_quiet(dev, pz["wash_s"], pz["chunk_ms"], g, st, f"wash_b{bi}")
            saved_p = c.plasticity
            c.plasticity = None
            ret_gap = max(100.0, pz["ret_isi_ms"] - probe_dur)
            r_ch = np.zeros((pz["ret_n"], 4), int)
            r_sc = np.zeros((pz["ret_n"], 4), float)
            for ri in range(pz["ret_n"]):
                a, b_ = T2.dual_probe_trial(dev, quads, pz["probe_reps"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp)
                sc = (a - b_) - bias
                r_sc[ri] = sc
                for w in range(4):
                    r_ch[ri, w] = 0 if sc[w] > 0 else (1 if sc[w] < 0 else int(rng.integers(2)))
                dev.step(ret_gap)
            c.plasticity = saved_p
            ret_acc = [round(float((r_ch[:, w] == target).mean()), 4) for w in range(4)]
            ret_score = [round(float(r_sc[:, w].mean()), 4) for w in range(4)]
        tc_arr = np.asarray(trial_choices, int) if trial_choices else np.zeros((0, 4), int)
        ts_arr = np.asarray(trial_scores, float) if trial_scores else np.zeros((0, 4), float)
        half = len(tc_arr) // 2
        blocks_out.append({
            "block": bi, "target": target,
            "acc_all": [round(float((tc_arr[:, w] == target).mean()), 4) if len(tc_arr) else 0.5 for w in range(4)],
            "acc_late": [round(float((tc_arr[half:, w] == target).mean()), 4) if len(tc_arr[half:]) else 0.5 for w in range(4)],
            "score_late": [round(float(ts_arr[half:, w].mean()), 4) if len(ts_arr[half:]) else 0.0 for w in range(4)],
            "ret_acc": ret_acc, "ret_score": ret_score,
            "fb_trials": [int(sum(row[w] for row in trial_fb)) for w in range(4)], "weights": w_blk,
        })
    res = {"kind": "2c", "arm": arm_name, "mode": mode, "seed": seed, "stem": st, "runaway": runaway,
           "bias": [round(float(x), 4) for x in bias], "blocks": blocks_out,
           "weights": T1.weight_snapshot(c, *wpack), "wall_s": round(time.time() - t0, 1)}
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


def _safe_2c_is(job):
    try:
        return eval_2c_is(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def score_stab(rows_by_arm: dict, seeds: tuple[int, ...]) -> dict:
    off_rows = [rows_by_arm["off"].get(s_) for s_ in seeds]
    if any(r is None for r in off_rows):
        return {"tested": False}
    off_pool = S19.pool_plast_rows(off_rows)
    out = {"off_eligible": S1.score_plast(off_pool, off_pool)["eligible"],
           "off_by_seed": {str(s_): S1.score_plast(rows_by_arm["off"][s_], rows_by_arm["off"][s_])["eligible"]
                           for s_ in seeds}}
    for an in ARMS_IS:
        arows = [rows_by_arm[an].get(s_) for s_ in seeds]
        if any(r is None for r in arows):
            out[an] = {"tested": False, "pass": False}
            continue
        pooled = S19.summarize_plast_pooled(off_rows, arows)
        by_s = {f"seed{s_}": S19.summarize_plast_seed(rows_by_arm["off"][s_], rows_by_arm[an][s_]) for s_ in seeds}
        w = pooled["weights"]
        s1_ok = by_s["seed1"]["ok"] if "seed1" in by_s else pooled["ok"]
        ok = bool(pooled["ok"] and s1_ok and not any(r.get("runaway") for r in arows)
                  and w["ee_gt10"] >= 0.05 and w["ie_ratio"] <= 2.0 and w["ie_p99_max"] <= 3.0)
        out[an] = {"tested": True, "pass": ok, "pooled": pooled, **by_s}
    return out


def score_2b_is(rows_by_arm: dict, seeds: tuple[int, ...]) -> dict:
    def extract(an: str, cond: str, pre_k: str = "pre_dec", post_k: str = "post_dec") -> np.ndarray | None:
        rs = rows_by_arm.get(an, {})
        xs = []
        for s_ in seeds:
            r0, r1 = rs.get((cond, 0, s_)), rs.get((cond, 1, s_))
            if r0 is None or r1 is None:
                return None
            xs.extend(T2.pair_selectivity(r0, r1, pre_k, post_k).tolist())
        return np.asarray(xs, float)

    off_d = extract("off", "ltp_pair")
    out = {"off": None if off_d is None else {"mean": round(float(off_d.mean()), 4),
                                              "per_org": [round(float(x), 4) for x in off_d]}}
    for an in ARMS_IS:
        ltp, ltd, unp = extract(an, "ltp_pair"), extract(an, "ltd_pair"), extract(an, "unpaired")
        ltp7, ltd7 = extract(an, "ltp_pair", "pre_all7", "post_all7"), extract(an, "ltd_pair", "pre_all7", "post_all7")
        rs = rows_by_arm.get(an, {})
        if ltp is None or ltd is None or unp is None or off_d is None:
            out[an] = {"tested": False, "pass": False}
            continue
        runaways = sum(bool(r.get("runaway")) for r in rs.values() if r is not None)
        tdiff, p_tdiff = T2.paired_ttest_gt0(ltp - ltd)
        tdiff7, p_tdiff7 = T2.paired_ttest_gt0(ltp7 - ltd7)
        ltp_off, p_ltp_off = T2.paired_ttest_gt0(ltp - off_d)
        ltp_unp, p_ltp_unp = T2.paired_ttest_gt0(ltp - unp)
        ltd_off, p_ltd_off = T2.paired_ttest_gt0(off_d - ltd)
        ltd_unp, p_ltd_unp = T2.paired_ttest_gt0(unp - ltd)
        same_n = int(((ltp - ltd) > 0).sum())
        n_org = len(ltp)
        ltp_pos_sep = float(ltp.mean()) > 0 and ltp_off > 0 and p_ltp_off < 0.05 and ltp_unp > 0 and p_ltp_unp < 0.05
        ws = {cnd: [rs[(cnd, t, s_)]["weights"] for t in (0, 1) for s_ in seeds] for cnd in ("ltp_pair", "ltd_pair", "unpaired")}
        w_sum = {cnd: {"ee_gt10": round(float(np.mean([w["ee_gt10"] for w in wl])), 4),
                       "ie_ratio": round(float(np.mean([w["ie_ratio"] for w in wl])), 4),
                       "ie_p99": round(float(max(w["ie_p99"] for w in wl)), 2)} for cnd, wl in ws.items()}
        ok = bool(runaways == 0 and tdiff > 0.05 and p_tdiff < 0.05 and same_n >= math.ceil(0.75 * n_org) and ltp_pos_sep)
        out[an] = {
            "tested": True, "pass": ok, "runaways": runaways,
            "ltp_mean": round(float(ltp.mean()), 4), "ltd_mean": round(float(ltd.mean()), 4),
            "unpaired_mean": round(float(unp.mean()), 4),
            "timing_diff": tdiff, "p_timing_diff": p_tdiff, "same_sign_orgs": same_n, "n_orgs": n_org,
            "timing_diff_all7": tdiff7, "p_timing_diff_all7": p_tdiff7,
            "ltp_vs_off": [ltp_off, p_ltp_off], "ltp_vs_unpaired": [ltp_unp, p_ltp_unp],
            "ltd_below_off": [ltd_off, p_ltd_off], "ltd_below_unpaired": [ltd_unp, p_ltd_unp],
            "weights": w_sum,
            "per_org": {"ltp": [round(float(x), 4) for x in ltp], "ltd": [round(float(x), 4) for x in ltd],
                        "unpaired": [round(float(x), 4) for x in unp]},
        }
    return out


def score_2c_is(rows_by_arm: dict, seeds: tuple[int, ...]) -> dict:
    def extract(an: str, mode: str):
        rs = rows_by_arm.get(an, {})
        on_v, ret_v, b0_v, b1_v, sc_v, rsc_v = [], [], [], [], [], []
        runaways = 0
        for s_ in seeds:
            r = rs.get((mode, s_))
            if r is None:
                return None
            runaways += int(bool(r.get("runaway")))
            blks = r.get("blocks") or []
            if len(blks) < 2:
                return None
            for w in range(4):
                b0, b1 = blks[0]["acc_late"][w], blks[1]["acc_late"][w]
                r0, r1 = blks[0]["ret_acc"][w], blks[1]["ret_acc"][w]
                b0_v.append(b0)
                b1_v.append(b1)
                on_v.append(0.5 * (b0 + b1))
                ret_v.append(0.5 * (r0 + r1))
                sc_v.append(blks[0]["score_late"][w] - blks[1]["score_late"][w])
                rsc_v.append(blks[0]["ret_score"][w] - blks[1]["ret_score"][w])
        return (np.asarray(on_v, float), np.asarray(ret_v, float), np.asarray(b0_v, float), np.asarray(b1_v, float),
                np.asarray(sc_v, float), np.asarray(rsc_v, float), runaways)

    frozen = {}
    for fm in ("frozen_coached_mult", "frozen_coached_rev"):
        ex = extract("off", fm)
        if ex is not None:
            on_v, ret_v, b0_v, b1_v, sc_v, rsc_v, rn = ex
            frozen[fm] = {"online": round(float(on_v.mean()), 4), "retention": round(float(ret_v.mean()), 4),
                          "b0": round(float(b0_v.mean()), 4), "b1": round(float(b1_v.mean()), 4),
                          "score_shift": round(float(sc_v.mean()), 4), "ret_score_shift": round(float(rsc_v.mean()), 4),
                          "runaways": rn, "_on": on_v, "_ret": ret_v}
    out = {"frozen": {k: {fk: fv for fk, fv in v.items() if not fk.startswith("_")} for k, v in frozen.items()}}
    for an in CL_ARMS:
        ex_a, ex_r, ex_n = extract(an, "coached"), extract(an, "random_coached"), extract(an, "none")
        fm = "frozen_coached_rev" if is_rev_arm(an) else "frozen_coached_mult"
        fr = frozen.get(fm)
        if ex_a is None or ex_r is None or ex_n is None or fr is None:
            out[an] = {"tested": False, "pass": False}
            continue
        on_a, ret_a, b0_a, b1_a, sc_a, rsc_a, run_a = ex_a
        on_r, ret_r = ex_r[0], ex_r[1]
        on_n, ret_n = ex_n[0], ex_n[1]
        on_f, ret_f = fr["_on"], fr["_ret"]
        d_f, p_f = T2.paired_ttest_gt0(on_a - on_f)
        d_r, p_r = T2.paired_ttest_gt0(on_a - on_r)
        d_n, p_n = T2.paired_ttest_gt0(on_a - on_n)
        dr_f, pr_f = T2.paired_ttest_gt0(ret_a - ret_f)
        dr_r, pr_r = T2.paired_ttest_gt0(ret_a - ret_r)
        n_org = len(on_a)
        wins_f, wins_r, wins_n = int((on_a > on_f).sum()), int((on_a > on_r).sum()), int((on_a > on_n).sum())
        min_w = math.ceil(0.75 * n_org)
        on_ok = bool(float(on_a.mean()) >= 0.60 and d_f >= 0.10 and p_f < 0.05 and d_r >= 0.10 and p_r < 0.05
                     and d_n >= 0.10 and p_n < 0.05 and min(wins_f, wins_r, wins_n) >= min_w)
        ret_ok = bool(float(ret_a.mean()) >= 0.58 and dr_f > 0 and pr_f < 0.05 and dr_r > 0 and pr_r < 0.05)
        ws = [rows_by_arm[an][("coached", s_)]["weights"] for s_ in seeds]
        out[an] = {
            "tested": True, "pass": bool(run_a == 0 and on_ok and ret_ok), "runaways": run_a,
            "online_ok": on_ok, "retention_ok": ret_ok,
            "online": round(float(on_a.mean()), 4), "b0_online": round(float(b0_a.mean()), 4),
            "b1_online": round(float(b1_a.mean()), 4), "retention": round(float(ret_a.mean()), 4),
            "score_shift": round(float(sc_a.mean()), 4), "ret_score_shift": round(float(rsc_a.mean()), 4),
            "random_online": round(float(on_r.mean()), 4), "random_retention": round(float(ret_r.mean()), 4),
            "none_online": round(float(on_n.mean()), 4), "none_retention": round(float(ret_n.mean()), 4),
            "vs_frozen": [d_f, p_f, wins_f], "vs_random": [d_r, p_r, wins_r], "vs_none": [d_n, p_n, wins_n],
            "ret_vs_frozen": [dr_f, pr_f], "ret_vs_random": [dr_r, pr_r],
            "weights": {"ee_gt10": round(float(np.mean([w["ee_gt10"] for w in ws])), 4),
                        "ie_ratio": round(float(np.mean([w["ie_ratio"] for w in ws])), 4),
                        "ie_p99": round(float(max(w["ie_p99"] for w in ws)), 2)},
            "per_org_online": [round(float(x), 4) for x in on_a],
            "per_org_ret": [round(float(x), 4) for x in ret_a],
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/tier2b_is_v2")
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
    pz_map = dict(T2.SMOKE_MAP) if a.smoke else dict(T2.PROTO_MAP)
    pz_stab = dict(SMOKE_STAB) if a.smoke else dict(PROTO_STAB)
    pz_2b = dict(T2.SMOKE_2B) if a.smoke else dict(T2.PROTO_2B)
    pz_2c = dict(T2.SMOKE_2C) if a.smoke else dict(T2.PROTO_2C)
    seeds = (0,) if a.smoke else SEEDS
    arms = (ARMS_IS[0],) if a.smoke else ARMS_IS
    used_h = 0.0

    def run_and_budget(fn, jobs):
        nonlocal used_h
        if a.score_only or not jobs:
            return []
        res = S1.run_pool(fn, jobs, a.workers)
        used_h = S1.add_budget(out, res)
        return res

    if not a.score_only:
        run_and_budget(T2._safe_map, [(s_, pz_map, model, str(out)) for s_ in seeds])
    maps = {s_: T2.load_json(out, T2.map_stem(s_, pz_map, model)) for s_ in seeds}

    stab_rows = {an: {} for an in ("off",) + ARMS_IS}
    rows_2b = {an: {} for an in ("off",) + ARMS_IS}
    rows_2c = {an: {} for an in ("off",) + ARMS_IS}

    def collect_all():
        for an in ("off",) + ARMS_IS:
            cfg = PLAST_IS[an]
            for s_ in seeds:
                stab_rows[an][s_] = T2.load_json(out, stem_stab(an, cfg, s_, pz_stab, model))
            conds = ("ltp_pair",) if an == "off" else ("ltp_pair", "ltd_pair", "unpaired")
            for cond in conds:
                for tgt in (0, 1):
                    for s_ in seeds:
                        rows_2b[an][(cond, tgt, s_)] = T2.load_json(out, stem_2b(an, cfg, cond, tgt, s_, pz_2b, model))
            modes = ("frozen_coached_mult", "frozen_coached_rev") if an == "off" else ("coached", "random_coached", "none")
            for mode in modes:
                for s_ in seeds:
                    rows_2c[an][(mode, s_)] = T2.load_json(out, stem_2c(an, cfg, mode, s_, pz_2c, model))

    def save_now():
        collect_all()
        s_st = score_stab(stab_rows, seeds)
        s_2b = score_2b_is(rows_2b, seeds)
        s_2c = score_2c_is(rows_2c, seeds)
        all_rows = [r for r in maps.values() if r] + [
            r for grp in (stab_rows, rows_2b, rows_2c) for d in grp.values() for r in d.values() if r]
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        verdict = {
            "stab_pass": [an for an in ARMS_IS if (s_st.get(an) or {}).get("pass")],
            "pair_pass": [an for an in ARMS_IS if (s_2b.get(an) or {}).get("pass")],
            "cl_coached_pass": [an for an in CL_ARMS if (s_2c.get(an) or {}).get("pass")],
        }
        summary = {
            "rule": RULE, "arm": ARM_NAME, "seeds": list(seeds), "arms": list(arms),
            "plast": {k: PLAST_IS[k] for k in ("off",) + arms},
            "proto": {"map": pz_map, "stab": pz_stab, "2b": pz_2b, "2c": pz_2c},
            "gpu_h": gpu_h, "used_h": uh,
            "quads": {str(s_): sum(q is not None for q in (maps[s_] or {}).get("quads", [])) for s_ in seeds},
            "stability_10m": s_st, "test_2b_pair": s_2b, "test_2c_coached": s_2c, "verdict": verdict,
        }
        (out / "tier2b_is.json").write_text(json.dumps(summary, indent=1))
        return summary

    if not a.score_only:
        for an in ("off",) + arms:
            if not a.smoke and used_h >= BUDGET_H:
                break
            jobs = [(an, PLAST_IS[an], s_, pz_stab, pz_map, model, str(out)) for s_ in seeds]
            run_and_budget(_safe_stab, jobs)
            save_now()
        for an in ("off",) + arms:
            conds = ("ltp_pair",) if an == "off" else ("ltp_pair", "ltd_pair", "unpaired")
            for cond in conds:
                if not a.smoke and used_h >= BUDGET_H:
                    break
                jobs = [(an, PLAST_IS[an], cond, tgt, s_, pz_2b, pz_map, model, str(out)) for tgt in (0, 1) for s_ in seeds]
                run_and_budget(_safe_2b_is, jobs)
                save_now()
        fmodes = ("frozen_coached_mult",) if a.smoke else ("frozen_coached_mult", "frozen_coached_rev")
        for fm in fmodes:
            if not a.smoke and used_h >= BUDGET_H:
                break
            jobs = [("off", PLAST_IS["off"], fm, s_, pz_2c, pz_map, model, str(out)) for s_ in seeds]
            run_and_budget(_safe_2c_is, jobs)
            save_now()
        for an in arms:
            for mode in ("coached", "random_coached", "none"):
                if not a.smoke and used_h >= BUDGET_H:
                    break
                jobs = [(an, PLAST_IS[an], mode, s_, pz_2c, pz_map, model, str(out)) for s_ in seeds]
                run_and_budget(_safe_2c_is, jobs)
                save_now()

    summary = save_now()
    print(json.dumps({"gpu_h": summary["gpu_h"], "quads": summary["quads"], "verdict": summary["verdict"]}, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
