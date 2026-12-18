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
import tier2b_is_v2 as TIS  # noqa: E402

from biocompute.culture.plasticity import STDP, Chain, Heterosynaptic, InhibitoryScaling  # noqa: E402
from biocompute.device import SimulatedBiocomputer  # noqa: E402
from biocompute.runguard import Guard, job_key  # noqa: E402

BUDGET_H = 4.2
ARM_NAME = T1.ARM_NAME
ARM_PARAMS = dict(T1.ARM_PARAMS)
SEEDS = (0, 1)
ARMS_FIX = ("m03_is5", "m05_is5")
PLAST_FIX = {
    "off": {"rule": "off"},
    "m03_is5": {"rule": "pair", "stdp_scale": 0.03, "multiplicative": True, "het_beta": 1e-3,
                "inh_scaling_eta": 5e-6, "inh_tau_ms": 20000.0, "w_max_inh": 30.0, "min_scale": 1.0, "max_scale": 2.5},
    "m05_is5": {"rule": "pair", "stdp_scale": 0.05, "multiplicative": True, "het_beta": 1e-3,
                "inh_scaling_eta": 5e-6, "inh_tau_ms": 20000.0, "w_max_inh": 30.0, "min_scale": 1.0, "max_scale": 2.5},
}
PROTO_2C_FIX = dict(
    warm_s=30.0, cal_n=20, cal_isi_ms=2000.0, block_trials=30, eval_last=15, probe_reps=3, probe_isi_ms=200.0,
    fb_s=1.8, recover_s=16.0, fb_reps=8, fb_isi_ms=200.0, wash_s=30.0, ret_n=20, ret_isi_ms=2000.0,
    pulse_gap_ms=10.0, charge_pc=400.0, chunk_ms=1000.0,
)
SMOKE_2C_FIX = dict(
    warm_s=1.0, cal_n=4, cal_isi_ms=600.0, block_trials=6, eval_last=4, probe_reps=2, probe_isi_ms=200.0,
    fb_s=0.6, recover_s=1.0, fb_reps=2, fb_isi_ms=200.0, wash_s=2.0, ret_n=4, ret_isi_ms=600.0,
    pulse_gap_ms=10.0, charge_pc=400.0, chunk_ms=500.0,
)
RULE = dict(
    model="m1_r155 (exact Stage 1.9 winner, zero retuning) across seeds 0 and 1 (8 organoids, 8/8 quads)",
    fixes="1) eliminate -8.6% baseline I->E amputation (w_max_inh=30.0 > max(w0)=20.0) and quiet-neuron FLOOR_HZ=0.10 "
          "disinhibition via unfloored true resting targets + per-synapse relative InhibitoryScaling bounds "
          "(min_scale=1.0, max_scale=2.5, eta=5e-6, tau=20 s); "
          "2) test gentler stdp_scale=0.03 (m03_is5) alongside 0.05 (m05_is5); "
          "3) match post-coaching trial recovery to ib_tau_s_ms=16 s (recover_s=16.0 s, block_trials=30, fb_reps=8)",
    gates="stab_ok: 0 runaways, 100% sep_ok & keep_ok, score_plast ok=True on pooled & seed=1 (rate<=1.5x), ee_gt10 in "
          "[0.05, 0.35], ie_ratio in [1.00, 1.50], ie_p99<=2.55; "
          "cl_ok: 0 runaways, none drift small (|none ret_score_shift|<=1.5 & med|ret_score|<=2.0), coached online>=0.58 "
          "& retention>=0.58 beating frozen, random, and none on BOTH online and 30 s frozen retention (p<0.05), AND both "
          "Block 1 and Block 2 (reversal) accuracy > 0.50 online and on retention",
    cap_h=BUDGET_H,
)


def make_fix_rules(cfg: dict, culture, targets):
    if cfg["rule"] == "off":
        return None
    base = dict(D.BASE[cfg["rule"]])
    k = cfg["stdp_scale"] * (culture.cfg.w_ee_ns / culture.cfg.w_max if cfg["rule"] == "reversed" else 1.0)
    base["a_plus"], base["a_minus"] = base["a_plus"] * k, base["a_minus"] * k
    rules = [STDP(**base, multiplicative=cfg["multiplicative"], istdp_eta=0.0, w_max_inh=cfg["w_max_inh"])]
    if cfg.get("het_beta"):
        rules.append(Heterosynaptic(beta=cfg["het_beta"]))
    if cfg.get("inh_scaling_eta"):
        rules.append(InhibitoryScaling(eta=cfg["inh_scaling_eta"], tau_rate_ms=cfg["inh_tau_ms"], every_ms=200.0,
                                       w_max_inh=cfg["w_max_inh"], min_scale=cfg["min_scale"], max_scale=cfg["max_scale"]))
    for r in rules:
        if hasattr(r, "set_targets"):
            r.set_targets(culture, targets)
    return Chain(*rules)


def map_stem_raw(seed: int, pz: dict, model: dict) -> str:
    return job_key(f"isf_map_{ARM_NAME}_s{seed}", {"params": ARM_PARAMS, "seed": seed, "proto": pz, "model": model,
                                                   "raw_targets": True})


def stem_stab(arm_name: str, cfg: dict, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"isf_stab_{arm_name}_s{seed}", {"params": ARM_PARAMS, "arm": arm_name, "plast": cfg, "seed": seed,
                                                    "proto": pz, "model": model})


def stem_2c(arm_name: str, cfg: dict, mode: str, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"isf_2c_{arm_name}_{mode}_s{seed}", {"params": ARM_PARAMS, "arm": arm_name, "plast": cfg,
                                                         "mode": mode, "seed": seed, "proto": pz, "model": model})


def eval_map_raw(job: tuple) -> dict:
    seed, pz, model, out = job
    st = map_stem_raw(seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    raw_p = path.with_suffix(".rest_raw.npy")
    if path.exists() and raw_p.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"isfm:{ARM_NAME}:s{seed}", Path(out) / "heartbeat")
    ccfg, mcfg = S19.configs_of(ARM_PARAMS, wells=4, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg)
    for _ in range(max(1, int(round(pz["warm_s"] * 1000.0 / pz["chunk_ms"])))):
        dev.step(pz["chunk_ms"])
    _, cr, counts, _ = S1.step_collect(dev, pz["rest_s"], pz["chunk_ms"], g, st, "rest")
    targets_raw = (counts.float() / pz["rest_s"]).clamp_min(0.0).cpu().numpy()
    rest_hz = [float(np.bincount(cr[(cr >= 8 * w) & (cr < 8 * w + 8)] - 8 * w, minlength=8).mean() / pz["rest_s"])
               for w in range(4)]
    map_ev = [([e], pz["charge_pc"]) for _ in range(pz["map_stims"]) for e in range(8)]
    tm, cm, stm, em, _, _, _ = S1.deliver_v2(dev, map_ev, 2.0, pz["map_isi_ms"], pz["pulse_gap_ms"], pz["map_isi_ms"],
                                             g, st, "map")
    quads = []
    for w in range(4):
        chans = list(range(8 * w, 8 * w + 8))
        G, SE = D.map_gains(tm, cm, stm, em, chans)
        quads.append(D.choose_quad(G, SE))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(raw_p, targets_raw)
    res = {"kind": "map", "name": ARM_NAME, "stem": st, "seed": seed, "rest_hz_per_organoid": rest_hz, "quads": quads,
           "wall_s": round(time.time() - t0, 1)}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(path)
    g.beat(1, 1, force=True, wall_s=res["wall_s"])
    on_gpu = dev.culture.device.type == "cuda"
    del dev
    if on_gpu:
        torch.cuda.empty_cache()
    return res


def _safe_map_raw(job):
    try:
        return eval_map_raw(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def load_map_raw(out: Path, seed: int, pz_map: dict, model: dict) -> tuple[dict, torch.Tensor]:
    st = map_stem_raw(seed, pz_map, model)
    p = out / "jobs" / f"{st}.json"
    return json.loads(p.read_text()), torch.as_tensor(np.load(p.with_suffix(".rest_raw.npy")), dtype=torch.float32)


def eval_stab_fix(job: tuple) -> dict:
    arm_name, cfg, seed, pz, pz_map, model, out = job
    st = stem_stab(arm_name, cfg, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = load_map_raw(Path(out), seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"isfs:{arm_name}:s{seed}", Path(out) / "heartbeat")
    dev, wpack = T2.build_dev(seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    c.plasticity = make_fix_rules(cfg, c, targets.to(c.device))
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


def _safe_stab_fix(job):
    try:
        return eval_stab_fix(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def eval_2c_fix(job: tuple) -> dict:
    arm_name, cfg, mode, seed, pz, pz_map, model, out = job
    st = stem_2c(arm_name, cfg, mode, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = load_map_raw(Path(out), seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"isf2c:{arm_name}:{mode}:s{seed}", Path(out) / "heartbeat")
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
    is_frozen = mode == "frozen_coached"
    c.plasticity = None if is_frozen else make_fix_rules(cfg, c, targets.to(c.device))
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
                        chs.extend([8 * w + q["enc"][k_a], 8 * w + q["dec"][k_a]])
                        tts.extend([0.0, 10.0])
                        amps.extend([amp, amp])
                    T2.deliver_pulses(dev, chs, tts, amps)
                    dev.step(pz["fb_isi_ms"])
                if rem_ms > 0:
                    dev.step(rem_ms)
            trial_fb.append(fb_given)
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
        k_eval = min(pz["eval_last"], len(tc_arr))
        blocks_out.append({
            "block": bi, "target": target,
            "acc_all": [round(float((tc_arr[:, w] == target).mean()), 4) if len(tc_arr) else 0.5 for w in range(4)],
            "acc_late": [round(float((tc_arr[-k_eval:, w] == target).mean()), 4) if k_eval else 0.5 for w in range(4)],
            "score_late": [round(float(ts_arr[-k_eval:, w].mean()), 4) if k_eval else 0.0 for w in range(4)],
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


def _safe_2c_fix(job):
    try:
        return eval_2c_fix(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def score_stab_fix(rows_by_arm: dict, seeds: tuple[int, ...]) -> dict:
    off_rows = [rows_by_arm["off"].get(s_) for s_ in seeds]
    if any(r is None for r in off_rows):
        return {"tested": False}
    off_pool = S19.pool_plast_rows(off_rows)
    out = {"off_eligible": S1.score_plast(off_pool, off_pool)["eligible"],
           "off_by_seed": {str(s_): S1.score_plast(rows_by_arm["off"][s_], rows_by_arm["off"][s_])["eligible"]
                           for s_ in seeds}}
    for an in ARMS_FIX:
        arows = [rows_by_arm[an].get(s_) for s_ in seeds]
        if any(r is None for r in arows):
            out[an] = {"tested": False, "pass": False}
            continue
        pooled = S19.summarize_plast_pooled(off_rows, arows)
        by_s = {f"seed{s_}": S19.summarize_plast_seed(rows_by_arm["off"][s_], rows_by_arm[an][s_]) for s_ in seeds}
        w = pooled["weights"]
        s1_ok = by_s["seed1"]["ok"] if "seed1" in by_s else pooled["ok"]
        all_sep = all(x["sep_ok"] for x in pooled["wells"])
        all_keep = all(x["keep_ok"] for x in pooled["wells"])
        ok = bool(pooled["ok"] and s1_ok and all_sep and all_keep and not any(r.get("runaway") for r in arows)
                  and 0.05 <= w["ee_gt10"] <= 0.35 and 1.0 <= w["ie_ratio"] <= 1.50 and w["ie_p99_max"] <= 2.55)
        out[an] = {"tested": True, "pass": ok, "all_sep": all_sep, "all_keep": all_keep, "pooled": pooled, **by_s}
    return out


def score_2c_fix(rows_by_arm: dict, seeds: tuple[int, ...]) -> dict:
    def extract(an: str, mode: str):
        rs = rows_by_arm.get(an, {})
        on_v, ret_v, b0_v, b1_v, rb0_v, rb1_v, sc_v, rsc_v, abs_r = [], [], [], [], [], [], [], [], []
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
                rb0_v.append(r0)
                rb1_v.append(r1)
                on_v.append(0.5 * (b0 + b1))
                ret_v.append(0.5 * (r0 + r1))
                sc_v.append(blks[0]["score_late"][w] - blks[1]["score_late"][w])
                rsc_v.append(blks[0]["ret_score"][w] - blks[1]["ret_score"][w])
                abs_r.extend([abs(blks[0]["ret_score"][w]), abs(blks[1]["ret_score"][w])])
        return (np.asarray(on_v, float), np.asarray(ret_v, float), np.asarray(b0_v, float), np.asarray(b1_v, float),
                np.asarray(rb0_v, float), np.asarray(rb1_v, float), np.asarray(sc_v, float), np.asarray(rsc_v, float),
                float(np.median(abs_r)), float(max(abs_r)), runaways)

    ex_f = extract("off", "frozen_coached")
    out = {"frozen": None if ex_f is None else {
        "online": round(float(ex_f[0].mean()), 4), "retention": round(float(ex_f[1].mean()), 4),
        "b0": round(float(ex_f[2].mean()), 4), "b1": round(float(ex_f[3].mean()), 4),
        "ret_b0": round(float(ex_f[4].mean()), 4), "ret_b1": round(float(ex_f[5].mean()), 4),
        "score_shift": round(float(ex_f[6].mean()), 4), "ret_score_shift": round(float(ex_f[7].mean()), 4),
        "runaways": ex_f[10],
    }}
    for an in ARMS_FIX:
        ex_a, ex_r, ex_n = extract(an, "coached"), extract(an, "random_coached"), extract(an, "none")
        if ex_a is None or ex_r is None or ex_n is None or ex_f is None:
            out[an] = {"tested": False, "pass": False}
            continue
        on_a, ret_a, b0_a, b1_a, rb0_a, rb1_a, sc_a, rsc_a, _, _, run_a = ex_a
        on_r, ret_r, rsc_r = ex_r[0], ex_r[1], ex_r[7]
        on_n, ret_n, rsc_n, abs_n, max_abs_n = ex_n[0], ex_n[1], ex_n[7], ex_n[8], ex_n[9]
        on_f, ret_f, rsc_f = ex_f[0], ex_f[1], ex_f[7]
        d_f, p_f = T2.paired_ttest_gt0(on_a - on_f)
        d_r, p_r = T2.paired_ttest_gt0(on_a - on_r)
        d_n, p_n = T2.paired_ttest_gt0(on_a - on_n)
        dr_f, pr_f = T2.paired_ttest_gt0(ret_a - ret_f)
        dr_r, pr_r = T2.paired_ttest_gt0(ret_a - ret_r)
        dr_n, pr_n = T2.paired_ttest_gt0(ret_a - ret_n)
        dsc_f, psc_f = T2.paired_ttest_gt0(rsc_a - rsc_f)
        dsc_r, psc_r = T2.paired_ttest_gt0(rsc_a - rsc_r)
        dsc_n, psc_n = T2.paired_ttest_gt0(rsc_a - rsc_n)
        none_calm = bool(abs(float(rsc_n.mean())) <= 1.5 and abs_n <= 2.0)
        on_ok = bool(float(on_a.mean()) >= 0.58 and float(b0_a.mean()) > 0.50 and float(b1_a.mean()) > 0.50
                     and d_f > 0 and p_f < 0.05 and d_r > 0 and p_r < 0.05 and d_n > 0 and p_n < 0.05)
        ret_ok = bool(float(ret_a.mean()) >= 0.58 and float(rb0_a.mean()) > 0.50 and float(rb1_a.mean()) > 0.50
                      and dr_f > 0 and pr_f < 0.05 and dr_r > 0 and pr_r < 0.05 and dr_n > 0 and pr_n < 0.05)
        ws = [rows_by_arm[an][("coached", s_)]["weights"] for s_ in seeds]
        out[an] = {
            "tested": True, "pass": bool(run_a == 0 and none_calm and on_ok and ret_ok), "runaways": run_a,
            "none_calm": none_calm, "online_ok": on_ok, "retention_ok": ret_ok,
            "online": round(float(on_a.mean()), 4), "b0_online": round(float(b0_a.mean()), 4),
            "b1_online": round(float(b1_a.mean()), 4), "retention": round(float(ret_a.mean()), 4),
            "ret_b0": round(float(rb0_a.mean()), 4), "ret_b1": round(float(rb1_a.mean()), 4),
            "score_shift": round(float(sc_a.mean()), 4), "ret_score_shift": round(float(rsc_a.mean()), 4),
            "random_online": round(float(on_r.mean()), 4), "random_retention": round(float(ret_r.mean()), 4),
            "none_online": round(float(on_n.mean()), 4), "none_retention": round(float(ret_n.mean()), 4),
            "none_ret_score_shift": round(float(rsc_n.mean()), 4), "none_med_abs_ret_score": round(abs_n, 4),
            "none_max_abs_ret_score": round(max_abs_n, 4),
            "vs_frozen": [d_f, p_f, int((on_a > on_f).sum())], "vs_random": [d_r, p_r, int((on_a > on_r).sum())],
            "vs_none": [d_n, p_n, int((on_a > on_n).sum())],
            "ret_vs_frozen": [dr_f, pr_f], "ret_vs_random": [dr_r, pr_r], "ret_vs_none": [dr_n, pr_n],
            "rsc_vs_frozen": [dsc_f, psc_f, int((rsc_a > rsc_f).sum())],
            "rsc_vs_random": [dsc_r, psc_r, int((rsc_a > rsc_r).sum())],
            "rsc_vs_none": [dsc_n, psc_n, int((rsc_a > rsc_n).sum())],
            "weights": {"ee_gt10": round(float(np.mean([w["ee_gt10"] for w in ws])), 4),
                        "ie_ratio": round(float(np.mean([w["ie_ratio"] for w in ws])), 4),
                        "ie_p99": round(float(max(w["ie_p99"] for w in ws)), 2)},
            "per_org_online": [round(float(x), 4) for x in on_a],
            "per_org_ret": [round(float(x), 4) for x in ret_a],
            "per_org_rsc": [round(float(x), 4) for x in rsc_a],
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/tier2c_fix_v2")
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
    pz_stab = dict(TIS.SMOKE_STAB) if a.smoke else dict(TIS.PROTO_STAB)
    pz_2c = dict(SMOKE_2C_FIX) if a.smoke else dict(PROTO_2C_FIX)
    seeds = (0,) if a.smoke else SEEDS
    arms = (ARMS_FIX[0],) if a.smoke else ARMS_FIX
    used_h = 0.0

    def run_and_budget(fn, jobs):
        nonlocal used_h
        if a.score_only or not jobs:
            return []
        res = S1.run_pool(fn, jobs, a.workers)
        used_h = S1.add_budget(out, res)
        return res

    if not a.score_only:
        run_and_budget(_safe_map_raw, [(s_, pz_map, model, str(out)) for s_ in seeds])
    maps = {s_: T2.load_json(out, map_stem_raw(s_, pz_map, model)) for s_ in seeds}

    stab_rows = {an: {} for an in ("off",) + ARMS_FIX}
    rows_2c = {an: {} for an in ("off",) + ARMS_FIX}

    def collect_all():
        for an in ("off",) + ARMS_FIX:
            cfg = PLAST_FIX[an]
            for s_ in seeds:
                stab_rows[an][s_] = T2.load_json(out, stem_stab(an, cfg, s_, pz_stab, model))
            modes = ("frozen_coached",) if an == "off" else ("coached", "random_coached", "none")
            for mode in modes:
                for s_ in seeds:
                    rows_2c[an][(mode, s_)] = T2.load_json(out, stem_2c(an, cfg, mode, s_, pz_2c, model))

    def save_now():
        collect_all()
        s_st = score_stab_fix(stab_rows, seeds)
        s_2c = score_2c_fix(rows_2c, seeds)
        all_rows = [r for r in maps.values() if r] + [
            r for grp in (stab_rows, rows_2c) for d in grp.values() for r in d.values() if r]
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        verdict = {
            "stab_pass": [an for an in ARMS_FIX if (s_st.get(an) or {}).get("pass")],
            "cl_pass": [an for an in ARMS_FIX if (s_2c.get(an) or {}).get("pass")],
            "pass": any((s_st.get(an) or {}).get("pass") and (s_2c.get(an) or {}).get("pass") for an in ARMS_FIX),
        }
        summary = {
            "rule": RULE, "arm": ARM_NAME, "seeds": list(seeds), "arms": list(arms),
            "plast": {k: PLAST_FIX[k] for k in ("off",) + arms},
            "proto": {"map": pz_map, "stab": pz_stab, "2c": pz_2c},
            "gpu_h": gpu_h, "used_h": uh,
            "quads": {str(s_): sum(q is not None for q in (maps[s_] or {}).get("quads", [])) for s_ in seeds},
            "stability_10m": s_st, "test_2c_coached": s_2c, "verdict": verdict,
        }
        (out / "tier2c_fix.json").write_text(json.dumps(summary, indent=1))
        return summary

    if not a.score_only:
        for an in ("off",) + arms:
            if not a.smoke and used_h >= BUDGET_H:
                break
            jobs = [(an, PLAST_FIX[an], s_, pz_stab, pz_map, model, str(out)) for s_ in seeds]
            run_and_budget(_safe_stab_fix, jobs)
            save_now()
        if a.smoke or used_h < BUDGET_H:
            run_and_budget(_safe_2c_fix, [("off", PLAST_FIX["off"], "frozen_coached", s_, pz_2c, pz_map, model, str(out))
                                          for s_ in seeds])
            save_now()
        for an in arms:
            for mode in ("coached", "random_coached", "none"):
                if not a.smoke and used_h >= BUDGET_H:
                    break
                jobs = [(an, PLAST_FIX[an], mode, s_, pz_2c, pz_map, model, str(out)) for s_ in seeds]
                run_and_budget(_safe_2c_fix, jobs)
                save_now()

    summary = save_now()
    print(json.dumps({"gpu_h": summary["gpu_h"], "quads": summary["quads"], "verdict": summary["verdict"]}, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
