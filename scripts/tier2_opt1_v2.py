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
import stage2b_polish_v2 as S2B  # noqa: E402
import tier1_v2 as T1  # noqa: E402
import tier2_v2 as T2  # noqa: E402

from biocompute.culture.plasticity import STDP, Chain, Heterosynaptic, InhibitoryScaling  # noqa: E402
from biocompute.runguard import Guard, job_key  # noqa: E402

BUDGET_H = 4.6
ARM_NAME = "b2_a6_mid"
ARM_PARAMS = dict(S2B.B2_BASE)
SEEDS = (0, 1)
PLAST_OPT1 = {
    "off": {"rule": "off"},
    "rev_mir_is3": {
        "rule": "custom", "a_plus": 0.012, "a_minus": 0.010, "tau_plus_ms": 20.0, "tau_minus_ms": 20.0,
        "reversed": True, "stdp_scale": 0.05, "multiplicative": False, "het_beta": 1e-3,
        "inh_scaling_eta": 3e-7, "inh_tau_ms": 20000.0, "w_max_inh": 30.0, "min_scale": 0.88, "max_scale": 2.5,
    },
    "pair_ltd_is3": {
        "rule": "custom", "a_plus": 0.010, "a_minus": 0.017, "tau_plus_ms": 20.0, "tau_minus_ms": 20.0,
        "reversed": False, "stdp_scale": 0.06, "multiplicative": True, "het_beta": 2e-3,
        "inh_scaling_eta": 3e-7, "inh_tau_ms": 20000.0, "w_max_inh": 30.0, "min_scale": 0.88, "max_scale": 2.5,
    },
}
PROTO_MAP = dict(T2.PROTO_MAP)
SMOKE_MAP = dict(T2.SMOKE_MAP)
PROTO_2A = dict(T2.PROTO_2A)
SMOKE_2A = dict(T2.SMOKE_2A)
PROTO_2B = dict(T2.PROTO_2B)
SMOKE_2B = dict(T2.SMOKE_2B)
PROTO_2C_OPT1 = dict(
    warm_s=60.0, cal_n=30, cal_isi_ms=2000.0, block_trials=30, eval_last=15, probe_reps=1, probe_isi_ms=200.0,
    fb_s=7.7, recover_s=16.0, fb_reps=15, fb_isi_ms=500.0, wash_s=60.0, ret_n=20, ret_isi_ms=2000.0,
    pulse_gap_ms=10.0, charge_pc=400.0, chunk_ms=1000.0, coach_wrong=True,
)
SMOKE_2C_OPT1 = dict(
    warm_s=1.0, cal_n=4, cal_isi_ms=600.0, block_trials=6, eval_last=4, probe_reps=1, probe_isi_ms=200.0,
    fb_s=1.2, recover_s=1.0, fb_reps=2, fb_isi_ms=500.0, wash_s=2.0, ret_n=4, ret_isi_ms=600.0,
    pulse_gap_ms=10.0, charge_pc=400.0, chunk_ms=500.0, coach_wrong=True,
)
RULE = dict(
    model="b2_a6_mid (frozen Stage 2C hold-out PASS winner, zero retuning) across seeds 0 and 1 (8 organoids)",
    arms="Arm A rev_mir_is3: integral-balanced reversed STDP (a_plus=0.012, a_minus=0.010, tau=20/20 ms, reversed=True, "
         "multiplicative=False, stdp_scale=0.05, het_beta=1e-3, InhibitoryScaling eta=3e-7, min_scale=0.88, max_scale=2.5, "
         "w_max_inh=30.0) on full 2A + 2B + 2C (fixing unbalanced D.BASE['reversed'] tau_minus=80 ms burst runaway on w3); "
         "Arm B pair_ltd_is3: LTD-biased Hebbian pair STDP (a_plus=0.010, a_minus=0.017, tau=20/20 ms, reversed=False, "
         "multiplicative=True, stdp_scale=0.06, het_beta=2e-3, InhibitoryScaling eta=3e-7, min_scale=0.88) on 2B head-to-head",
    fixes_2c="1) single-doublet dual_probe_trial (probe_reps=1 vs 3) to cut unsolicited probe plasticity; "
             "2) 2 Hz coaching (fb_reps=15, fb_isi_ms=500 ms, fb_s=7.7 s) avoiding 5 Hz STP/GABA-B collapse; "
             "3) settled calibration (warm_s=60 s, cal_n=30) + 60 s washout (e^{-60/16}=2.3% IB-sAHP) curing frozen_coached fatigue; "
             "4) rev_mir_is3 coaches by +10 ms causal suppression on the WRONG wire (1-target), matched identically in frozen_coached",
    gates="2A ssa_pass: SI_online>0.05 & >off (p<0.05) AND persistent SI_post>0.05 & >off (p<0.05, >=6/8 positive), 0 runaways; "
          "2B pair_pass: timing diff Delta_sel(ltp)-Delta_sel(ltd)>0.05 (p<0.05, >=6/8 same sign) AND >=1 timing beats both off "
          "& unpaired (p<0.05), 0 runaways; "
          "2C cl_pass: 0 runaways, none calm (0.40<=none_ret<=0.60 & |none_rsc_shift|<=3.0), coached online>=0.58 & retention>=0.58 "
          "beating frozen, random, and none on BOTH online and 60 s frozen retention (p<0.05), AND both Block 1 and Block 2 "
          "(reversal) accuracy > 0.50 online and on retention",
    cap_h=BUDGET_H,
)


def make_opt1_rules(cfg: dict, culture, targets):
    if cfg["rule"] == "off":
        return None
    sc = float(cfg["stdp_scale"])
    rules = [STDP(
        a_plus=float(cfg["a_plus"]) * sc, a_minus=float(cfg["a_minus"]) * sc,
        tau_plus_ms=float(cfg["tau_plus_ms"]), tau_minus_ms=float(cfg["tau_minus_ms"]),
        reversed=bool(cfg["reversed"]), multiplicative=bool(cfg["multiplicative"]),
        istdp_eta=0.0, w_max_inh=float(cfg["w_max_inh"]),
    )]
    if cfg.get("het_beta"):
        rules.append(Heterosynaptic(beta=float(cfg["het_beta"])))
    if cfg.get("inh_scaling_eta"):
        rules.append(InhibitoryScaling(
            eta=float(cfg["inh_scaling_eta"]), tau_rate_ms=float(cfg["inh_tau_ms"]), every_ms=200.0,
            w_max_inh=float(cfg["w_max_inh"]), min_scale=float(cfg["min_scale"]), max_scale=float(cfg["max_scale"]),
        ))
    for r in rules:
        if hasattr(r, "set_targets"):
            r.set_targets(culture, targets)
    return Chain(*rules)


def pair_spec_opt1(cfg: dict, cond: str, enc_ch: int, dec_ch: int, amp: float,
                   unpaired_ms: float) -> tuple[list[int], list[float], list[float]]:
    if cond == "unpaired":
        return [enc_ch, dec_ch], [0.0, unpaired_ms], [amp, amp]
    rev = bool(cfg.get("reversed"))
    dec_first = (cond == "ltp_pair") if rev else (cond == "ltd_pair")
    if dec_first:
        return [dec_ch, enc_ch], [0.0, 10.0], [amp, amp]
    return [enc_ch, dec_ch], [0.0, 10.0], [amp, amp]


def stem_2a(p_name: str, p_cfg: dict, std_k: int, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"opt1_2a_{p_name}_std{std_k}_s{seed}",
                   {"params": ARM_PARAMS, "plast_name": p_name, "plast": p_cfg, "std_k": std_k,
                    "seed": seed, "proto": pz, "model": model})


def stem_2b(p_name: str, p_cfg: dict, cond: str, target_k: int, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"opt1_2b_{p_name}_{cond}_t{target_k}_s{seed}",
                   {"params": ARM_PARAMS, "plast_name": p_name, "plast": p_cfg, "cond": cond,
                    "target": target_k, "seed": seed, "proto": pz, "model": model})


def stem_2c(p_name: str, p_cfg: dict, mode: str, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"opt1_2c_{p_name}_{mode}_s{seed}",
                   {"params": ARM_PARAMS, "plast_name": p_name, "plast": p_cfg, "mode": mode,
                    "seed": seed, "proto": pz, "model": model})


def eval_2a(job: tuple) -> dict:
    p_name, p_cfg, std_k, seed, pz, pz_map, model, out = job
    st = stem_2a(p_name, p_cfg, std_k, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = S2B.load_map_p(Path(out), ARM_NAME, ARM_PARAMS, seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"o1_2a:{p_name}:std{std_k}:s{seed}", Path(out) / "heartbeat")
    dev, wpack = S2B.build_dev_params(ARM_PARAMS, seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    c.plasticity = make_opt1_rules(p_cfg, c, targets.to(c.device))
    seq = T2.oddball_seq(pz["n_oddball"], pz["ratio"], std_k, seed)
    amp = pz["charge_pc"] / S1.F.MAX_PC
    et, ec, st_t, st_k = [], [], [], []
    runaway = False
    for i, k in enumerate(seq):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} at oddball {i}/{len(seq)}")
        chans = [8 * w + q["enc"][int(k)] for w, q in enumerate(quads) if q is not None]
        if chans:
            st_t.append(float(c.t_ms))
            st_k.append(int(k))
            n = len(chans)
            T2.deliver_pulses(dev, chans * 2, [0.0] * n + [pz["pulse_gap_ms"]] * n, [amp] * (2 * n))
        at = float(c.t_ms)
        b = dev.step(pz["isi_ms"])
        et.append(at + b.times_ms)
        ec.append(b.channels.astype(np.int16))
        if (i + 1) % 30 == 0:
            last_ch = np.concatenate(ec[-30:])
            hz = len(last_ch) / (dev.n_channels * 30.0 * pz["isi_ms"] / 1000.0)
            if hz > D.RUNAWAY * max(float(np.mean(rest_hz)), 0.1):
                runaway = True
                break
        if g.due():
            g.check(bool(torch.isfinite(c.v).all() and torch.isfinite(c.w).all()), "culture state has NaN/Inf")
            g.check(bool((c.w >= 0).all()), "negative weights")
            g.beat(i, len(seq), phase="oddball")
    weights = T1.weight_snapshot(c, *wpack)
    T = np.concatenate(et) if et else np.zeros(0, float)
    CH = np.concatenate(ec).astype(int) if ec else np.zeros(0, int)
    o = np.argsort(T, kind="stable")
    T, CH = T[o], CH[o]
    st_t_a, st_k_a = np.asarray(st_t, float), np.asarray(st_k, int)
    half = len(st_t_a) // 2
    t_late, k_late = st_t_a[half:], st_k_a[half:]
    on_dec, on_all7 = [], []
    for w, q in enumerate(quads):
        if q is None or not len(t_late):
            on_dec.append([0.0, 0.0])
            on_all7.append([0.0, 0.0])
            continue
        dg, ag = [], []
        for k in (0, 1):
            ts = t_late[k_late == k]
            dg.append(round(float(D.evoked(T, CH, ts, 8 * w + q["dec"][k]).mean()), 4) if len(ts) else 0.0)
            others = [8 * w + ch for ch in range(8) if ch != q["enc"][k]]
            ag.append(round(float(sum(D.evoked(T, CH, ts, ch).mean() for ch in others)), 4) if len(ts) else 0.0)
        on_dec.append(dg)
        on_all7.append(ag)
    if not runaway:
        T2.step_quiet(dev, pz["wash_s"], pz["chunk_ms"], g, st, "wash")
        post_dec, post_all7 = T2.balanced_probe(dev, quads, pz["post_n"], pz["post_isi_ms"], pz["pulse_gap_ms"], amp, g, st, "post")
    else:
        post_dec, post_all7 = [[0.0, 0.0]] * 4, [[0.0, 0.0]] * 4
    res = {"kind": "2a", "plast": p_name, "std_k": std_k, "seed": seed, "stem": st, "runaway": runaway,
           "weights": weights, "online_dec": on_dec, "online_all7": on_all7, "post_dec": post_dec,
           "post_all7": post_all7, "wall_s": round(time.time() - t0, 1)}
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


def _safe_2a(job):
    try:
        return eval_2a(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def eval_2b(job: tuple) -> dict:
    p_name, p_cfg, cond, target_k, seed, pz, pz_map, model, out = job
    st = stem_2b(p_name, p_cfg, cond, target_k, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = S2B.load_map_p(Path(out), ARM_NAME, ARM_PARAMS, seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"o1_2b:{p_name}:{cond}:t{target_k}:s{seed}", Path(out) / "heartbeat")
    dev, wpack = S2B.build_dev_params(ARM_PARAMS, seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    amp = pz["charge_pc"] / S1.F.MAX_PC
    pre_dec, pre_all7 = T2.balanced_probe(dev, quads, pz["probe_n"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp, g, st, "pre")
    c.plasticity = make_opt1_rules(p_cfg, c, targets.to(c.device))
    runaway = False
    recent = []
    for i in range(pz["n_pair"]):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} at pair {i}/{pz['n_pair']}")
        chs, tts, amps = [], [], []
        for w, q in enumerate(quads):
            if q is None:
                continue
            ch_, tt_, am_ = pair_spec_opt1(p_cfg, cond, 8 * w + q["enc"][target_k], 8 * w + q["dec"][target_k],
                                           amp, pz["unpaired_ms"])
            chs.extend(ch_)
            tts.extend(tt_)
            amps.extend(am_)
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
    w_pair = T1.weight_snapshot(c, *wpack)
    if not runaway:
        T2.step_quiet(dev, pz["wash_s"], pz["chunk_ms"], g, st, "wash")
        post_dec, post_all7 = T2.balanced_probe(dev, quads, pz["probe_n"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp, g, st, "post")
    else:
        post_dec, post_all7 = [[0.0, 0.0]] * 4, [[0.0, 0.0]] * 4
    res = {"kind": "2b", "plast": p_name, "cond": cond, "target": target_k, "seed": seed, "stem": st,
           "runaway": runaway, "pre_dec": pre_dec, "post_dec": post_dec, "pre_all7": pre_all7, "post_all7": post_all7,
           "weights_after_pair": w_pair, "weights": T1.weight_snapshot(c, *wpack), "wall_s": round(time.time() - t0, 1)}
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


def _safe_2b(job):
    try:
        return eval_2b(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def eval_2c(job: tuple) -> dict:
    p_name, p_cfg, mode, seed, pz, pz_map, model, out = job
    st = stem_2c(p_name, p_cfg, mode, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = S2B.load_map_p(Path(out), ARM_NAME, ARM_PARAMS, seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"o1_2c:{p_name}:{mode}:s{seed}", Path(out) / "heartbeat")
    dev, wpack = S2B.build_dev_params(ARM_PARAMS, seed, pz["warm_s"], pz["chunk_ms"], model)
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
    c.plasticity = None if is_frozen else make_opt1_rules(p_cfg, c, targets.to(c.device))
    coach_wrong = bool(pz.get("coach_wrong", True))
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
                rem_ms = pz["fb_s"] * 1000.0
                n_fb = max(1, int(round(rem_ms / pz["chunk_ms"])))
                for _ in range(n_fb):
                    dev.step(rem_ms / n_fb)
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
                        act_k.append((1 - target) if coach_wrong else target)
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
            "fb_trials": [int(sum(row[w] for row in trial_fb)) for w in range(4)],
            "fb_pairings": [int(sum(row[w] for row in trial_fb) * pz["fb_reps"]) for w in range(4)],
            "weights": w_blk,
        })
    res = {"kind": "2c", "plast": p_name, "mode": mode, "seed": seed, "stem": st, "runaway": runaway,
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


def _safe_2c(job):
    try:
        return eval_2c(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def score_2a(rows: dict, rule_name: str, seeds: tuple[int, ...]) -> dict:
    def extract(pn: str, key: str):
        vals = []
        for s_ in seeds:
            r0, r1 = rows.get((pn, 0, s_)), rows.get((pn, 1, s_))
            if r0 is None or r1 is None:
                return None
            for w in range(4):
                vals.append(T2.ssa_index(r0[key][w], r1[key][w]))
        return np.asarray(vals, float)

    off_on, off_po = extract("off", "online_dec"), extract("off", "post_dec")
    off_on7, off_po7 = extract("off", "online_all7"), extract("off", "post_all7")
    on_d, po_d = extract(rule_name, "online_dec"), extract(rule_name, "post_dec")
    on_7, po_7 = extract(rule_name, "online_all7"), extract(rule_name, "post_all7")
    if any(x is None for x in (off_on, off_po, on_d, po_d)):
        return {"tested": False, "pass": False}
    act_rs = [rows[(rule_name, sk, s_)] for sk in (0, 1) for s_ in seeds]
    runaways = sum(int(bool(r.get("runaway"))) for r in act_rs)
    d_on, p_on = T2.paired_ttest_gt0(on_d - off_on)
    d_po, p_po = T2.paired_ttest_gt0(po_d - off_po)
    _, p_po_zero = T2.paired_ttest_gt0(po_d)
    d_on7, p_on7 = T2.paired_ttest_gt0(on_7 - off_on7)
    d_po7, p_po7 = T2.paired_ttest_gt0(po_7 - off_po7)
    pos_n = int((po_d > 0).sum())
    n_org = len(po_d)
    ok = bool(runaways == 0 and float(on_d.mean()) > 0.05 and d_on > 0.05 and p_on < 0.05
              and float(po_d.mean()) > 0.05 and d_po > 0.05 and p_po < 0.05 and pos_n >= math.ceil(0.75 * n_org))
    ws = [r["weights"] for r in act_rs]
    return {
        "tested": True, "pass": ok, "runaways": runaways,
        "off": {"online_dec": round(float(off_on.mean()), 4), "post_dec": round(float(off_po.mean()), 4),
                "online_all7": round(float(off_on7.mean()), 4), "post_all7": round(float(off_po7.mean()), 4)},
        "online_dec": {"mean": round(float(on_d.mean()), 4), "vs_off": d_on, "p_vs_off": p_on,
                       "per_org": [round(float(x), 4) for x in on_d]},
        "post_dec": {"mean": round(float(po_d.mean()), 4), "vs_off": d_po, "p_vs_off": p_po,
                     "p_gt0": p_po_zero, "pos_orgs": pos_n, "n_orgs": n_org,
                     "per_org": [round(float(x), 4) for x in po_d]},
        "online_all7": {"mean": round(float(on_7.mean()), 4), "vs_off": d_on7, "p_vs_off": p_on7},
        "post_all7": {"mean": round(float(po_7.mean()), 4), "vs_off": d_po7, "p_vs_off": p_po7},
        "weights": {"ee_gt10": round(float(np.mean([w["ee_gt10"] for w in ws])), 4),
                    "ee_ratio": round(float(np.mean([w["ee_ratio"] for w in ws])), 4),
                    "ie_ratio": round(float(np.mean([w["ie_ratio"] for w in ws])), 4),
                    "ie_p99": round(float(max(w["ie_p99"] for w in ws)), 2)},
    }


def score_2b(rows: dict, rule_name: str, seeds: tuple[int, ...]) -> dict:
    def extract(pn: str, cond: str, pre_k: str = "pre_dec", post_k: str = "post_dec"):
        xs = []
        for s_ in seeds:
            r0, r1 = rows.get((pn, cond, 0, s_)), rows.get((pn, cond, 1, s_))
            if r0 is None or r1 is None:
                return None
            xs.extend(T2.pair_selectivity(r0, r1, pre_k, post_k).tolist())
        return np.asarray(xs, float)

    off_d = extract("off", "ltp_pair")
    ltp = extract(rule_name, "ltp_pair")
    ltd = extract(rule_name, "ltd_pair")
    unp = extract(rule_name, "unpaired")
    ltp7 = extract(rule_name, "ltp_pair", "pre_all7", "post_all7")
    ltd7 = extract(rule_name, "ltd_pair", "pre_all7", "post_all7")
    if any(x is None for x in (off_d, ltp, ltd, unp)):
        return {"tested": False, "pass": False}
    act_rs = [rows[(rule_name, c_, tk, s_)] for c_ in ("ltp_pair", "ltd_pair", "unpaired") for tk in (0, 1) for s_ in seeds]
    runaways = sum(int(bool(r.get("runaway"))) for r in act_rs)
    tdiff, p_tdiff = T2.paired_ttest_gt0(ltp - ltd)
    tdiff7, p_tdiff7 = T2.paired_ttest_gt0(ltp7 - ltd7)
    ltp_vs_off, p_ltp_off = T2.paired_ttest_gt0(ltp - off_d)
    ltp_vs_unp, p_ltp_unp = T2.paired_ttest_gt0(ltp - unp)
    ltd_vs_off, p_ltd_off = T2.paired_ttest_gt0(off_d - ltd)
    ltd_vs_unp, p_ltd_unp = T2.paired_ttest_gt0(unp - ltd)
    same_n = int(((ltp - ltd) > 0).sum())
    n_org = len(ltp)
    ltp_sep = ltp_vs_off > 0 and p_ltp_off < 0.05 and ltp_vs_unp > 0 and p_ltp_unp < 0.05
    ltd_sep = ltd_vs_off > 0 and p_ltd_off < 0.05 and ltd_vs_unp > 0 and p_ltd_unp < 0.05
    ok = bool(runaways == 0 and tdiff > 0.05 and p_tdiff < 0.05 and same_n >= math.ceil(0.75 * n_org) and (ltp_sep or ltd_sep))
    w_by = {}
    for c_ in ("ltp_pair", "ltd_pair", "unpaired"):
        ws = [rows[(rule_name, c_, tk, s_)]["weights"] for tk in (0, 1) for s_ in seeds]
        w_by[c_] = {"ee_gt10": round(float(np.mean([w["ee_gt10"] for w in ws])), 4),
                    "ee_ratio": round(float(np.mean([w["ee_ratio"] for w in ws])), 4),
                    "ie_ratio": round(float(np.mean([w["ie_ratio"] for w in ws])), 4),
                    "ie_p99": round(float(max(w["ie_p99"] for w in ws)), 2)}
    return {
        "tested": True, "pass": ok, "runaways": runaways, "ltp_sep": ltp_sep, "ltd_sep": ltd_sep,
        "off_mean": round(float(off_d.mean()), 4), "ltp_mean": round(float(ltp.mean()), 4),
        "ltd_mean": round(float(ltd.mean()), 4), "unpaired_mean": round(float(unp.mean()), 4),
        "timing_diff": tdiff, "p_timing_diff": p_tdiff, "same_sign_orgs": same_n, "n_orgs": n_org,
        "timing_diff_all7": tdiff7, "p_timing_diff_all7": p_tdiff7,
        "ltp_vs_off": [ltp_vs_off, p_ltp_off], "ltp_vs_unpaired": [ltp_vs_unp, p_ltp_unp],
        "ltd_below_off": [ltd_vs_off, p_ltd_off], "ltd_below_unpaired": [ltd_vs_unp, p_ltd_unp],
        "per_org": {"off": [round(float(x), 4) for x in off_d], "ltp": [round(float(x), 4) for x in ltp],
                    "ltd": [round(float(x), 4) for x in ltd], "unpaired": [round(float(x), 4) for x in unp]},
        "weights": w_by,
    }


def score_2c(rows: dict, rule_name: str, seeds: tuple[int, ...]) -> dict:
    def extract(pn: str, mode: str):
        on_v, ret_v, b0_v, b1_v, rb0_v, rb1_v, sc_v, rsc_v, abs_r, f0_v, f1_v = [], [], [], [], [], [], [], [], [], [], []
        runaways = 0
        for s_ in seeds:
            r = rows.get((pn, mode, s_))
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
                f0_v.append(blks[0]["fb_pairings"][w])
                f1_v.append(blks[1]["fb_pairings"][w])
        return (np.asarray(on_v, float), np.asarray(ret_v, float), np.asarray(b0_v, float), np.asarray(b1_v, float),
                np.asarray(rb0_v, float), np.asarray(rb1_v, float), np.asarray(sc_v, float), np.asarray(rsc_v, float),
                float(np.median(abs_r)), float(max(abs_r)), float(np.mean(f0_v)), float(np.mean(f1_v)), runaways)

    ex_f = extract("off", "frozen_coached")
    ex_a = extract(rule_name, "coached")
    ex_r = extract(rule_name, "random_coached")
    ex_n = extract(rule_name, "none")
    if any(x is None for x in (ex_f, ex_a, ex_r, ex_n)):
        return {"tested": False, "pass": False}
    on_a, ret_a, b0_a, b1_a, rb0_a, rb1_a, sc_a, rsc_a, _, _, p0_a, p1_a, run_a = ex_a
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
    none_calm = bool(0.40 <= float(ret_n.mean()) <= 0.60 and abs(float(rsc_n.mean())) <= 3.0)
    on_ok = bool(float(on_a.mean()) >= 0.58 and float(b0_a.mean()) > 0.50 and float(b1_a.mean()) > 0.50
                 and d_f > 0 and p_f < 0.05 and d_r > 0 and p_r < 0.05 and d_n > 0 and p_n < 0.05)
    ret_ok = bool(float(ret_a.mean()) >= 0.58 and float(rb0_a.mean()) > 0.50 and float(rb1_a.mean()) > 0.50
                  and dr_f > 0 and pr_f < 0.05 and dr_r > 0 and pr_r < 0.05 and dr_n > 0 and pr_n < 0.05)
    ws = [rows[(rule_name, "coached", s_)]["weights"] for s_ in seeds]
    return {
        "tested": True, "pass": bool(run_a == 0 and none_calm and on_ok and ret_ok), "runaways": run_a,
        "none_calm": none_calm, "online_ok": on_ok, "retention_ok": ret_ok,
        "online": round(float(on_a.mean()), 4), "b0_online": round(float(b0_a.mean()), 4),
        "b1_online": round(float(b1_a.mean()), 4), "retention": round(float(ret_a.mean()), 4),
        "ret_b0": round(float(rb0_a.mean()), 4), "ret_b1": round(float(rb1_a.mean()), 4),
        "score_shift": round(float(sc_a.mean()), 4), "ret_score_shift": round(float(rsc_a.mean()), 4),
        "mean_pairings_b0": round(p0_a, 1), "mean_pairings_b1": round(p1_a, 1),
        "frozen": {"online": round(float(on_f.mean()), 4), "retention": round(float(ret_f.mean()), 4),
                   "b0": round(float(ex_f[2].mean()), 4), "b1": round(float(ex_f[3].mean()), 4),
                   "ret_b0": round(float(ex_f[4].mean()), 4), "ret_b1": round(float(ex_f[5].mean()), 4),
                   "score_shift": round(float(ex_f[6].mean()), 4), "ret_score_shift": round(float(rsc_f.mean()), 4)},
        "random": {"online": round(float(on_r.mean()), 4), "retention": round(float(ret_r.mean()), 4),
                   "ret_score_shift": round(float(rsc_r.mean()), 4)},
        "none": {"online": round(float(on_n.mean()), 4), "retention": round(float(ret_n.mean()), 4),
                 "ret_score_shift": round(float(rsc_n.mean()), 4), "med_abs_ret_score": round(abs_n, 4),
                 "max_abs_ret_score": round(max_abs_n, 4)},
        "vs_frozen": [d_f, p_f, int((on_a > on_f).sum())], "vs_random": [d_r, p_r, int((on_a > on_r).sum())],
        "vs_none": [d_n, p_n, int((on_a > on_n).sum())],
        "ret_vs_frozen": [dr_f, pr_f, int((ret_a > ret_f).sum())],
        "ret_vs_random": [dr_r, pr_r, int((ret_a > ret_r).sum())],
        "ret_vs_none": [dr_n, pr_n, int((ret_a > ret_n).sum())],
        "rsc_vs_frozen": [dsc_f, psc_f, int((rsc_a > rsc_f).sum())],
        "rsc_vs_random": [dsc_r, psc_r, int((rsc_a > rsc_r).sum())],
        "rsc_vs_none": [dsc_n, psc_n, int((rsc_a > rsc_n).sum())],
        "weights": {"ee_gt10": round(float(np.mean([w["ee_gt10"] for w in ws])), 4),
                    "ee_ratio": round(float(np.mean([w["ee_ratio"] for w in ws])), 4),
                    "ie_ratio": round(float(np.mean([w["ie_ratio"] for w in ws])), 4),
                    "ie_p99": round(float(max(w["ie_p99"] for w in ws)), 2)},
        "per_org_online": [round(float(x), 4) for x in on_a],
        "per_org_ret": [round(float(x), 4) for x in ret_a],
        "per_org_rsc": [round(float(x), 4) for x in rsc_a],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/tier2_opt1_v2")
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
    pz_2a = dict(SMOKE_2A) if a.smoke else dict(PROTO_2A)
    pz_2b = dict(SMOKE_2B) if a.smoke else dict(PROTO_2B)
    pz_2c = dict(SMOKE_2C_OPT1) if a.smoke else dict(PROTO_2C_OPT1)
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

    def save_now():
        all_rows = []
        quads_out = {}
        for sd in seeds:
            mr = load_json(S2B.map_stem_p(ARM_NAME, ARM_PARAMS, sd, pz_map, model))
            if mr:
                all_rows.append(mr)
                quads_out[str(sd)] = sum(q is not None for q in mr.get("quads", []))
        rows_2a = {}
        for pn in ("off", "rev_mir_is3"):
            for sk in (0, 1):
                for sd in seeds:
                    r = load_json(stem_2a(pn, PLAST_OPT1[pn], sk, sd, pz_2a, model))
                    rows_2a[(pn, sk, sd)] = r
                    if r:
                        all_rows.append(r)
        rows_2b = {}
        for pn, conds in (("off", ("ltp_pair",)),
                          ("rev_mir_is3", ("ltp_pair", "ltd_pair", "unpaired")),
                          ("pair_ltd_is3", ("ltp_pair", "ltd_pair", "unpaired"))):
            for cond in conds:
                for tk in (0, 1):
                    for sd in seeds:
                        r = load_json(stem_2b(pn, PLAST_OPT1[pn], cond, tk, sd, pz_2b, model))
                        rows_2b[(pn, cond, tk, sd)] = r
                        if r:
                            all_rows.append(r)
        rows_2c = {}
        for pn, mode in (("off", "frozen_coached"), ("rev_mir_is3", "coached"),
                         ("rev_mir_is3", "random_coached"), ("rev_mir_is3", "none")):
            for sd in seeds:
                r = load_json(stem_2c(pn, PLAST_OPT1[pn], mode, sd, pz_2c, model))
                rows_2c[(pn, mode, sd)] = r
                if r:
                    all_rows.append(r)
        s2a_rev = score_2a(rows_2a, "rev_mir_is3", seeds)
        s2b_rev = score_2b(rows_2b, "rev_mir_is3", seeds)
        s2b_pltd = score_2b(rows_2b, "pair_ltd_is3", seeds)
        s2c_rev = score_2c(rows_2c, "rev_mir_is3", seeds)
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        verdict = {
            "arm": ARM_NAME,
            "rev_ssa_pass": bool(s2a_rev.get("pass")),
            "rev_pair_pass": bool(s2b_rev.get("pass")),
            "rev_cl_pass": bool(s2c_rev.get("pass")),
            "pair_ltd_2b_pass": bool(s2b_pltd.get("pass")),
            "any_pass": bool(s2a_rev.get("pass") or s2b_rev.get("pass") or s2c_rev.get("pass") or s2b_pltd.get("pass")),
        }
        summary = {
            "rule": RULE, "arm": ARM_NAME, "params": ARM_PARAMS, "plast": PLAST_OPT1, "seeds": list(seeds),
            "proto": {"map": pz_map, "2a": pz_2a, "2b": pz_2b, "2c": pz_2c},
            "gpu_h": gpu_h, "used_h": uh, "quads": quads_out,
            "test_2a_ssa": {"rev_mir_is3": s2a_rev},
            "test_2b_pair": {"rev_mir_is3": s2b_rev, "pair_ltd_is3": s2b_pltd},
            "test_2c_cl": {"rev_mir_is3": s2c_rev},
            "verdict": verdict,
        }
        (out / "tier2_opt1.json").write_text(json.dumps(summary, indent=1))
        return summary

    if not a.score_only:
        run_and_budget(S2B._safe_map_p, [(ARM_NAME, ARM_PARAMS, sd, pz_map, model, str(out)) for sd in seeds])
        save_now()
        if a.smoke or used_h < BUDGET_H:
            jobs_2a = [(pn, PLAST_OPT1[pn], sk, sd, pz_2a, pz_map, model, str(out))
                       for pn in ("off", "rev_mir_is3") for sk in (0, 1) for sd in seeds]
            for j in jobs_2a:
                if not a.smoke and used_h >= BUDGET_H:
                    break
                run_and_budget(_safe_2a, [j])
                save_now()
        if a.smoke or used_h < BUDGET_H:
            jobs_2c = [(pn, PLAST_OPT1[pn], mode, sd, pz_2c, pz_map, model, str(out))
                       for pn, mode in (("off", "frozen_coached"), ("rev_mir_is3", "coached"),
                                        ("rev_mir_is3", "random_coached"), ("rev_mir_is3", "none"))
                       for sd in seeds]
            for j in jobs_2c:
                if not a.smoke and used_h >= BUDGET_H:
                    break
                run_and_budget(_safe_2c, [j])
                save_now()
        if a.smoke or used_h < BUDGET_H:
            jobs_2b = ([(pn, PLAST_OPT1[pn], cond, tk, sd, pz_2b, pz_map, model, str(out))
                        for pn, conds in (("off", ("ltp_pair",)),
                                          ("pair_ltd_is3", ("ltp_pair", "ltd_pair", "unpaired")),
                                          ("rev_mir_is3", ("ltp_pair", "ltd_pair", "unpaired")))
                        for cond in conds for tk in (0, 1) for sd in seeds])
            for j in jobs_2b:
                if not a.smoke and used_h >= BUDGET_H:
                    break
                run_and_budget(_safe_2b, [j])
                save_now()

    summary = save_now()
    print(json.dumps({"gpu_h": summary["gpu_h"], "verdict": summary["verdict"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
