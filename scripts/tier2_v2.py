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

from biocompute.device import SimulatedBiocomputer  # noqa: E402
from biocompute.interface.feedback import Feedback  # noqa: E402
from biocompute.runguard import Guard, job_key  # noqa: E402

BUDGET_H = 7.0
ARM_NAME = T1.ARM_NAME
ARM_PARAMS = dict(T1.ARM_PARAMS)
SEEDS = (0, 1)
RULES = ("rev_istdp_g", "mult_istdp_g")
PLAST_CFGS = dict(T1.PLAST_CFGS)
PAIR_LAG_MS = {"mult_istdp_g": 10.0, "rev_istdp_g": 12.0, "off": 10.0}

PROTO_MAP = {k: T1.PROTO[k] for k in ("warm_s", "rest_s", "map_stims", "map_isi_ms", "pulse_gap_ms", "charge_pc", "chunk_ms")}
SMOKE_MAP = {k: T1.SMOKE_PROTO[k] for k in ("warm_s", "rest_s", "map_stims", "map_isi_ms", "pulse_gap_ms", "charge_pc", "chunk_ms")}

PROTO_2A = dict(warm_s=30.0, n_oddball=300, isi_ms=1000.0, ratio=6, wash_s=30.0, post_n=20, post_isi_ms=2000.0,
                pulse_gap_ms=10.0, charge_pc=400.0, chunk_ms=1000.0)
SMOKE_2A = dict(warm_s=1.0, n_oddball=24, isi_ms=500.0, ratio=6, wash_s=2.0, post_n=4, post_isi_ms=500.0,
                pulse_gap_ms=10.0, charge_pc=400.0, chunk_ms=500.0)

PROTO_2B = dict(warm_s=30.0, probe_n=30, probe_isi_ms=1000.0, n_pair=200, pair_isi_ms=1000.0, unpaired_ms=500.0,
                wash_s=30.0, pulse_gap_ms=10.0, charge_pc=400.0, chunk_ms=1000.0)
SMOKE_2B = dict(warm_s=1.0, probe_n=4, probe_isi_ms=500.0, n_pair=12, pair_isi_ms=500.0, unpaired_ms=250.0,
                wash_s=2.0, pulse_gap_ms=10.0, charge_pc=400.0, chunk_ms=500.0)

PROTO_2C = dict(warm_s=30.0, cal_n=20, cal_isi_ms=2000.0, block_trials=50, probe_reps=3, probe_isi_ms=200.0,
                fb_s=2.0, recover_s=2.4, fb_reps=10, fb_isi_ms=200.0, wash_s=30.0, ret_n=20, ret_isi_ms=2000.0,
                pulse_gap_ms=10.0, charge_pc=400.0, chunk_ms=1000.0)
SMOKE_2C = dict(warm_s=1.0, cal_n=4, cal_isi_ms=600.0, block_trials=6, probe_reps=2, probe_isi_ms=200.0,
                fb_s=0.8, recover_s=0.4, fb_reps=2, fb_isi_ms=200.0, wash_s=2.0, ret_n=4, ret_isi_ms=600.0,
                pulse_gap_ms=10.0, charge_pc=400.0, chunk_ms=500.0)

CL_PARADIGMS = ("coached", "shahaf", "dishbrain")
CL_MODES_ACTIVE = ("coached", "shahaf", "dishbrain", "random_coached", "random_shahaf", "random_dishbrain", "none")
CL_MODES_FROZEN = ("frozen_coached_rev", "frozen_coached_mult", "frozen_shahaf", "frozen_dishbrain")

RULE = dict(
    model="m1_r155 (exact Stage 1.9 dual-seed winner, zero retuning) across seeds 0 and 1 (8 organoids, 8/8 quads)",
    rules="rev_istdp_g (Verhoog reversed stdp_scale=0.50 istdp_eta=0.0025 het_beta=1e-3), mult_istdp_g (pair mult=True "
          "stdp_scale=0.05 istdp_eta=0.0025 het_beta=1e-3), plus matched off/frozen, unpaired, random, and none controls",
    tests="2A: Eytan et al. 2003 counterbalanced 5:1 oddball SSA (300 pulses @ 1 Hz + 30 s washout + 40 frozen post-probes); "
          "2B: pathway-specific paired conditioning (200 pairings @ 1 Hz on wire 0 vs wire 1: ltp_pair, ltd_pair, unpaired, off "
          "+ 30 s washout + frozen pre/post probes); "
          "2C: closed-loop 2-block reversal learning (target 0 -> 30 s washout + 20 frozen retention -> target 1 -> 30 s washout "
          "+ 20 frozen retention) comparing coached, shahaf (error-only stimulus removal), and dishbrain (predictable vs "
          "unpredictable Feedback) against matched frozen, random, and none controls",
    gates="2A ssa_pass: SI_online>0.05 & >off (p<0.05) AND persistent SI_post>0.05 & >off (p<0.05, >=6/8 orgs positive), 0 runaways; "
          "2B pair_pass: timing diff Delta_sel(ltp)-Delta_sel(ltd)>0.05 (p<0.05, >=6/8 same sign) AND >=1 timing beats both off & "
          "unpaired (p<0.05), 0 runaways; "
          "2C cl_pass: mean online reversal acc (last 25 trials/block)>=0.60 & >=+0.10 over frozen/random/none (p<0.05, >=6/8 wins) "
          "AND persistent 30 s frozen retention>=0.58 & >frozen/random (p<0.05), 0 runaways",
    cap_h=BUDGET_H,
)


def map_stem(seed: int, pz: dict, model: dict) -> str:
    return job_key(f"t2_map_{ARM_NAME}_s{seed}", {"params": ARM_PARAMS, "seed": seed, "proto": pz, "model": model})


def stem_2a(rule_name: str, rule_cfg: dict, std_k: int, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"t2a_{rule_name}_std{std_k}_s{seed}",
                   {"params": ARM_PARAMS, "rule": rule_name, "plast": rule_cfg, "std_k": std_k, "seed": seed,
                    "proto": pz, "model": model})


def stem_2b(rule_name: str, rule_cfg: dict, cond: str, target: int, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"t2b_{rule_name}_{cond}_w{target}_s{seed}",
                   {"params": ARM_PARAMS, "rule": rule_name, "plast": rule_cfg, "cond": cond, "target": target,
                    "seed": seed, "proto": pz, "model": model})


def stem_2c(rule_name: str, rule_cfg: dict, mode: str, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"t2c_{rule_name}_{mode}_s{seed}",
                   {"params": ARM_PARAMS, "rule": rule_name, "plast": rule_cfg, "mode": mode, "seed": seed,
                    "proto": pz, "model": model})


def load_map(out: Path, seed: int, pz_map: dict, model: dict) -> tuple[dict, torch.Tensor]:
    st = map_stem(seed, pz_map, model)
    p = out / "jobs" / f"{st}.json"
    mp = json.loads(p.read_text())
    tg = torch.as_tensor(np.load(p.with_suffix(".rest.npy")), dtype=torch.float32)
    return mp, tg


def build_dev(seed: int, warm_s: float, chunk_ms: float, model: dict):
    ccfg, mcfg = S19.configs_of(ARM_PARAMS, wells=4, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg)
    for _ in range(max(1, int(round(warm_s * 1000.0 / chunk_ms)))):
        dev.step(chunk_ms)
    c = dev.culture
    pre_e, post_e = c.excitatory[c.pre], c.excitatory[c.post]
    ee_m, ie_m = pre_e & post_e, (~pre_e) & post_e
    w_ee0, w_ie0 = c.w[ee_m].clone(), c.w[ie_m].clone()
    ee0 = float(w_ee0.mean()) if ee_m.any() else 1.0
    ie0 = float(w_ie0.mean()) if ie_m.any() else 1.0
    return dev, (ee_m, ie_m, w_ee0, w_ie0, ee0, ie0)


def step_quiet(dev, sec: float, chunk_ms: float, g: Guard, stem: str, label: str) -> None:
    n = max(1, int(round(sec * 1000.0 / chunk_ms)))
    step_ms = sec * 1000.0 / n
    c = dev.culture
    for i in range(n):
        if clv.stop_requested():
            raise clv.Stopped(f"{stem} in {label} at {i}/{n}")
        dev.step(step_ms)
        if g.due():
            g.check(bool(torch.isfinite(c.v).all() and torch.isfinite(c.w).all()), "culture state has NaN/Inf")
            g.beat(i, n, phase=label)


def deliver_pulses(dev, chans: list[int], times_ms: list[float], amps: list[float]) -> None:
    if chans:
        dev.stimulate(np.asarray(chans, int), np.asarray(times_ms, float), np.asarray(amps, float))


def pair_stim_spec(rule_name: str, cond: str, enc_ch: int, dec_ch: int, amp: float,
                   unpaired_ms: float) -> tuple[list[int], list[float], list[float]]:
    if cond == "unpaired":
        return [enc_ch, dec_ch], [0.0, unpaired_ms], [amp, amp]
    lag = PAIR_LAG_MS[rule_name]
    rev_rule = rule_name == "rev_istdp_g"
    dec_first = (cond == "ltp_pair") if rev_rule else (cond == "ltd_pair")
    if dec_first:
        return [dec_ch, enc_ch], [0.0, lag], [amp, amp]
    return [enc_ch, dec_ch], [0.0, lag], [amp, amp]


def balanced_probe(dev, quads: list, n_per: int, isi_ms: float, gap_ms: float, amp: float, g: Guard, stem: str,
                   label: str) -> tuple[list[list[float]], list[list[float]]]:
    c = dev.culture
    saved = c.plasticity
    c.plasticity = None
    et, ec, st_t, st_k = [], [], [], []
    n_tot = 2 * n_per
    for i in range(n_tot):
        if clv.stop_requested():
            raise clv.Stopped(f"{stem} in {label} at {i}/{n_tot}")
        k = i % 2
        chans = [8 * w + q["enc"][k] for w, q in enumerate(quads) if q is not None]
        if chans:
            st_t.append(float(c.t_ms))
            st_k.append(k)
            n = len(chans)
            deliver_pulses(dev, chans * 2, [0.0] * n + [gap_ms] * n, [amp] * (2 * n))
        at = float(c.t_ms)
        b = dev.step(isi_ms)
        et.append(at + b.times_ms)
        ec.append(b.channels.astype(np.int16))
        if g.due():
            g.check(bool(torch.isfinite(c.v).all()), "culture.v has NaN/Inf")
            g.beat(i, n_tot, phase=label)
    c.plasticity = saved
    T = np.concatenate(et) if et else np.zeros(0, float)
    CH = np.concatenate(ec).astype(int) if ec else np.zeros(0, int)
    o = np.argsort(T, kind="stable")
    T, CH = T[o], CH[o]
    st_t_a, st_k_a = np.asarray(st_t, float), np.asarray(st_k, int)
    dec_g, all7_g = [], []
    for w, q in enumerate(quads):
        if q is None:
            dec_g.append([0.0, 0.0])
            all7_g.append([0.0, 0.0])
            continue
        dg, ag = [], []
        for k in (0, 1):
            ts = st_t_a[st_k_a == k]
            dg.append(round(float(D.evoked(T, CH, ts, 8 * w + q["dec"][k]).mean()), 4))
            others = [8 * w + ch for ch in range(8) if ch != q["enc"][k]]
            ag.append(round(float(sum(D.evoked(T, CH, ts, ch).mean() for ch in others)), 4))
        dec_g.append(dg)
        all7_g.append(ag)
    return dec_g, all7_g


def dual_probe_trial(dev, quads: list, reps: int, isi_ms: float, gap_ms: float, amp: float) -> tuple[np.ndarray, np.ndarray]:
    c = dev.culture
    a = np.zeros(4, float)
    b_ = np.zeros(4, float)
    for _ in range(reps):
        chans = [8 * w + e for w, q in enumerate(quads) if q is not None for e in q["enc"]]
        n = len(chans)
        deliver_pulses(dev, chans * 2, [0.0] * n + [gap_ms] * n, [amp] * (2 * n))
        sp = dev.step(isi_ms)
        m = (sp.times_ms >= D.WIN["post"][0]) & (sp.times_ms < D.WIN["post"][1])
        ch = sp.channels[m]
        for w, q in enumerate(quads):
            if q is not None:
                a[w] += float((ch == 8 * w + q["dec"][0]).sum())
                b_[w] += float((ch == 8 * w + q["dec"][1]).sum())
    return a, b_


def eval_map(job: tuple) -> dict:
    seed, pz, model, out = job
    st = map_stem(seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    rest_p = path.with_suffix(".rest.npy")
    if path.exists() and rest_p.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"t2m:{ARM_NAME}:s{seed}", Path(out) / "heartbeat")
    ccfg, mcfg = S19.configs_of(ARM_PARAMS, wells=4, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg)
    for _ in range(max(1, int(round(pz["warm_s"] * 1000.0 / pz["chunk_ms"])))):
        dev.step(pz["chunk_ms"])
    _, cr, counts, _ = S1.step_collect(dev, pz["rest_s"], pz["chunk_ms"], g, st, "rest")
    targets = (counts.float() / pz["rest_s"]).clamp_min(D.FLOOR_HZ).cpu().numpy()
    rest_hz = [float(np.bincount(cr[(cr >= 8 * w) & (cr < 8 * w + 8)] - 8 * w, minlength=8).mean() / pz["rest_s"])
               for w in range(4)]
    map_ev = [([e], pz["charge_pc"]) for _ in range(pz["map_stims"]) for e in range(8)]
    tm, cm, stm, em, _, _, _ = S1.deliver_v2(dev, map_ev, 2.0, pz["map_isi_ms"], pz["pulse_gap_ms"], pz["map_isi_ms"],
                                             g, st, "map")
    quads = []
    for w in range(4):
        chans = list(range(8 * w, 8 * w + 8))
        G, SE = D.map_gains(tm, cm, stm, em, chans)
        q = D.choose_quad(G, SE)
        if q is not None:
            q["fb"] = [e for e in range(8) if e not in q["enc"] and e not in q["dec"]]
        quads.append(q)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(rest_p, targets)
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


def _safe_map(job):
    try:
        return eval_map(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def oddball_seq(n_total: int, ratio: int, std_k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(1000 + seed)
    seq = []
    n_blk = math.ceil(n_total / ratio)
    for _ in range(n_blk):
        blk = [std_k] * (ratio - 1) + [1 - std_k]
        rng.shuffle(blk)
        seq.extend(blk)
    return np.asarray(seq[:n_total], int)


def eval_2a(job: tuple) -> dict:
    rule_name, rule_cfg, std_k, seed, pz, pz_map, model, out = job
    st = stem_2a(rule_name, rule_cfg, std_k, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = load_map(Path(out), seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"t2a:{rule_name}:std{std_k}:s{seed}", Path(out) / "heartbeat")
    dev, wpack = build_dev(seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    c.plasticity = S1.make_v2_rules(rule_cfg, c, targets.to(c.device))
    seq = oddball_seq(pz["n_oddball"], pz["ratio"], std_k, seed)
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
            deliver_pulses(dev, chans * 2, [0.0] * n + [pz["pulse_gap_ms"]] * n, [amp] * (2 * n))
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
        step_quiet(dev, pz["wash_s"], pz["chunk_ms"], g, st, "wash")
        post_dec, post_all7 = balanced_probe(dev, quads, pz["post_n"], pz["post_isi_ms"], pz["pulse_gap_ms"], amp, g,
                                             st, "post")
    else:
        post_dec, post_all7 = [[0.0, 0.0]] * 4, [[0.0, 0.0]] * 4
    res = {"kind": "2a", "rule": rule_name, "std_k": std_k, "seed": seed, "stem": st, "runaway": runaway,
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
    rule_name, rule_cfg, cond, target, seed, pz, pz_map, model, out = job
    st = stem_2b(rule_name, rule_cfg, cond, target, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = load_map(Path(out), seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"t2b:{rule_name}:{cond}:w{target}:s{seed}", Path(out) / "heartbeat")
    dev, wpack = build_dev(seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    amp = pz["charge_pc"] / S1.F.MAX_PC
    pre_dec, pre_all7 = balanced_probe(dev, quads, pz["probe_n"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp, g, st, "pre")
    c.plasticity = S1.make_v2_rules(rule_cfg, c, targets.to(c.device))
    runaway = False
    recent = []
    for i in range(pz["n_pair"]):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} at pair {i}/{pz['n_pair']}")
        chs, tts, amps = [], [], []
        for w, q in enumerate(quads):
            if q is None:
                continue
            ch, tt, am = pair_stim_spec(rule_name, cond, 8 * w + q["enc"][target], 8 * w + q["dec"][target], amp,
                                        pz["unpaired_ms"])
            chs.extend(ch)
            tts.extend(tt)
            amps.extend(am)
        deliver_pulses(dev, chs, tts, amps)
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
        step_quiet(dev, pz["wash_s"], pz["chunk_ms"], g, st, "wash")
        post_dec, post_all7 = balanced_probe(dev, quads, pz["probe_n"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp, g,
                                             st, "post")
    else:
        post_dec, post_all7 = [[0.0, 0.0]] * 4, [[0.0, 0.0]] * 4
    res = {"kind": "2b", "rule": rule_name, "cond": cond, "target": target, "seed": seed, "stem": st,
           "runaway": runaway, "weights": weights, "pre_dec": pre_dec, "post_dec": post_dec,
           "pre_all7": pre_all7, "post_all7": post_all7, "wall_s": round(time.time() - t0, 1)}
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
    rule_name, rule_cfg, mode, seed, pz, pz_map, model, out = job
    st = stem_2c(rule_name, rule_cfg, mode, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = load_map(Path(out), seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"t2c:{rule_name}:{mode}:s{seed}", Path(out) / "heartbeat")
    dev, wpack = build_dev(seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    amp = pz["charge_pc"] / S1.F.MAX_PC
    rng = np.random.default_rng(5000 + seed)
    cal_diffs = np.zeros((pz["cal_n"], 4), float)
    probe_dur = pz["probe_reps"] * pz["probe_isi_ms"]
    cal_gap = max(100.0, pz["cal_isi_ms"] - probe_dur)
    for i in range(pz["cal_n"]):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} in cal at {i}/{pz['cal_n']}")
        a, b_ = dual_probe_trial(dev, quads, pz["probe_reps"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp)
        cal_diffs[i] = a - b_
        dev.step(cal_gap)
    bias = np.median(cal_diffs, axis=0)
    is_frozen = mode.startswith("frozen_")
    if is_frozen:
        c.plasticity = None
    else:
        c.plasticity = S1.make_v2_rules(rule_cfg, c, targets.to(c.device))
    pair_rule = "rev_istdp_g" if mode == "frozen_coached_rev" else ("mult_istdp_g" if mode == "frozen_coached_mult" else rule_name)
    fb_objs = []
    for w, q in enumerate(quads):
        fb_ch = [8 * w + e for e in (q["fb"] if q is not None else [4, 5, 6, 7])]
        fb_mode = "random" if mode == "random_dishbrain" else "dishbrain"
        fb_objs.append(Feedback(np.asarray(fb_ch, int), mode=fb_mode, predictable_hz=100.0, predictable_ms=100.0,
                                predictable_amp=amp * 0.7, unpredictable_hz=5.0, unpredictable_s=pz["fb_s"],
                                unpredictable_amp=amp, seed=7000 + 10 * seed + w))
    runaway = False
    blocks_out = []
    for bi, target in enumerate((0, 1)):
        if runaway:
            break
        trial_choices = []
        trial_scores = []
        trial_fb = []
        for ti in range(pz["block_trials"]):
            if clv.stop_requested():
                raise clv.Stopped(f"{st} in b{bi} t{ti}/{pz['block_trials']}")
            a, b_ = dual_probe_trial(dev, quads, pz["probe_reps"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp)
            scores = (a - b_) - bias
            choices = [0 if scores[w] > 0 else (1 if scores[w] < 0 else int(rng.integers(2))) for w in range(4)]
            trial_choices.append(choices)
            trial_scores.append([round(float(x), 3) for x in scores])
            fb_given = [0] * 4
            if mode in ("dishbrain", "random_dishbrain", "frozen_dishbrain"):
                for w, q in enumerate(quads):
                    if q is None:
                        continue
                    fb_objs[w].predictable_left_ms = 0.0
                    fb_objs[w].unpredictable_left_ms = 0.0
                    if choices[w] == target:
                        fb_objs[w].good()
                    else:
                        fb_objs[w].bad()
                        fb_given[w] = 1
                n_fb = max(1, int(round(pz["fb_s"] * 1000.0 / 100.0)))
                fb_spikes = 0
                for _ in range(n_fb):
                    chs, tts, amps = [], [], []
                    for w in range(4):
                        ch, tt, am = fb_objs[w].pulses(100.0)
                        if len(ch):
                            chs.append(ch)
                            tts.append(tt)
                            amps.append(am)
                    if chs:
                        dev.stimulate(np.concatenate(chs), np.concatenate(tts), np.concatenate(amps))
                    fb_spikes += len(dev.step(100.0).channels)
            elif mode == "none":
                fb_spikes = len(dev.step(pz["fb_s"] * 1000.0).channels)
            else:
                fb_spikes = 0
                rem_ms = pz["fb_s"] * 1000.0 - pz["fb_reps"] * pz["fb_isi_ms"]
                act_k = []
                for w, q in enumerate(quads):
                    if q is None:
                        act_k.append(None)
                    elif mode == "random_coached":
                        if rng.random() < 0.5:
                            act_k.append(("pair", int(rng.integers(2))))
                            fb_given[w] = 1
                        else:
                            act_k.append(None)
                    elif mode == "random_shahaf":
                        if rng.random() < 0.5:
                            act_k.append(("err", int(rng.integers(2))))
                            fb_given[w] = 1
                        else:
                            act_k.append(None)
                    elif choices[w] == target:
                        act_k.append(None)
                    elif mode in ("coached", "frozen_coached_rev", "frozen_coached_mult"):
                        act_k.append(("pair", target))
                        fb_given[w] = 1
                    elif mode in ("shahaf", "frozen_shahaf"):
                        act_k.append(("err", choices[w]))
                        fb_given[w] = 1
                for _ in range(pz["fb_reps"]):
                    chs, tts, amps = [], [], []
                    for w, ak in enumerate(act_k):
                        if ak is None:
                            continue
                        q = quads[w]
                        kind_a, k_a = ak
                        if kind_a == "pair":
                            ch, tt, am = pair_stim_spec(pair_rule, "ltp_pair", 8 * w + q["enc"][k_a],
                                                        8 * w + q["dec"][k_a], amp, 100.0)
                            chs.extend(ch)
                            tts.extend(tt)
                            amps.extend(am)
                        else:
                            ech = 8 * w + q["enc"][k_a]
                            chs.extend([ech, ech])
                            tts.extend([0.0, pz["pulse_gap_ms"]])
                            amps.extend([amp, amp])
                    deliver_pulses(dev, chs, tts, amps)
                    fb_spikes += len(dev.step(pz["fb_isi_ms"]).channels)
                if rem_ms > 0:
                    fb_spikes += len(dev.step(rem_ms).channels)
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
        ret_acc = [0.5] * 4
        ret_score = [0.0] * 4
        if not runaway:
            step_quiet(dev, pz["wash_s"], pz["chunk_ms"], g, st, f"wash_b{bi}")
            saved_p = c.plasticity
            c.plasticity = None
            ret_gap = max(100.0, pz["ret_isi_ms"] - probe_dur)
            r_ch = np.zeros((pz["ret_n"], 4), int)
            r_sc = np.zeros((pz["ret_n"], 4), float)
            for ri in range(pz["ret_n"]):
                a, b_ = dual_probe_trial(dev, quads, pz["probe_reps"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp)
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
        acc_all = [round(float((tc_arr[:, w] == target).mean()), 4) if len(tc_arr) else 0.5 for w in range(4)]
        acc_late = [round(float((tc_arr[half:, w] == target).mean()), 4) if len(tc_arr[half:]) else 0.5 for w in range(4)]
        sc_late = [round(float(ts_arr[half:, w].mean()), 4) if len(ts_arr[half:]) else 0.0 for w in range(4)]
        fb_n = [int(sum(row[w] for row in trial_fb)) for w in range(4)]
        blocks_out.append({
            "block": bi, "target": target, "acc_all": acc_all, "acc_late": acc_late, "score_late": sc_late,
            "ret_acc": ret_acc, "ret_score": ret_score, "fb_trials": fb_n, "weights": w_blk,
        })
    res = {"kind": "2c", "rule": rule_name, "mode": mode, "seed": seed, "stem": st, "runaway": runaway,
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


def paired_ttest_gt0(xs: np.ndarray) -> tuple[float, float]:
    from scipy import stats

    x = np.asarray(xs, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return 0.0, 1.0
    if float(np.std(x, ddof=1)) < 1e-12:
        m = float(np.mean(x))
        return round(m, 4), 0.0 if m > 0 else 1.0
    t_stat, p_two = stats.ttest_1samp(x, 0.0)
    p_one = float(p_two / 2.0) if t_stat > 0 else float(1.0 - p_two / 2.0)
    return round(float(np.mean(x)), 4), round(p_one, 5)


def ssa_index(r_a_std: list[float], r_b_std: list[float]) -> float:
    r_std_a, r_dev_b = float(r_a_std[0]), float(r_a_std[1])
    r_dev_a, r_std_b = float(r_b_std[0]), float(r_b_std[1])
    num = (r_dev_a - r_std_a) + (r_dev_b - r_std_b)
    den = max(abs(r_dev_a) + abs(r_std_a) + abs(r_dev_b) + abs(r_std_b), 1e-6)
    return float(num / den)


def score_2a(rows_by_rule: dict, seeds: tuple[int, ...]) -> dict:
    def extract(rn: str, key: str) -> np.ndarray | None:
        rs = rows_by_rule.get(rn, {})
        vals = []
        for s_ in seeds:
            r0, r1 = rs.get((0, s_)), rs.get((1, s_))
            if r0 is None or r1 is None:
                return None
            for w in range(4):
                vals.append(ssa_index(r0[key][w], r1[key][w]))
        return np.asarray(vals, float)

    off_on = extract("off", "online_dec")
    off_po = extract("off", "post_dec")
    off_on7 = extract("off", "online_all7")
    off_po7 = extract("off", "post_all7")
    out = {"off": {
        "online_dec": None if off_on is None else round(float(off_on.mean()), 4),
        "post_dec": None if off_po is None else round(float(off_po.mean()), 4),
        "online_all7": None if off_on7 is None else round(float(off_on7.mean()), 4),
        "post_all7": None if off_po7 is None else round(float(off_po7.mean()), 4),
        "per_org_post": None if off_po is None else [round(float(x), 4) for x in off_po],
    }}
    for rn in RULES:
        on_d, po_d = extract(rn, "online_dec"), extract(rn, "post_dec")
        on_7, po_7 = extract(rn, "online_all7"), extract(rn, "post_all7")
        rs = rows_by_rule.get(rn, {})
        if on_d is None or po_d is None or off_on is None or off_po is None:
            out[rn] = {"tested": False, "pass": False}
            continue
        runaways = sum(bool(r.get("runaway")) for r in rs.values() if r is not None)
        d_on, p_on = paired_ttest_gt0(on_d - off_on)
        d_po, p_po = paired_ttest_gt0(po_d - off_po)
        _, p_po_zero = paired_ttest_gt0(po_d)
        d_on7, p_on7 = paired_ttest_gt0(on_7 - off_on7)
        d_po7, p_po7 = paired_ttest_gt0(po_7 - off_po7)
        pos_n = int((po_d > 0).sum())
        n_org = len(po_d)
        ok = bool(runaways == 0 and float(on_d.mean()) > 0.05 and d_on > 0.05 and p_on < 0.05
                  and float(po_d.mean()) > 0.05 and d_po > 0.05 and p_po < 0.05 and pos_n >= math.ceil(0.75 * n_org))
        ws = [r["weights"] for r in rs.values() if r is not None]
        out[rn] = {
            "tested": True, "pass": ok, "runaways": runaways,
            "online_dec": {"mean": round(float(on_d.mean()), 4), "vs_off": d_on, "p_vs_off": p_on,
                           "per_org": [round(float(x), 4) for x in on_d]},
            "post_dec": {"mean": round(float(po_d.mean()), 4), "vs_off": d_po, "p_vs_off": p_po,
                         "p_gt0": p_po_zero, "pos_orgs": pos_n, "n_orgs": n_org,
                         "per_org": [round(float(x), 4) for x in po_d]},
            "online_all7": {"mean": round(float(on_7.mean()), 4), "vs_off": d_on7, "p_vs_off": p_on7},
            "post_all7": {"mean": round(float(po_7.mean()), 4), "vs_off": d_po7, "p_vs_off": p_po7},
            "weights": {"ee_gt10": round(float(np.mean([w["ee_gt10"] for w in ws])), 4),
                        "ie_ratio": round(float(np.mean([w["ie_ratio"] for w in ws])), 4)},
        }
    return out


def pair_selectivity(r0: dict, r1: dict, pre_k: str, post_k: str) -> np.ndarray:
    vals = []
    for w in range(4):
        d0_w0 = r0[post_k][w][0] - r0[pre_k][w][0]
        d0_w1 = r0[post_k][w][1] - r0[pre_k][w][1]
        d1_w0 = r1[post_k][w][0] - r1[pre_k][w][0]
        d1_w1 = r1[post_k][w][1] - r1[pre_k][w][1]
        vals.append(0.5 * ((d0_w0 - d0_w1) - (d1_w0 - d1_w1)))
    return np.asarray(vals, float)


def score_2b(rows_by_rule: dict, seeds: tuple[int, ...]) -> dict:
    def extract(rn: str, cond: str, pre_k: str = "pre_dec", post_k: str = "post_dec") -> np.ndarray | None:
        rs = rows_by_rule.get(rn, {})
        xs = []
        for s_ in seeds:
            r0, r1 = rs.get((cond, 0, s_)), rs.get((cond, 1, s_))
            if r0 is None or r1 is None:
                return None
            xs.extend(pair_selectivity(r0, r1, pre_k, post_k).tolist())
        return np.asarray(xs, float)

    off_d = extract("off", "ltp_pair")
    out = {"off": None if off_d is None else {"mean": round(float(off_d.mean()), 4),
                                              "per_org": [round(float(x), 4) for x in off_d]}}
    for rn in RULES:
        ltp = extract(rn, "ltp_pair")
        ltd = extract(rn, "ltd_pair")
        unp = extract(rn, "unpaired")
        ltp7 = extract(rn, "ltp_pair", "pre_all7", "post_all7")
        ltd7 = extract(rn, "ltd_pair", "pre_all7", "post_all7")
        rs = rows_by_rule.get(rn, {})
        if ltp is None or ltd is None or unp is None or off_d is None:
            out[rn] = {"tested": False, "pass": False}
            continue
        runaways = sum(bool(r.get("runaway")) for r in rs.values() if r is not None)
        tdiff, p_tdiff = paired_ttest_gt0(ltp - ltd)
        tdiff7, p_tdiff7 = paired_ttest_gt0(ltp7 - ltd7)
        ltp_vs_off, p_ltp_off = paired_ttest_gt0(ltp - off_d)
        ltp_vs_unp, p_ltp_unp = paired_ttest_gt0(ltp - unp)
        ltd_vs_off, p_ltd_off = paired_ttest_gt0(off_d - ltd)
        ltd_vs_unp, p_ltd_unp = paired_ttest_gt0(unp - ltd)
        same_n = int(((ltp - ltd) > 0).sum())
        n_org = len(ltp)
        ltp_sep = ltp_vs_off > 0 and p_ltp_off < 0.05 and ltp_vs_unp > 0 and p_ltp_unp < 0.05
        ltd_sep = ltd_vs_off > 0 and p_ltd_off < 0.05 and ltd_vs_unp > 0 and p_ltd_unp < 0.05
        ok = bool(runaways == 0 and tdiff > 0.05 and p_tdiff < 0.05 and same_n >= math.ceil(0.75 * n_org)
                  and (ltp_sep or ltd_sep))
        out[rn] = {
            "tested": True, "pass": ok, "runaways": runaways,
            "ltp_mean": round(float(ltp.mean()), 4), "ltd_mean": round(float(ltd.mean()), 4),
            "unpaired_mean": round(float(unp.mean()), 4),
            "timing_diff": tdiff, "p_timing_diff": p_tdiff, "same_sign_orgs": same_n, "n_orgs": n_org,
            "timing_diff_all7": tdiff7, "p_timing_diff_all7": p_tdiff7,
            "ltp_vs_off": [ltp_vs_off, p_ltp_off], "ltp_vs_unpaired": [ltp_vs_unp, p_ltp_unp],
            "ltd_below_off": [ltd_vs_off, p_ltd_off], "ltd_below_unpaired": [ltd_vs_unp, p_ltd_unp],
            "per_org": {"ltp": [round(float(x), 4) for x in ltp], "ltd": [round(float(x), 4) for x in ltd],
                        "unpaired": [round(float(x), 4) for x in unp]},
        }
    return out


def score_2c(rows_by_rule: dict, seeds: tuple[int, ...]) -> dict:
    def extract(rn: str, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int] | None:
        rs = rows_by_rule.get(rn, {})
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
    for fm in CL_MODES_FROZEN:
        ex = extract("off", fm)
        if ex is not None:
            on_v, ret_v, b0_v, b1_v, sc_v, rsc_v, run_n = ex
            frozen[fm] = {"online": round(float(on_v.mean()), 4), "retention": round(float(ret_v.mean()), 4),
                          "b0": round(float(b0_v.mean()), 4), "b1": round(float(b1_v.mean()), 4),
                          "score_shift": round(float(sc_v.mean()), 4), "ret_score_shift": round(float(rsc_v.mean()), 4),
                          "runaways": run_n, "_on": on_v, "_ret": ret_v}
    out = {"frozen": {k: {fk: fv for fk, fv in v.items() if not fk.startswith("_")} for k, v in frozen.items()}}
    for rn in RULES:
        r_out = {}
        ex_none = extract(rn, "none")
        r_out["none"] = None if ex_none is None else {
            "online": round(float(ex_none[0].mean()), 4), "retention": round(float(ex_none[1].mean()), 4),
            "b0": round(float(ex_none[2].mean()), 4), "b1": round(float(ex_none[3].mean()), 4),
            "score_shift": round(float(ex_none[4].mean()), 4), "ret_score_shift": round(float(ex_none[5].mean()), 4),
            "runaways": ex_none[6],
        }
        for par in CL_PARADIGMS:
            ex_a = extract(rn, par)
            ex_r = extract(rn, f"random_{par}")
            fm = (f"frozen_coached_{'rev' if rn == 'rev_istdp_g' else 'mult'}" if par == "coached" else f"frozen_{par}")
            fr = frozen.get(fm)
            if ex_a is None or ex_r is None or ex_none is None or fr is None:
                r_out[par] = {"tested": False, "pass": False}
                continue
            on_a, ret_a, b0_a, b1_a, sc_a, rsc_a, run_a = ex_a
            on_r, ret_r = ex_r[0], ex_r[1]
            on_n, ret_n = ex_none[0], ex_none[1]
            on_f, ret_f = fr["_on"], fr["_ret"]
            d_f, p_f = paired_ttest_gt0(on_a - on_f)
            d_r, p_r = paired_ttest_gt0(on_a - on_r)
            d_n, p_n = paired_ttest_gt0(on_a - on_n)
            dr_f, pr_f = paired_ttest_gt0(ret_a - ret_f)
            dr_r, pr_r = paired_ttest_gt0(ret_a - ret_r)
            n_org = len(on_a)
            wins_f = int((on_a > on_f).sum())
            wins_r = int((on_a > on_r).sum())
            wins_n = int((on_a > on_n).sum())
            min_wins = math.ceil(0.75 * n_org)
            on_ok = bool(float(on_a.mean()) >= 0.60 and d_f >= 0.10 and p_f < 0.05 and d_r >= 0.10 and p_r < 0.05
                         and d_n >= 0.10 and p_n < 0.05 and min(wins_f, wins_r, wins_n) >= min_wins)
            ret_ok = bool(float(ret_a.mean()) >= 0.58 and dr_f > 0 and pr_f < 0.05 and dr_r > 0 and pr_r < 0.05)
            r_out[par] = {
                "tested": True, "pass": bool(run_a == 0 and on_ok and ret_ok), "runaways": run_a,
                "online_ok": on_ok, "retention_ok": ret_ok,
                "online": round(float(on_a.mean()), 4), "b0_online": round(float(b0_a.mean()), 4),
                "b1_online": round(float(b1_a.mean()), 4), "retention": round(float(ret_a.mean()), 4),
                "score_shift": round(float(sc_a.mean()), 4), "ret_score_shift": round(float(rsc_a.mean()), 4),
                "random_online": round(float(on_r.mean()), 4), "random_retention": round(float(ret_r.mean()), 4),
                "vs_frozen": [d_f, p_f, wins_f], "vs_random": [d_r, p_r, wins_r], "vs_none": [d_n, p_n, wins_n],
                "ret_vs_frozen": [dr_f, pr_f], "ret_vs_random": [dr_r, pr_r],
                "per_org_online": [round(float(x), 4) for x in on_a],
                "per_org_ret": [round(float(x), 4) for x in ret_a],
            }
        out[rn] = r_out
    return out


def load_json(out: Path, stem: str) -> dict | None:
    p = out / "jobs" / f"{stem}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/tier2_v2")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tests", nargs="+", default=["2a", "2b", "2c"], choices=["2a", "2b", "2c"])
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
    pz_2c = dict(SMOKE_2C) if a.smoke else dict(PROTO_2C)
    seeds = (0,) if a.smoke else SEEDS
    used_h = 0.0

    def run_and_budget(fn, jobs):
        nonlocal used_h
        if a.score_only or not jobs:
            return []
        res = S1.run_pool(fn, jobs, a.workers)
        used_h = S1.add_budget(out, res)
        return res

    if not a.score_only:
        run_and_budget(_safe_map, [(s_, pz_map, model, str(out)) for s_ in seeds])
    maps = {s_: load_json(out, map_stem(s_, pz_map, model)) for s_ in seeds}

    rows_2a = {rn: {} for rn in ("off",) + RULES}
    rows_2b = {rn: {} for rn in ("off",) + RULES}
    rows_2c = {rn: {} for rn in ("off",) + RULES}

    def collect_all():
        for rn in ("off",) + RULES:
            cfg = PLAST_CFGS[rn]
            for std_k in (0, 1):
                for s_ in seeds:
                    rows_2a[rn][(std_k, s_)] = load_json(out, stem_2a(rn, cfg, std_k, s_, pz_2a, model))
            conds = ("ltp_pair",) if rn == "off" else ("ltp_pair", "ltd_pair", "unpaired")
            for cond in conds:
                for tgt in (0, 1):
                    for s_ in seeds:
                        rows_2b[rn][(cond, tgt, s_)] = load_json(out, stem_2b(rn, cfg, cond, tgt, s_, pz_2b, model))
            modes = CL_MODES_FROZEN if rn == "off" else CL_MODES_ACTIVE
            for mode in modes:
                for s_ in seeds:
                    rows_2c[rn][(mode, s_)] = load_json(out, stem_2c(rn, cfg, mode, s_, pz_2c, model))

    def save_now():
        collect_all()
        s2a = score_2a(rows_2a, seeds)
        s2b = score_2b(rows_2b, seeds)
        s2c = score_2c(rows_2c, seeds)
        all_rows = [r for r in maps.values() if r] + [
            r for grp in (rows_2a, rows_2b, rows_2c) for d in grp.values() for r in d.values() if r]
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        verdict = {
            "ssa_pass": [rn for rn in RULES if (s2a.get(rn) or {}).get("pass")],
            "pair_pass": [rn for rn in RULES if (s2b.get(rn) or {}).get("pass")],
            "cl_pass": [f"{rn}:{p}" for rn in RULES for p in CL_PARADIGMS if ((s2c.get(rn) or {}).get(p) or {}).get("pass")],
        }
        summary = {
            "rule": RULE, "arm": ARM_NAME, "seeds": list(seeds), "rules": list(RULES),
            "proto": {"map": pz_map, "2a": pz_2a, "2b": pz_2b, "2c": pz_2c},
            "gpu_h": gpu_h, "used_h": uh,
            "quads": {str(s_): sum(q is not None for q in (maps[s_] or {}).get("quads", [])) for s_ in seeds},
            "test_2a_ssa": s2a, "test_2b_pair": s2b, "test_2c_closed_loop": s2c, "verdict": verdict,
        }
        (out / "tier2.json").write_text(json.dumps(summary, indent=1))
        return summary

    if "2a" in a.tests and not a.score_only:
        for rn in ("off",) + RULES:
            if not a.smoke and used_h >= BUDGET_H:
                break
            cfg = PLAST_CFGS[rn]
            jobs = [(rn, cfg, std_k, s_, pz_2a, pz_map, model, str(out)) for std_k in (0, 1) for s_ in seeds]
            run_and_budget(_safe_2a, jobs)
            save_now()

    if "2b" in a.tests and not a.score_only:
        for rn in ("off",) + RULES:
            conds = ("ltp_pair",) if rn == "off" else ("ltp_pair", "ltd_pair", "unpaired")
            cfg = PLAST_CFGS[rn]
            for cond in conds:
                if not a.smoke and used_h >= BUDGET_H:
                    break
                jobs = [(rn, cfg, cond, tgt, s_, pz_2b, pz_map, model, str(out)) for tgt in (0, 1) for s_ in seeds]
                run_and_budget(_safe_2b, jobs)
                save_now()

    if "2c" in a.tests and not a.score_only:
        for fm in CL_MODES_FROZEN:
            if not a.smoke and used_h >= BUDGET_H:
                break
            jobs = [("off", PLAST_CFGS["off"], fm, s_, pz_2c, pz_map, model, str(out)) for s_ in seeds]
            run_and_budget(_safe_2c, jobs)
            save_now()
        for rn in RULES:
            cfg = PLAST_CFGS[rn]
            for mode in CL_MODES_ACTIVE:
                if not a.smoke and used_h >= BUDGET_H:
                    break
                jobs = [(rn, cfg, mode, s_, pz_2c, pz_map, model, str(out)) for s_ in seeds]
                run_and_budget(_safe_2c, jobs)
                save_now()

    summary = save_now()
    print(json.dumps({"gpu_h": summary["gpu_h"], "quads": summary["quads"], "verdict": summary["verdict"]}, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
