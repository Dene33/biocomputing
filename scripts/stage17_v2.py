from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import burst_rise as BR  # noqa: E402
import closed_loop_vestibular as clv  # noqa: E402
import drift_organoid as D  # noqa: E402
import refit_grouped as RG  # noqa: E402
import stage1_v2 as S1  # noqa: E402
import stage15_v2 as S15  # noqa: E402
import stage16_v2 as S16  # noqa: E402
import structure_organoid as S  # noqa: E402
import twin_card as TC  # noqa: E402

from biocompute.culture.organoid_v2 import make_config_v2  # noqa: E402
from biocompute.device import SimulatedBiocomputer  # noqa: E402
from biocompute.mea.electrodes import make_mea_config  # noqa: E402
from biocompute.runguard import Guard, job_key  # noqa: E402

BUDGET_H = 4.5
MAP_ORDER = (0, 7, 3, 6, 1, 5, 2, 4)
BASE_FIXED = dict(
    clusters=3,
    bridge=0.004,
    w_ei_ns=2.591704,
    w_ie_ns=5.721378,
    stp_ei_u=0.2112,
    adapt_inh_ns=0.656614,
    refractory_exc_ms=8.988565,
    refractory_inh_ms=3.081115,
    v_reset_exc_mv=-62.178379,
    tonic_exc=0.565,
    tonic_inh=0.471223,
    tonic_spread=0.380259,
    noise_mv=3.0,
)
SPACE = (
    ("long_exc_frac", 0.22, 0.45, False),
    ("long_exc_um", 220.0, 320.0, False),
    ("length_um", 50.0, 75.0, False),
    ("length_inh_um", 75.0, 125.0, False),
    ("stp_ee_u", 0.15, 0.28, False),
    ("stp_ee_rec_ms", 200.0, 360.0, True),
    ("stp_ei_fac_ms", 40.0, 140.0, True),
    ("gaba_b_ratio", 0.002, 0.010, True),
    ("w_spread", 0.75, 1.25, False),
    ("nmda_ratio", 0.55, 1.05, False),
    ("adapt_exc_ns", 1.6, 2.5, False),
    ("tau_adapt_ms", 850.0, 1450.0, True),
    ("amp_uv", 62.0, 74.0, False),
    ("axon_reach_um", 15.0, 19.0, False),
)
ANCHORS = (
    ("a0_i1_fast", dict(long_exc_frac=0.25, long_exc_um=260.0, length_um=55.4, length_inh_um=90.0, stp_ee_u=0.15,
                        stp_ee_rec_ms=250.0, stp_ei_fac_ms=80.0, gaba_b_ratio=0.003, w_spread=0.803, nmda_ratio=0.634,
                        adapt_exc_ns=2.08, tau_adapt_ms=900.0, amp_uv=64.5, axon_reach_um=15.1)),
    ("a1_u22_f35", dict(long_exc_frac=0.35, long_exc_um=265.0, length_um=56.0, length_inh_um=95.0, stp_ee_u=0.22,
                        stp_ee_rec_ms=260.0, stp_ei_fac_ms=80.0, gaba_b_ratio=0.004, w_spread=1.00, nmda_ratio=0.70,
                        adapt_exc_ns=2.10, tau_adapt_ms=1050.0, amp_uv=68.0, axon_reach_um=17.0)),
    ("a2_u25_f40", dict(long_exc_frac=0.40, long_exc_um=280.0, length_um=55.0, length_inh_um=105.0, stp_ee_u=0.25,
                        stp_ee_rec_ms=240.0, stp_ei_fac_ms=70.0, gaba_b_ratio=0.003, w_spread=1.10, nmda_ratio=0.65,
                        adapt_exc_ns=2.20, tau_adapt_ms=1000.0, amp_uv=70.0, axon_reach_um=18.0)),
    ("a3_slow_f32", dict(long_exc_frac=0.32, long_exc_um=280.0, length_um=62.0, length_inh_um=100.0, stp_ee_u=0.20,
                         stp_ee_rec_ms=280.0, stp_ei_fac_ms=90.0, gaba_b_ratio=0.005, w_spread=0.95, nmda_ratio=0.85,
                         adapt_exc_ns=1.80, tau_adapt_ms=1300.0, amp_uv=66.0, axon_reach_um=17.0)),
)
CAL_17A = dict(warm_s=15.0, quiet_s=120.0, chunk_ms=1000.0, check_s=30.0, max_probes=5, bm_lo=1.2, bm_hi=3.8)
SMOKE_CAL = dict(warm_s=2.0, quiet_s=10.0, chunk_ms=500.0, check_s=5.0, max_probes=2, bm_lo=0.0, bm_hi=100.0)
PROTO_17A = S1.PROTO_1A | dict(map_stims=38, map_isi_ms=400.0, map_pc=400.0)
SMOKE_17A = S1.SMOKE_1A | dict(map_stims=4, map_isi_ms=200.0, map_pc=400.0)
NUDGE_CAP_H = 3.0
NUDGE_INIT = {"s07": (2.9676, 3.0423, 3.015), "s00": (2.1572, 2.2182, 2.185), "s03": (2.2810, 2.3455, 2.312)}
CAL_NUDGE = dict(warm_s=20.0, quiet_s=180.0, chunk_ms=1000.0, max_probes=3, bm_lo=1.2, bm_hi=3.8)
SMOKE_NUDGE = dict(warm_s=2.0, quiet_s=10.0, chunk_ms=500.0, max_probes=1, bm_lo=0.0, bm_hi=100.0)
NUDGE_RULE = dict(
    base="Stage 1.7B's exact 3 picked arms (s07, s00, s03 from stage17a.json), calibrating only w_ee_ns on wells=4 seed=0 "
         "using <=3 short 180 s quiet probes inside each arm's Stage 1.7A bracket into median 1.2-3.8 bursts/min",
    eval="exact unchanged Stage 1.7B validation on wells=4 seed=0: full 19-row card (native=True) + 10-min alternating-pulse "
         "plasticity (off-first eligibility gate, then fused mult_istdp_het, rev_istdp_het, trip_istdp_het_ih)",
    unlock=None,
    cap_h=NUDGE_CAP_H,
)
RULE = dict(
    pocket="two-scale intra-group excitatory wiring (long_exc_frac 0.22-0.45, long_exc_um 220-320, length_um 50-75), "
           "local inhibition (length_inh_um 75-125), fast 200 ms recovery (stp_ee_u 0.15-0.28, stp_ee_rec_ms 200-360, "
           "stp_ei_fac_ms 40-140, gaba_b_ratio 0.002-0.010), heavy-tailed weights (w_spread 0.75-1.25), moderate NMDA "
           "(0.55-1.05), slower adaptation (adapt_exc_ns 1.6-2.5, tau_adapt_ms 850-1450), amp_uv 62-74 (amp_min_uv 10), "
           "axon_reach_um 15-19, clusters=3, bridge=0.004",
    stage17a="12 arms (4 anchors + 8 scrambled Sobol) on wells=1 seed=0; each arm auto-calibrates w_ee_ns on <=5 short "
             "120 s quiet probes into 1.2-3.8 bursts/min, then runs 20 s warm, 600 s quiet, 38x8 staggered 400 pC map "
             "(400 ms ISI to avoid 200 ms burst-tail baseline bias), 24 all-8 sweep, 16 rested single 400 pC; 7 invariants "
             "+ responding penalty",
    stage17b="top 3 distinct arms (spacing>=0.15) on wells=4 seed=0: full 19-row card (native=True) + 10-min alternating-pulse "
             "plasticity check (off-first eligibility gate, then fused mult_istdp_het, rev_istdp_het, trip_istdp_het_ih)",
    unlock="at least 1 Stage 1.7B arm clears >=5 of 6 biophysical invariants (with tonic_e, pulses, local), has >=1 readable "
           "reply organoid with same>other on 400 pC replay, AND >=1 plasticity arm passes in >=2 eligible organoids (>=50% of eligible)",
    cap_h=BUDGET_H,
)


def params_of(u) -> dict:
    p = dict(BASE_FIXED)
    for x, (name, lo, hi, log) in zip(np.asarray(u, float), SPACE, strict=True):
        v = math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo))) if log else lo + x * (hi - lo)
        p[name] = round(float(v), 6)
    p["w_ee_ns"] = round(float(np.clip((0.705 / p["stp_ee_u"]) * (0.634 / p["nmda_ratio"]) ** 0.35, 1.8, 8.5)), 4)
    return p


def unit_of(p: dict) -> np.ndarray:
    vals = []
    for name, lo, hi, log in SPACE:
        v = min(max(float(p[name]), lo), hi)
        vals.append((math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) if log else (v - lo) / (hi - lo))
    return np.array(vals, float)


def configs_of(params: dict, wells: int, seed: int, model_override: dict | None = None) -> tuple:
    skip = ("amp_uv", "axon_reach_um", "stp_ee_u", "stp_ee_rec_ms", "stp_ei_u", "stp_ei_fac_ms")
    cult = {k: v for k, v in params.items() if k not in skip}
    cult["clusters"] = int(round(params["clusters"]))
    cult["stp_ee"] = (params["stp_ee_u"], params["stp_ee_rec_ms"], 0.0)
    cult["stp_ei"] = (params["stp_ei_u"], 200.0, params["stp_ei_fac_ms"])
    cult |= {"wells": wells, "seed": seed}
    if model_override:
        cult |= model_override
    mea = {"amp_uv": params["amp_uv"], "axon_reach_um": params["axon_reach_um"], "wells": wells, "seed": seed}
    return make_config_v2("fs_organoid_v2", **cult), make_mea_config("fs8_v2", **mea)


def arms_17a(n_sobol: int = 8, n_anchors: int = 4) -> list[dict]:
    arms = [{"name": n, "params": params_of(unit_of(BASE_FIXED | p))} for n, p in ANCHORS[:n_anchors]]
    if n_sobol > 0:
        u = qmc.Sobol(len(SPACE), scramble=True, seed=171).random(n_sobol)
        for i in range(n_sobol):
            arms.append({"name": f"s{i:02d}", "params": params_of(u[i])})
    return arms


def probe_bm(name: str, params: dict, w_ee: float, seed: int, cal: dict, model: dict, out: Path) -> dict:
    p = dict(params) | {"w_ee_ns": round(float(w_ee), 4)}
    g = Guard(f"cal:{name}:{w_ee:.2f}", out / "heartbeat")
    ccfg, mcfg = configs_of(p, wells=1, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg, keep_raster=False)
    for _ in range(int(round(cal["warm_s"] * 1000.0 / cal["chunk_ms"]))):
        dev.step(cal["chunk_ms"])
    tq, cq, counts, rej = S1.step_collect(dev, cal["quiet_s"], cal["chunk_ms"], g, f"cal_{name}", "cal",
                                          None if model else cal["check_s"], None if model else S15.REJECT)
    if rej is not None:
        return {"w_ee": round(float(w_ee), 4), "rejected": rej, "bm": None, "rate_hz": rej.get("rate_hz")}
    dist = S.pair_dist(BR.model_xy())
    q = TC.measures(tq, cq, cal["quiet_s"], dist)
    qe = dev.culture.firing_quantiles(counts, cal["quiet_s"])["exc"]
    return {"w_ee": round(float(w_ee), 4), "rejected": None, "bm": round(float(q["bursts_min"]), 3),
            "rate_hz": round(float(q["rate_hz"]), 3), "exc_med": round(float(qe["median"]), 3),
            "burst_ms": q.get("burst_ms"), "burst_hz": q.get("burst_hz")}


def calibrate_w_ee(name: str, params: dict, seed: int, cal: dict, model: dict, out: Path) -> tuple[float, list[dict]]:
    trace = []
    lo_w, hi_w = None, None
    w = float(params["w_ee_ns"])
    for _ in range(cal["max_probes"]):
        r = probe_bm(name, params, w, seed, cal, model, out)
        trace.append(r)
        if r["rejected"] is None and cal["bm_lo"] <= r["bm"] <= cal["bm_hi"]:
            return r["w_ee"], trace
        if r["rejected"] is None and r["bm"] < cal["bm_lo"]:
            lo_w = w
            w = math.sqrt(lo_w * hi_w) if hi_w is not None else min(w * 1.22, 16.0)
        else:
            hi_w = w
            w = math.sqrt(lo_w * hi_w) if lo_w is not None else max(w * 0.80, 1.2)
        if any(abs(w - prev["w_ee"]) / max(prev["w_ee"], 1e-6) < 0.01 for prev in trace):
            break
    ok = [r for r in trace if r["rejected"] is None]
    pos = [r for r in ok if r["bm"] > 0.0]
    pool = pos or ok or trace
    best = min(pool, key=lambda r: abs((r["bm"] if r["bm"] is not None else 50.0) - 2.2))
    return best["w_ee"], trace


def stem_17a(arm: dict, seed: int, cal: dict, pz: dict, model: dict) -> str:
    return job_key(f"s17a_{arm['name']}", {"params": arm["params"], "seed": seed, "cal": cal, "proto": pz, "model": model})


def eval_17a(job: tuple) -> dict:
    arm, seed, cal, pz, model, out = job
    name, base_params = arm["name"], arm["params"]
    stem = stem_17a(arm, seed, cal, pz, model)
    path = Path(out) / "jobs" / f"{stem}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    w_cal, trace = calibrate_w_ee(name, base_params, seed, cal, model, Path(out))
    params = dict(base_params) | {"w_ee_ns": round(float(w_cal), 4)}
    g = Guard(f"s17a:{name}", Path(out) / "heartbeat")
    ccfg, mcfg = configs_of(params, wells=1, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg, keep_raster=True)
    for _ in range(int(round(pz["warm_s"] * 1000.0 / pz["chunk_ms"]))):
        dev.step(pz["chunk_ms"])
    tq, cq, counts, rej = S1.step_collect(dev, pz["quiet_s"], pz["chunk_ms"], g, stem, "quiet",
                                          None if model else pz["check_s"], None if model else S15.REJECT)
    if rej is not None:
        res = {"name": name, "stem": stem, "params": params, "cal_trace": trace, "seed": seed,
               "rejected": rej, "wall_s": round(time.time() - t0, 1)}
        res["invariants"] = S16.invariants_16(res)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=1))
        return res
    quant = dev.culture.firing_quantiles(counts, pz["quiet_s"])
    dist = S.pair_dist(BR.model_xy())
    quiet = TC.measures(tq, cq, pz["quiet_s"], dist)
    lab = S.quiet_labels(tq / 1000.0, cq, pz["quiet_s"])
    map_ev = [([e], pz["map_pc"]) for _ in range(pz["map_stims"]) for e in MAP_ORDER]
    tm, cm, stm, em, _, _, _ = S1.deliver_v2(dev, map_ev, 2.0, pz["map_isi_ms"], pz["pulse_gap_ms"], pz["map_isi_ms"], g, stem, "map")
    G, SE = D.map_gains(tm, cm, stm, em, list(range(8)))
    quad = D.choose_quad(G, SE)
    G0 = G.copy()
    np.fill_diagonal(G0, 0.0)
    rep = S.replies(G, SE, np.ones(8, bool), S.pair_dist(S.FS_XY))
    same_g = [float(G[i, j]) for i in range(8) for j in range(8) if i != j and lab[i] >= 0 and lab[i] == lab[j]]
    oth_g = [float(G[i, j]) for i in range(8) for j in range(8) if i != j and lab[i] >= 0 and lab[j] >= 0 and lab[i] != lab[j]]
    mp = {"groups": int(len(np.unique(lab[lab >= 0]))), "quad": quad is not None, "max_g": round(float(G0.max()), 3),
          "responding": rep["responding"], "near": rep["near"],
          "same": round(float(np.mean(same_g)), 3) if same_g else None,
          "other": round(float(np.mean(oth_g)), 3) if oth_g else None}
    sweep_q = S1.sweep_order_1a(pz)
    sw_ev = [(list(range(8)), float(q)) for q in sweep_q]
    ts, cs, st_s, _, q_s, nb_s, dir_s = S1.deliver_v2(dev, sw_ev, pz["pause_s"], pz["gap_ms"], pz["pulse_gap_ms"],
                                                      pz["chunk_ms"], g, stem, "sweep")
    sg_ev = [([k % 8], float(pz["single_pc"])) for k in range(pz["single_n"])]
    t1, c1, st_1, _, q_1, nb_1, dir_1 = S1.deliver_v2(dev, sg_ev, pz["pause_s"], pz["gap_ms"], pz["pulse_gap_ms"],
                                                      pz["chunk_ms"], g, stem, "single")
    q_tup = (tq, cq, pz["quiet_s"])
    w8 = S.ignite_well(ts, cs, st_s, q_s, np.full(len(st_s), pz["gap_ms"]), q_tup, S.IGNITE["window_ms"])
    w1 = S.ignite_well(t1, c1, st_1, q_1, np.full(len(st_1), pz["gap_ms"]), q_tup, S.IGNITE["single_window_ms"])
    pulses = TC.well_pulses(w8, w1)
    nreply = {"all8": S1.summarize_nbins(nb_s, q_s), "single": S1.summarize_nbins(nb_1, q_1)}
    direct = {"all8": {str(int(q)): d[0] for q, d in dir_s}, "single_400": dir_1[0][1][0] if dir_1 else None}
    res = {"name": name, "stem": stem, "params": params, "cal_trace": trace, "seed": seed, "rejected": None,
           "quantiles": quant, "quiet": quiet, "map": mp, "pulses": pulses, "neuron_reply": nreply,
           "direct": direct, "wall_s": round(time.time() - t0, 1)}
    res["invariants"] = S16.invariants_16(res)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return res


def _safe_17a(job):
    try:
        return eval_17a(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def pick_top_17(rows: list[dict], k: int = 3, min_dist: float = 0.15) -> list[dict]:
    picked, us = [], []
    for r in S1.rank_rows(rows):
        if r.get("rejected"):
            continue
        u = unit_of(r["params"])
        if all(np.linalg.norm(u - v) >= min_dist for v in us):
            picked.append(r)
            us.append(u)
            if len(picked) == k:
                break
    return picked


def eval_17b_card(job: tuple) -> dict:
    arm, seed, pz, sweep, replay, model, out = job
    name, params = arm["name"], arm["params"]
    stem = job_key(f"s17b_card_{name}", {"params": params, "seed": seed, "proto": pz, "sweep": sweep,
                                         "replay_n": len(replay), "model": model})
    jobs_dir = Path(out) / "jobs"
    jpath, npz_p = jobs_dir / f"{stem}.json", jobs_dir / f"{stem}.npz"
    s_p, r_p = jobs_dir / f"{stem}.single.npz", jobs_dir / f"{stem}.replay.npz"
    if jpath.exists() and npz_p.exists() and s_p.exists() and r_p.exists():
        return json.loads(jpath.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"s17b_card:{name}", Path(out) / "heartbeat")
    ccfg, mcfg = configs_of(params, wells=4, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg, keep_raster=True)
    for _ in range(int(round(pz["warm_s"] * 1000.0 / pz["chunk_ms"]))):
        dev.step(pz["chunk_ms"])
    tq, cq, counts, _ = S1.step_collect(dev, pz["quiet_s"], pz["chunk_ms"], g, stem, "quiet")
    quant = dev.culture.firing_quantiles(counts, pz["quiet_s"])
    sw_ev = [(list(range(8)), float(q)) for q in sweep]
    ts, cs, st_s, _, q_s, nb_s, _ = S1.deliver_v2(dev, sw_ev, pz["pause_s"], pz["gap_ms"], pz["pulse_gap_ms"],
                                                  pz["chunk_ms"], g, stem, "sweep")
    sg_ev = [([k % 8], float(pz["single_pc"])) for k in range(pz["single_n"])]
    t1, c1, st_1, e_1, q_1, nb_1, _ = S1.deliver_v2(dev, sg_ev, pz["pause_s"], pz["gap_ms"], pz["pulse_gap_ms"],
                                                    pz["chunk_ms"], g, stem, "single")
    rp_pz = {"replay": replay, "replay_pause_s": pz["replay_pause_s"], "replay_tail_ms": pz["replay_tail_ms"],
             "pulse_gap_ms": pz["pulse_gap_ms"]}
    tr, cr, st_r, e_r, q_r, _, _ = S.run_replay(dev, rp_pz, None, g, stem)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_p, quiet_t_ms=tq, quiet_ch=cq, sweep_t_ms=ts, sweep_ch=cs,
                        sweep_start_ms=float(st_s[0]) if len(st_s) else 0.0, stim_ms=st_s, charges=q_s)
    np.savez_compressed(s_p, single_t_ms=t1, single_ch=c1, single_stim_ms=st_1, single_e=e_1, single_charges=q_1)
    np.savez_compressed(r_p, replay_t_ms=tr, replay_ch=cr, replay_stim_ms=st_r, replay_e=e_r, replay_q=q_r)
    nreply = {"all8": S1.summarize_nbins(nb_s, q_s), "single": S1.summarize_nbins(nb_1, q_1)}
    res = {"name": name, "stem": stem, "params": params, "seed": seed, "quantiles": quant, "neuron_reply": nreply,
           "wall_s": round(time.time() - t0, 1)}
    jpath.write_text(json.dumps(res, indent=1))
    return res


def _safe_17b_card(job):
    try:
        return eval_17b_card(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def eval_17b_plast(job: tuple) -> dict:
    arm, plast_name, plast_cfg, seed, pz, model, out = job
    name, params = arm["name"], arm["params"]
    stem = job_key(f"s17b_plast_{name}_{plast_name}", {"params": params, "plast": plast_cfg, "seed": seed, "proto": pz, "model": model})
    path = Path(out) / "jobs" / f"{stem}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"s17b_plast:{name}:{plast_name}", Path(out) / "heartbeat")
    ccfg, mcfg = configs_of(params, wells=4, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg)
    c = dev.culture
    for _ in range(int(round(pz["warm_s"] * 1000.0 / pz["chunk_ms"]))):
        dev.step(pz["chunk_ms"])
    _, cr, counts, _ = S1.step_collect(dev, pz["rest_s"], pz["chunk_ms"], g, stem, "rest")
    targets = (counts.float() / pz["rest_s"]).clamp_min(D.FLOOR_HZ)
    rest_hz = [float(np.bincount(cr[(cr >= 8 * w) & (cr < 8 * w + 8)] - 8 * w, minlength=8).mean() / pz["rest_s"]) for w in range(4)]
    map_ev = [([e], pz["charge_pc"]) for _ in range(pz["map_stims"]) for e in range(8)]
    tm, cm, stm, em, _, _, _ = S1.deliver_v2(dev, map_ev, 2.0, pz["map_isi_ms"], pz["pulse_gap_ms"], pz["map_isi_ms"], g, stem, "map")
    quads = []
    for w in range(4):
        chans = list(range(8 * w, 8 * w + 8))
        G, SE = D.map_gains(tm, cm, stm, em, chans)
        quads.append(D.choose_quad(G, SE))
    c.plasticity = S1.make_v2_rules(plast_cfg, c, targets)
    n_slots = int(round(pz["task_s"] * 1000.0 / pz["slot_ms"]))
    et, ec, st_t, st_k = [], [], [], []
    t_start = float(c.t_ms)
    runaway = False
    for i in range(n_slots):
        if clv.stop_requested():
            raise clv.Stopped(f"{stem} at task slot {i}/{n_slots}")
        k = i % 2
        chans = [8 * w + q["enc"][k] for w, q in enumerate(quads) if q is not None]
        if chans:
            st_t.append(float(c.t_ms))
            st_k.append(k)
            arr = np.array(chans * 2)
            n = len(chans)
            dev.stimulate(arr, np.r_[np.zeros(n), np.full(n, pz["pulse_gap_ms"])], np.full(2 * n, pz["charge_pc"] / S1.F.MAX_PC))
        at = float(c.t_ms)
        b = dev.step(pz["slot_ms"])
        et.append(at + b.times_ms)
        ec.append(b.channels.astype(np.int16))
        if g.due():
            g.check(bool(torch.isfinite(c.v).all()), "culture.v has NaN/Inf")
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
    st_t, st_k = np.array(st_t), np.array(st_k, int)
    mins = max(1, int(round(pz["task_s"] / pz["minute_s"])))
    wells = []
    for w, q in enumerate(quads):
        m = (CH >= 8 * w) & (CH < 8 * w + 8)
        dur = max((float(c.t_ms) - t_start) / 1000.0, 1e-6)
        task_hz = float(m.sum() / (8.0 * dur))
        ratio = task_hz / max(rest_hz[w], 0.05)
        rec = {"well": w, "quad": q, "rest_hz": round(rest_hz[w], 4), "task_hz": round(task_hz, 4), "rate_ratio": round(ratio, 3)}
        if q is not None and len(st_t):
            dec = [8 * w + d for d in q["dec"]]
            mg = D.minute_gains(T, CH, st_t, st_k, dec, t_start, pz["minute_s"] * 1000.0, mins)
            tail = np.nanmean(mg[-min(3, mins):], axis=0)
            rec |= {"own": [round(float(tail[0, 0]), 3), round(float(tail[1, 1]), 3)],
                    "cross": [round(float(abs(tail[0, 1])), 3), round(float(abs(tail[1, 0])), 3)]}
        wells.append(rec)
    res = {"name": name, "plast": plast_name, "stem": stem, "seed": seed, "runaway": runaway, "wells": wells,
           "wall_s": round(time.time() - t0, 1)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return res


def _safe_17b_plast(job):
    try:
        return eval_17b_plast(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def eval_nudge_cal(job: tuple) -> dict:
    arm, bounds, seed, cal, model, out = job
    name, base_params = arm["name"], arm["params"]
    lo_w, hi_w, w = [float(x) for x in bounds]
    stem = job_key(f"s17n_cal_{name}", {"params": base_params, "bounds": bounds, "seed": seed, "cal": cal, "model": model})
    path = Path(out) / "jobs" / f"{stem}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    dist = S.pair_dist(BR.model_xy())
    trace = []
    for _ in range(cal["max_probes"]):
        p = dict(base_params) | {"w_ee_ns": round(float(w), 4)}
        g = Guard(f"s17n:{name}:{w:.3f}", Path(out) / "heartbeat")
        ccfg, mcfg = configs_of(p, wells=4, seed=seed, model_override=model)
        dev = SimulatedBiocomputer(ccfg, mcfg, keep_raster=False)
        for _ in range(int(round(cal["warm_s"] * 1000.0 / cal["chunk_ms"]))):
            dev.step(cal["chunk_ms"])
        tq, cq, _, _ = S1.step_collect(dev, cal["quiet_s"], cal["chunk_ms"], g, stem, "cal4w")
        bms, rts, grps = [], [], []
        for wi in range(4):
            m = (cq >= 8 * wi) & (cq < 8 * wi + 8)
            qt = TC.measures(tq[m], cq[m] - 8 * wi, cal["quiet_s"], dist)
            lab = S.quiet_labels(tq[m] / 1000.0, cq[m] - 8 * wi, cal["quiet_s"])
            bms.append(float(qt["bursts_min"]))
            rts.append(float(qt["rate_hz"]))
            grps.append(int(len(np.unique(lab[lab >= 0]))))
        med_bm = float(np.median(bms))
        rec = {"w_ee": round(float(w), 4), "med_bm": round(med_bm, 3), "med_rt": round(float(np.median(rts)), 3),
               "bms": [round(x, 2) for x in bms], "grps": grps, "n_grp2": sum(x >= 2 for x in grps)}
        trace.append(rec)
        if cal["bm_lo"] <= med_bm <= cal["bm_hi"]:
            break
        if med_bm < cal["bm_lo"]:
            lo_w = w
            w = 0.5 * (lo_w + hi_w) if hi_w > lo_w else w * 1.02
        else:
            hi_w = w
            w = 0.5 * (lo_w + hi_w) if hi_w > lo_w else w * 0.98
    best = min(trace, key=lambda r: (0 if cal["bm_lo"] <= r["med_bm"] <= cal["bm_hi"] else 1, -r["n_grp2"], abs(r["med_bm"] - 2.2)))
    res = {"name": f"{name}_n", "parent": name, "stem": stem, "params": dict(base_params) | {"w_ee_ns": best["w_ee"]},
           "cal_trace": trace, "wall_s": round(time.time() - t0, 1)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return res


def _safe_nudge_cal(job):
    try:
        return eval_nudge_cal(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def run_17b_block(top: list[dict], out: Path, w_1b: int, smoke: bool, score_only: bool, model: dict,
                  track_budget: bool = True, cap_h: float | None = None, spent_h: float = 0.0) -> dict:
    p1b_c = dict(S1.SMOKE_1B_CARD) if smoke else dict(S1.PROTO_1B_CARD)
    p1b_p = dict(S1.SMOKE_1B_PLAST) if smoke else dict(S1.PROTO_1B_PLAST)
    sweep = [80, 160, 300, 450] if smoke else S.real_sweep(p1b_c["per_charge"])
    replay = S.real_replay(RG.SMOKE_REPLAY["blocks"], RG.SMOKE_REPLAY["cap"]) if smoke else S.real_replay(RG.REPLAY["blocks"], RG.REPLAY["cap"])
    c_jobs = [(r, 0, p1b_c, sweep, replay, model, out) for r in top]
    c_rows = [] if score_only else S1.run_pool(_safe_17b_card, c_jobs, w_1b)
    if score_only:
        for r in top:
            st = job_key(f"s17b_card_{r['name']}", {"params": r["params"], "seed": 0, "proto": p1b_c, "sweep": sweep,
                                                    "replay_n": len(replay), "model": model})
            if (out / "jobs" / f"{st}.json").exists():
                c_rows.append(json.loads((out / "jobs" / f"{st}.json").read_text()))
    by_c = {r["name"]: r for r in c_rows}
    c_rows = [by_c[r["name"]] for r in top if r["name"] in by_c]
    bands = ({r["feature"]: r["real"] for r in json.loads((TC.OUT / "card.json").read_text())["features"] if r.get("real")}
             if (TC.OUT / "card.json").exists() else TC.real_side()[0])
    cards = {}
    for cr in c_rows:
        st = cr["stem"]
        p = out / "jobs" / f"{st}.npz"
        card = TC.model_card([p], [p.with_name(f"{st}.single.npz")], p1b_c["quiet_s"],
                             (p1b_c["gap_ms"], p1b_c["gap_ms"]), bands,
                             replays=[p.with_name(f"{st}.replay.npz")], native=True,
                             tail_ms=p1b_c["replay_tail_ms"]) | {"quantiles": cr["quantiles"],
                                                                 "neuron_reply": cr["neuron_reply"]}
        card["invariants"] = S1.card_invariants(card)
        card["reply_ok"] = S15.reply_ok_card(card)
        cards[cr["name"]] = card
    off_jobs = [(r, "off", S1.PLAST_ARMS["off"], 0, p1b_p, model, out) for r in top]
    off_rows = [] if score_only else S1.run_pool(_safe_17b_plast, off_jobs, w_1b)
    if score_only:
        for r in top:
            st = job_key(f"s17b_plast_{r['name']}_off", {"params": r["params"], "plast": S1.PLAST_ARMS["off"], "seed": 0,
                                                         "proto": p1b_p, "model": model})
            if (out / "jobs" / f"{st}.json").exists():
                off_rows.append(json.loads((out / "jobs" / f"{st}.json").read_text()))
    off_by = {r["name"]: r for r in off_rows}
    elig_top = [r for r in top if r["name"] in off_by
                and (smoke or S1.score_plast(off_by[r["name"]], off_by[r["name"]])["eligible"] >= 2)]
    act_rows = []
    if score_only:
        for r in top:
            for pn, pc in S1.PLAST_ARMS.items():
                if pn == "off":
                    continue
                st = job_key(f"s17b_plast_{r['name']}_{pn}", {"params": r["params"], "plast": pc, "seed": 0, "proto": p1b_p, "model": model})
                if (out / "jobs" / f"{st}.json").exists():
                    act_rows.append(json.loads((out / "jobs" / f"{st}.json").read_text()))
    elif cap_h is None:
        act_jobs = [(r, pn, pc, 0, p1b_p, model, out) for r in elig_top for pn, pc in S1.PLAST_ARMS.items() if pn != "off"]
        act_rows = S1.run_pool(_safe_17b_plast, act_jobs, w_1b)
    else:
        ordered = sorted(elig_top, key=lambda r: (
            cards[r["name"]]["invariants"]["core_ok"], cards[r["name"]]["reply_ok"],
            cards[r["name"]]["invariants"]["passed"],
            S1.score_plast(off_by[r["name"]], off_by[r["name"]])["eligible"]), reverse=True)
        for r in ordered:
            cur_h = spent_h + sum(float(x.get("wall_s", 0.0)) for x in c_rows + off_rows + act_rows) / 3600.0
            if cur_h >= cap_h:
                break
            act_jobs = [(r, pn, pc, 0, p1b_p, model, out) for pn, pc in S1.PLAST_ARMS.items() if pn != "off"]
            act_rows.extend(S1.run_pool(_safe_17b_plast, act_jobs, w_1b))
    p_rows = off_rows + act_rows
    phase_b_h = sum(float(r.get("wall_s", 0.0)) for r in c_rows + p_rows) / 3600.0
    used_h = S1.add_budget(out, c_rows + p_rows) if track_budget else round(spent_h + phase_b_h, 3)
    by_np = {(r["name"], r["plast"]): r for r in p_rows}
    plast_scores = {}
    for r in top:
        n = r["name"]
        if (n, "off") in by_np:
            off_r = by_np[(n, "off")]
            plast_scores[n] = {"off_eligible": S1.score_plast(off_r, off_r)["eligible"],
                               "off_quads": sum(w["quad"] is not None for w in off_r["wells"])} | {
                pn: S1.score_plast(off_r, by_np[(n, pn)]) for pn in S1.PLAST_ARMS if pn != "off" and (n, pn) in by_np}
    unlock_arms = [n for n in cards if cards[n]["invariants"]["core_ok"] and cards[n]["reply_ok"]
                   and any(isinstance(s, dict) and s.get("ok") for s in (plast_scores.get(n) or {}).values())]
    return {"picked": [r["name"] for r in top], "gpu_h": round(phase_b_h, 3), "used_h": round(used_h, 3),
            "cards": cards, "plasticity": plast_scores, "unlock": {"pass": bool(unlock_arms), "arms": unlock_arms},
            "sweep_sha256": hashlib.sha256(json.dumps(sweep).encode()).hexdigest()[:16]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/stage17_v2")
    ap.add_argument("--phase", choices=("17a", "17b", "all", "nudge"), default="all")
    ap.add_argument("--workers", type=int, default=3)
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
    if a.phase == "nudge":
        cal_n = dict(SMOKE_NUDGE) if a.smoke else dict(CAL_NUDGE)
        if a.smoke:
            base_arms = arms_17a(n_sobol=0, n_anchors=1)
            b_list = [(base_arms[0], (4.5, 4.9, 4.7))]
        else:
            src = json.loads((Path(a.out) / "stage17a.json").read_text())["rows"]
            by_s = {r["name"]: r for r in src}
            b_list = [(by_s[nm], NUDGE_INIT[nm]) for nm in ("s07", "s00", "s03")]
        cal_jobs = [(arm, bnd, 0, cal_n, model, out) for arm, bnd in b_list]
        if a.score_only:
            nudged = []
            for arm, bnd in b_list:
                st = job_key(f"s17n_cal_{arm['name']}", {"params": arm["params"], "bounds": bnd, "seed": 0, "cal": cal_n, "model": model})
                if (out / "jobs" / f"{st}.json").exists():
                    nudged.append(json.loads((out / "jobs" / f"{st}.json").read_text()))
        else:
            nudged = S1.run_pool(_safe_nudge_cal, cal_jobs, min(a.workers, 2))
        by_n = {r["parent"]: r for r in nudged}
        nudged = [by_n[arm["name"]] for arm, _ in b_list if arm["name"] in by_n]
        cal_h = sum(float(r.get("wall_s", 0.0)) for r in nudged) / 3600.0
        blk = run_17b_block(nudged, out, min(a.workers, 2), a.smoke, a.score_only, model,
                            track_budget=False, cap_h=NUDGE_CAP_H, spent_h=cal_h)
        n_rule = NUDGE_RULE | {"unlock": RULE["unlock"]}
        res_n = {"rule": n_rule, "picked": blk["picked"], "cal_gpu_h": round(cal_h, 3), "gpu_h": round(cal_h + blk["gpu_h"], 3),
                 "calibration": {r["name"]: {"w_ee_ns": r["params"]["w_ee_ns"], "cal_trace": r["cal_trace"]} for r in nudged},
                 "cards": blk["cards"], "plasticity": blk["plasticity"], "unlock": blk["unlock"],
                 "sweep_sha256": blk["sweep_sha256"]}
        (out / "stage17b_nudge.json").write_text(json.dumps(res_n, indent=1, default=str))
        print(json.dumps({"phase": "nudge", "picked": res_n["picked"], "w_ee": {k: v["w_ee_ns"] for k, v in res_n["calibration"].items()},
                          "gpu_h": res_n["gpu_h"], "card_inside": {k: v["verdict"]["inside"] for k, v in blk["cards"].items()},
                          "card_inv": {k: v["invariants"]["passed"] for k, v in blk["cards"].items()},
                          "reply_ok": {k: v["reply_ok"] for k, v in blk["cards"].items()},
                          "plast_ok": {k: [pn for pn, s in v.items() if isinstance(s, dict) and s.get("ok")] for k, v in blk["plasticity"].items()},
                          "unlock": res_n["unlock"]}), flush=True)
        return
    cal = dict(SMOKE_CAL) if a.smoke else dict(CAL_17A)
    p17a = dict(SMOKE_17A) if a.smoke else dict(PROTO_17A)
    arms = arms_17a(n_sobol=1 if a.smoke else 8, n_anchors=1 if a.smoke else 4)
    jobs_a = [(arm, 0, cal, p17a, model, out) for arm in arms]
    if a.score_only:
        rows_a = [json.loads(p.read_text()) for arm in arms
                  if (p := out / "jobs" / f"{stem_17a(arm, 0, cal, p17a, model)}.json").exists()]
    else:
        rows_a = S1.run_pool(_safe_17a, jobs_a, a.workers)
    by_a = {r["name"]: r for r in rows_a}
    rows_a = [by_a[arm["name"]] for arm in arms if arm["name"] in by_a]
    used_h = S1.add_budget(out, rows_a)
    phase_h = sum(float(r.get("wall_s", 0.0)) for r in rows_a) / 3600.0
    ranked = S1.rank_rows(rows_a)
    s17a = {"rule": RULE, "cal": cal, "proto": p17a, "arms": len(rows_a),
            "rejected": sum(bool(r.get("rejected")) for r in rows_a),
            "quads": sum(bool((r.get("map") or {}).get("quad")) for r in rows_a),
            "gpu_h": round(phase_h, 3),
            "top10": [{"name": r["name"], "invariants": r["invariants"], "quantiles": r.get("quantiles"),
                       "quiet": r.get("quiet"), "map": r.get("map"), "pulses": r.get("pulses"),
                       "neuron_reply": r.get("neuron_reply"), "params": r["params"]} for r in ranked[:10]],
            "rows": rows_a}
    (out / "stage17a.json").write_text(json.dumps(s17a, indent=1, default=str))
    print(json.dumps({"phase": "17a", "arms": len(rows_a), "rejected": s17a["rejected"], "quads": s17a["quads"],
                      "best": [(r["name"], r["invariants"]["passed"], r["invariants"]["penalty"]) for r in ranked[:5]],
                      "gpu_h": round(used_h, 3)}), flush=True)
    if a.phase in ("17b", "all") and (a.score_only or S1.add_budget(out, []) < BUDGET_H):
        top = pick_top_17(rows_a, 1 if a.smoke else 3, 0.15)
        if not top:
            print(json.dumps({"phase": "17b", "status": "no non-rejected arms"}), flush=True)
            return
        blk = run_17b_block(top, out, min(a.workers, 2), a.smoke, a.score_only, model)
        res_17b = {"rule": RULE, "picked": blk["picked"], "gpu_h": blk["gpu_h"],
                   "total_gpu_h": round(phase_h + blk["gpu_h"], 3), "cards": blk["cards"],
                   "plasticity": blk["plasticity"], "unlock": blk["unlock"],
                   "sweep_sha256": blk["sweep_sha256"]}
        (out / "stage17b.json").write_text(json.dumps(res_17b, indent=1, default=str))
        print(json.dumps({"phase": "17b", "picked": res_17b["picked"], "gpu_h": blk["used_h"],
                          "card_inside": {k: v["verdict"]["inside"] for k, v in blk["cards"].items()},
                          "card_inv": {k: v["invariants"]["passed"] for k, v in blk["cards"].items()},
                          "reply_ok": {k: v["reply_ok"] for k, v in blk["cards"].items()},
                          "plast_ok": {k: [pn for pn, s in v.items() if isinstance(s, dict) and s.get("ok")] for k, v in blk["plasticity"].items()},
                          "unlock": res_17b["unlock"]}), flush=True)


if __name__ == "__main__":
    main()
