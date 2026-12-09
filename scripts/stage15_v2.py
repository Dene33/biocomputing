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
import structure_organoid as S  # noqa: E402
import twin_card as TC  # noqa: E402

from biocompute.culture.organoid_v2 import make_config_v2  # noqa: E402
from biocompute.device import SimulatedBiocomputer  # noqa: E402
from biocompute.mea.electrodes import make_mea_config  # noqa: E402
from biocompute.runguard import Guard, job_key  # noqa: E402

BUDGET_H = 4.5
SPACE = (
    ("rho_ei", 0.118, 0.152, False),
    ("w_ei_ns", 2.0, 5.5, True),
    ("w_ie_ns", 5.0, 11.5, True),
    ("stp_ee_u", 0.11, 0.22, False),
    ("stp_ee_rec_ms", 400.0, 1100.0, True),
    ("stp_ei_u", 0.10, 0.30, False),
    ("nmda_ratio", 1.0, 1.5, False),
    ("gaba_b_ratio", 0.010, 0.025, True),
    ("adapt_exc_ns", 1.8, 3.5, False),
    ("adapt_inh_ns", 0.5, 2.0, False),
    ("refractory_exc_ms", 4.5, 9.0, False),
    ("refractory_inh_ms", 2.0, 5.0, False),
    ("v_reset_exc_mv", -65.0, -58.0, False),
    ("tonic_exc", 0.50, 0.60, False),
    ("tonic_inh", 0.42, 0.50, False),
    ("tonic_spread", 0.30, 0.44, False),
    ("amp_uv", 55.0, 82.0, True),
    ("axon_reach_um", 10.0, 17.0, False),
    ("bridge", 0.002, 0.006, True),
)
FIXED = dict(clusters=3, noise_mv=3.0, length_um=130.0, length_inh_um=150.0, family="rosette")
ANCHORS = (
    ("a0_s0_loc", dict(rho_ei=0.137, w_ei_ns=2.2, w_ie_ns=5.5, stp_ee_u=0.11, stp_ee_rec_ms=700.0, stp_ei_u=0.15,
                       nmda_ratio=1.20, gaba_b_ratio=0.012, adapt_exc_ns=2.0, adapt_inh_ns=1.0, refractory_exc_ms=6.0,
                       refractory_inh_ms=3.5, v_reset_exc_mv=-60.0, tonic_exc=0.55, tonic_inh=0.45, tonic_spread=0.34,
                       amp_uv=72.0, axon_reach_um=13.5, bridge=0.003)),
    ("a1_q3_mid", dict(rho_ei=0.132, w_ei_ns=4.5, w_ie_ns=9.5, stp_ee_u=0.18, stp_ee_rec_ms=600.0, stp_ei_u=0.25,
                       nmda_ratio=1.25, gaba_b_ratio=0.018, adapt_exc_ns=3.0, adapt_inh_ns=1.5, refractory_exc_ms=8.0,
                       refractory_inh_ms=4.5, v_reset_exc_mv=-60.0, tonic_exc=0.57, tonic_inh=0.45, tonic_spread=0.36,
                       amp_uv=75.0, axon_reach_um=14.0, bridge=0.004)),
    ("a2_x2_cap", dict(rho_ei=0.130, w_ei_ns=2.3, w_ie_ns=5.8, stp_ee_u=0.14, stp_ee_rec_ms=600.0, stp_ei_u=0.18,
                       nmda_ratio=1.25, gaba_b_ratio=0.014, adapt_exc_ns=2.2, adapt_inh_ns=1.5, refractory_exc_ms=8.5,
                       refractory_inh_ms=4.5, v_reset_exc_mv=-63.5, tonic_exc=0.52, tonic_inh=0.45, tonic_spread=0.40,
                       amp_uv=68.0, axon_reach_um=14.0, bridge=0.003)),
    ("a3_q4_mid", dict(rho_ei=0.134, w_ei_ns=5.2, w_ie_ns=10.8, stp_ee_u=0.20, stp_ee_rec_ms=550.0, stp_ei_u=0.25,
                       nmda_ratio=1.25, gaba_b_ratio=0.018, adapt_exc_ns=3.2, adapt_inh_ns=1.5, refractory_exc_ms=8.0,
                       refractory_inh_ms=4.5, v_reset_exc_mv=-61.5, tonic_exc=0.58, tonic_inh=0.45, tonic_spread=0.36,
                       amp_uv=75.0, axon_reach_um=13.5, bridge=0.004)),
)
PROTO_15A = S1.PROTO_1A | dict(map_stims=20, map_isi_ms=200.0, map_pc=400.0)
SMOKE_15A = S1.SMOKE_1A | dict(map_stims=4, map_isi_ms=200.0, map_pc=400.0)
REJECT = dict(rate_hi=20.0, exc_hi=10.0, rate_lo=0.05, exc_lo=0.01)
REPLY_INV = dict(same_min=0.40, other_max=0.16, max_g_min=1.0)
RULE = dict(
    fixes="electrodes.py amp_min_uv=10.0 on fs8_v2 (removes far-field unipolar DC pileup); fused Triton STDP + Heterosynaptic "
          "bit-exact kernels (3.4-3.7x faster plasticity); search refr_exc<10 ms, v_reset_exc, refr_inh, adapt_inh, stp_ei_u, "
          "axon_reach 10-17 um, and dimensionless E/I ratio rho_ei=w_ee*u_ee/sqrt(w_ei*w_ie)",
    stage15a="28 rosette arms (4 anchors + 24 scrambled Sobol) on wells=1 seed=0; 20 s warm, 600 s quiet (60 s reject), "
             "20x8 mapping probe at 400 pC (200 ms ISI), 24 all-8 pulses, 16 rested single 400 pC pulses; 7 invariants (Stage 1's 6 + replies)",
    stage15b="top 3 distinct arms (spacing>=0.15) on wells=4 seed=0: full 19-row card (native=True) + 10-min alternating-pulse "
             "plasticity check (off-first eligibility gate, then mult_istdp_het, rev_istdp_het, trip_istdp_het_ih)",
    unlock="at least 1 Stage 1.5B arm clears >=5 of 6 biophysical invariants (with tonic_e, pulses, local), has >=1 readable "
           "reply organoid with same>other on 400 pC replay, AND >=1 plasticity arm passes in >=2 eligible organoids (>=50% of eligible)",
    cap_h=BUDGET_H,
)


def params_of(u) -> dict:
    p = dict(FIXED)
    for x, (name, lo, hi, log) in zip(np.asarray(u, float), SPACE, strict=True):
        v = math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo))) if log else lo + x * (hi - lo)
        p[name] = round(float(v), 6)
    p["w_ee_ns"] = round(float(np.clip(p["rho_ei"] * math.sqrt(p["w_ei_ns"] * p["w_ie_ns"]) / p["stp_ee_u"], 1.5, 8.0)), 6)
    return p


def unit_of(p: dict) -> np.ndarray:
    vals = []
    for name, lo, hi, log in SPACE:
        v = min(max(float(p[name]), lo), hi)
        vals.append((math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) if log else (v - lo) / (hi - lo))
    return np.array(vals, float)


def configs_of(params: dict, wells: int, seed: int, model_override: dict | None = None) -> tuple:
    skip = ("amp_uv", "axon_reach_um", "stp_ee_u", "stp_ee_rec_ms", "stp_ei_u", "rho_ei", "family")
    cult = {k: v for k, v in params.items() if k not in skip}
    cult["stp_ee"] = (params["stp_ee_u"], params["stp_ee_rec_ms"], 0.0)
    cult["stp_ei"] = (params["stp_ei_u"], 200.0, 400.0)
    cult |= {"wells": wells, "seed": seed}
    if model_override:
        cult |= model_override
    mea = {"amp_uv": params["amp_uv"], "axon_reach_um": params["axon_reach_um"], "wells": wells, "seed": seed}
    return make_config_v2("fs_organoid_v2", **cult), make_mea_config("fs8_v2", **mea)


def arms_15a(n_sobol: int = 24, n_anchors: int = 4) -> list[dict]:
    arms = [{"name": n, "params": params_of(unit_of(FIXED | p))} for n, p in ANCHORS[:n_anchors]]
    u = qmc.Sobol(len(SPACE), scramble=True, seed=151).random(n_sobol)
    for i in range(n_sobol):
        arms.append({"name": f"s{i:02d}", "params": params_of(u[i])})
    return arms


def invariants_15(row: dict) -> dict:
    iv = S1.invariants_of(row)
    if row.get("rejected"):
        iv["of"] = 7
        iv["checks"]["replies"] = False
        return iv
    mp = row.get("map") or {}
    same, oth, mg, qd = mp.get("same"), mp.get("other"), mp.get("max_g"), bool(mp.get("quad"))
    rep_ok = bool(same is not None and same >= REPLY_INV["same_min"]
                  and (oth is None or oth <= REPLY_INV["other_max"])
                  and (qd or (mg is not None and mg >= REPLY_INV["max_g_min"])))
    pen = iv["penalty"]
    pen += 2.0 if same is None else max(0.0, (REPLY_INV["same_min"] - same) / 0.5)
    pen += 0.0 if oth is None else max(0.0, (oth - REPLY_INV["other_max"]) / 0.2)
    pen += 0.0 if qd else (1.0 if mg is None else max(0.0, (REPLY_INV["max_g_min"] - mg) / 1.0) + 0.25)
    iv["checks"]["replies"] = rep_ok
    iv["passed"] = int(sum(iv["checks"].values()))
    iv["of"] = 7
    iv["penalty"] = round(float(pen), 4)
    return iv


def stem_15a(arm: dict, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"s15a_{arm['name']}", {"params": arm["params"], "seed": seed, "proto": pz, "model": model})


def eval_15a(job: tuple) -> dict:
    arm, seed, pz, model, out = job
    name, params = arm["name"], arm["params"]
    stem = stem_15a(arm, seed, pz, model)
    path = Path(out) / "jobs" / f"{stem}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"s15a:{name}", Path(out) / "heartbeat")
    ccfg, mcfg = configs_of(params, wells=1, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg, keep_raster=True)
    for _ in range(int(round(pz["warm_s"] * 1000.0 / pz["chunk_ms"]))):
        dev.step(pz["chunk_ms"])
    tq, cq, counts, rej = S1.step_collect(dev, pz["quiet_s"], pz["chunk_ms"], g, stem, "quiet",
                                          None if model else pz["check_s"], None if model else REJECT)
    if rej is not None:
        res = {"name": name, "stem": stem, "params": params, "seed": seed, "rejected": rej, "wall_s": round(time.time() - t0, 1)}
        res["invariants"] = invariants_15(res)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=1))
        return res
    quant = dev.culture.firing_quantiles(counts, pz["quiet_s"])
    dist = S.pair_dist(BR.model_xy())
    quiet = TC.measures(tq, cq, pz["quiet_s"], dist)
    lab = S.quiet_labels(tq / 1000.0, cq, pz["quiet_s"])
    map_ev = [([e], pz["map_pc"]) for _ in range(pz["map_stims"]) for e in range(8)]
    tm, cm, stm, em, _, _, _ = S1.deliver_v2(dev, map_ev, 2.0, pz["map_isi_ms"], pz["pulse_gap_ms"], pz["map_isi_ms"], g, stem, "map")
    G, SE = D.map_gains(tm, cm, stm, em, list(range(8)))
    quad = D.choose_quad(G, SE)
    G0 = G.copy()
    np.fill_diagonal(G0, 0.0)
    same_g = [float(G[i, j]) for i in range(8) for j in range(8) if i != j and lab[i] >= 0 and lab[i] == lab[j]]
    oth_g = [float(G[i, j]) for i in range(8) for j in range(8) if i != j and lab[i] >= 0 and lab[j] >= 0 and lab[i] != lab[j]]
    mp = {"groups": int(len(np.unique(lab[lab >= 0]))), "quad": quad is not None, "max_g": round(float(G0.max()), 3),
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
    res = {"name": name, "stem": stem, "params": params, "seed": seed, "rejected": None, "quantiles": quant, "quiet": quiet,
           "map": mp, "pulses": pulses, "neuron_reply": nreply, "direct": direct, "wall_s": round(time.time() - t0, 1)}
    res["invariants"] = invariants_15(res)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return res


def _safe_15a(job):
    try:
        return eval_15a(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def pick_top_15(rows: list[dict], k: int = 3, min_dist: float = 0.15) -> list[dict]:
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


def eval_15b_card(job: tuple) -> dict:
    arm, seed, pz, sweep, replay, model, out = job
    name, params = arm["name"], arm["params"]
    stem = job_key(f"s15b_card_{name}", {"params": params, "seed": seed, "proto": pz, "sweep": sweep,
                                         "replay_n": len(replay), "model": model})
    jobs_dir = Path(out) / "jobs"
    jpath, npz_p = jobs_dir / f"{stem}.json", jobs_dir / f"{stem}.npz"
    s_p, r_p = jobs_dir / f"{stem}.single.npz", jobs_dir / f"{stem}.replay.npz"
    if jpath.exists() and npz_p.exists() and s_p.exists() and r_p.exists():
        return json.loads(jpath.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"s15b_card:{name}", Path(out) / "heartbeat")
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


def _safe_15b_card(job):
    try:
        return eval_15b_card(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def eval_15b_plast(job: tuple) -> dict:
    arm, plast_name, plast_cfg, seed, pz, model, out = job
    name, params = arm["name"], arm["params"]
    stem = job_key(f"s15b_plast_{name}_{plast_name}", {"params": params, "plast": plast_cfg, "seed": seed, "proto": pz, "model": model})
    path = Path(out) / "jobs" / f"{stem}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"s15b_plast:{name}:{plast_name}", Path(out) / "heartbeat")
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


def _safe_15b_plast(job):
    try:
        return eval_15b_plast(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def reply_ok_card(card: dict) -> bool:
    sc = card.get("score") or {}
    sf, ss = (sc.get("same_fast") or {}).get("value"), (sc.get("same_slow") or {}).get("value")
    of, os_ = (sc.get("other_fast") or {}).get("value"), (sc.get("other_slow") or {}).get("value")
    return bool((sf is not None and (of is None or sf > of) and sf > 0.0)
                or (ss is not None and (os_ is None or ss > os_) and ss > 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/stage15_v2")
    ap.add_argument("--phase", choices=("15a", "15b", "all"), default="all")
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
    p15a = dict(SMOKE_15A) if a.smoke else dict(PROTO_15A)
    arms = arms_15a(n_sobol=1 if a.smoke else 24, n_anchors=1 if a.smoke else 4)
    jobs_a = [(arm, 0, p15a, model, out) for arm in arms]
    if a.score_only:
        rows_a = [json.loads(p.read_text()) for arm in arms
                  if (p := out / "jobs" / f"{stem_15a(arm, 0, p15a, model)}.json").exists()]
    else:
        rows_a = S1.run_pool(_safe_15a, jobs_a, a.workers)
    by_a = {r["name"]: r for r in rows_a}
    rows_a = [by_a[arm["name"]] for arm in arms if arm["name"] in by_a]
    used_h = S1.add_budget(out, rows_a)
    phase_h = sum(float(r.get("wall_s", 0.0)) for r in rows_a) / 3600.0
    ranked = S1.rank_rows(rows_a)
    s15a = {"rule": RULE, "proto": p15a, "arms": len(rows_a), "rejected": sum(bool(r.get("rejected")) for r in rows_a),
            "quads": sum(bool((r.get("map") or {}).get("quad")) for r in rows_a), "gpu_h": round(phase_h, 3),
            "top10": [{"name": r["name"], "invariants": r["invariants"], "quantiles": r.get("quantiles"),
                       "quiet": r.get("quiet"), "map": r.get("map"), "pulses": r.get("pulses"),
                       "neuron_reply": r.get("neuron_reply"), "params": r["params"]} for r in ranked[:10]],
            "rows": rows_a}
    (out / "stage15a.json").write_text(json.dumps(s15a, indent=1, default=str))
    print(json.dumps({"phase": "15a", "arms": len(rows_a), "rejected": s15a["rejected"], "quads": s15a["quads"],
                      "best": [(r["name"], r["invariants"]["passed"], r["invariants"]["penalty"]) for r in ranked[:5]],
                      "gpu_h": round(used_h, 3)}), flush=True)
    if a.phase in ("15b", "all") and S1.add_budget(out, []) < BUDGET_H:
        top = pick_top_15(rows_a, 1 if a.smoke else 3, 0.15)
        if not top:
            print(json.dumps({"phase": "15b", "status": "no non-rejected arms"}), flush=True)
            return
        p1b_c = dict(S1.SMOKE_1B_CARD) if a.smoke else dict(S1.PROTO_1B_CARD)
        p1b_p = dict(S1.SMOKE_1B_PLAST) if a.smoke else dict(S1.PROTO_1B_PLAST)
        sweep = [80, 160, 300, 450] if a.smoke else S.real_sweep(p1b_c["per_charge"])
        replay = S.real_replay(RG.SMOKE_REPLAY["blocks"], RG.SMOKE_REPLAY["cap"]) if a.smoke else S.real_replay(RG.REPLAY["blocks"], RG.REPLAY["cap"])
        w_1b = min(a.workers, 2)
        c_jobs = [(r, 0, p1b_c, sweep, replay, model, out) for r in top]
        c_rows = [] if a.score_only else S1.run_pool(_safe_15b_card, c_jobs, w_1b)
        if a.score_only:
            for r in top:
                st = job_key(f"s15b_card_{r['name']}", {"params": r["params"], "seed": 0, "proto": p1b_c, "sweep": sweep,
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
            card["reply_ok"] = reply_ok_card(card)
            cards[cr["name"]] = card
        off_jobs = [(r, "off", S1.PLAST_ARMS["off"], 0, p1b_p, model, out) for r in top]
        off_rows = [] if a.score_only else S1.run_pool(_safe_15b_plast, off_jobs, w_1b)
        if a.score_only:
            for r in top:
                st = job_key(f"s15b_plast_{r['name']}_off", {"params": r["params"], "plast": S1.PLAST_ARMS["off"], "seed": 0,
                                                             "proto": p1b_p, "model": model})
                if (out / "jobs" / f"{st}.json").exists():
                    off_rows.append(json.loads((out / "jobs" / f"{st}.json").read_text()))
        off_by = {r["name"]: r for r in off_rows}
        elig_top = [r for r in top if r["name"] in off_by
                    and (a.smoke or S1.score_plast(off_by[r["name"]], off_by[r["name"]])["eligible"] >= 2)]
        act_jobs = [(r, pn, pc, 0, p1b_p, model, out) for r in elig_top for pn, pc in S1.PLAST_ARMS.items() if pn != "off"]
        act_rows = [] if a.score_only else S1.run_pool(_safe_15b_plast, act_jobs, w_1b)
        if a.score_only:
            for r in top:
                for pn, pc in S1.PLAST_ARMS.items():
                    if pn == "off":
                        continue
                    st = job_key(f"s15b_plast_{r['name']}_{pn}", {"params": r["params"], "plast": pc, "seed": 0, "proto": p1b_p, "model": model})
                    if (out / "jobs" / f"{st}.json").exists():
                        act_rows.append(json.loads((out / "jobs" / f"{st}.json").read_text()))
        p_rows = off_rows + act_rows
        used_h = S1.add_budget(out, c_rows + p_rows)
        phase_b_h = sum(float(r.get("wall_s", 0.0)) for r in c_rows + p_rows) / 3600.0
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
        res_15b = {"rule": RULE, "picked": [r["name"] for r in top], "gpu_h": round(phase_b_h, 3),
                   "total_gpu_h": round(phase_h + phase_b_h, 3), "cards": cards,
                   "plasticity": plast_scores, "unlock": {"pass": bool(unlock_arms), "arms": unlock_arms},
                   "sweep_sha256": hashlib.sha256(json.dumps(sweep).encode()).hexdigest()[:16]}
        (out / "stage15b.json").write_text(json.dumps(res_15b, indent=1, default=str))
        print(json.dumps({"phase": "15b", "picked": res_15b["picked"], "gpu_h": round(used_h, 3),
                          "card_inside": {k: v["verdict"]["inside"] for k, v in cards.items()},
                          "card_inv": {k: v["invariants"]["passed"] for k, v in cards.items()},
                          "reply_ok": {k: v["reply_ok"] for k, v in cards.items()},
                          "plast_ok": {k: [pn for pn, s in v.items() if isinstance(s, dict) and s.get("ok")] for k, v in plast_scores.items()},
                          "unlock": res_15b["unlock"]}), flush=True)


if __name__ == "__main__":
    main()
