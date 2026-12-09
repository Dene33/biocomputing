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
import fit_organoid as F  # noqa: E402
import refit_grouped as RG  # noqa: E402
import structure_organoid as S  # noqa: E402
import twin_card as TC  # noqa: E402

from biocompute.culture.organoid_v2 import make_config_v2  # noqa: E402
from biocompute.device import SimulatedBiocomputer  # noqa: E402
from biocompute.mea.electrodes import make_mea_config  # noqa: E402
from biocompute.runguard import Guard, job_key  # noqa: E402

ROOT = S.ROOT
BUDGET_H = 10.0
SPACE = (
    ("tonic_exc", 0.45, 0.90, False),
    ("tonic_inh", 0.35, 0.80, False),
    ("tonic_spread", 0.15, 0.45, False),
    ("noise_mv", 1.5, 4.5, False),
    ("w_ee_ns", 0.8, 6.0, True),
    ("w_ei_ns", 1.0, 8.0, True),
    ("w_ie_ns", 1.5, 15.0, True),
    ("nmda_ratio", 0.1, 1.2, True),
    ("gaba_b_ratio", 0.005, 0.12, True),
    ("adapt_exc_ns", 0.05, 2.0, True),
    ("stp_ee_u", 0.1, 0.5, False),
    ("stp_ee_rec_ms", 200.0, 1500.0, True),
    ("length_um", 60.0, 200.0, False),
    ("length_inh_um", 50.0, 250.0, False),
    ("amp_uv", 35.0, 120.0, True),
    ("axon_reach_um", 4.0, 14.0, False),
    ("bridge", 0.002, 0.25, True),
)
MEA_KEYS = ("amp_uv", "axon_reach_um")
STP_KEYS = ("stp_ee_u", "stp_ee_rec_ms")
PROTO_1A = dict(warm_s=20.0, quiet_s=600.0, check_s=60.0, pause_s=10.0, gap_ms=10000.0, pulse_gap_ms=10.0,
                charges=(80, 160, 300, 450), per_charge=6, single_pc=400, single_n=16, chunk_ms=1000.0)
SMOKE_1A = dict(warm_s=2.0, quiet_s=20.0, check_s=5.0, pause_s=1.0, gap_ms=1000.0, pulse_gap_ms=10.0,
                charges=(80, 160, 300, 450), per_charge=1, single_pc=400, single_n=4, chunk_ms=500.0)
PROTO_1B_CARD = dict(warm_s=30.0, quiet_s=600.0, pause_s=30.0, gap_ms=10000.0, pulse_gap_ms=10.0, per_charge=20,
                     single_pc=400, single_n=80, replay_pause_s=10.0, replay_tail_ms=1000.0, chunk_ms=1000.0)
SMOKE_1B_CARD = dict(warm_s=2.0, quiet_s=20.0, pause_s=1.0, gap_ms=1000.0, pulse_gap_ms=10.0, per_charge=1,
                     single_pc=400, single_n=8, replay_pause_s=1.0, replay_tail_ms=200.0, chunk_ms=500.0)
PROTO_1B_PLAST = dict(warm_s=30.0, rest_s=180.0, task_s=600.0, minute_s=60.0, map_stims=38, map_isi_ms=200.0,
                      slot_ms=500.0, pulse_gap_ms=10.0, charge_pc=400.0, chunk_ms=1000.0)
SMOKE_1B_PLAST = dict(warm_s=2.0, rest_s=6.0, task_s=30.0, minute_s=7.5, map_stims=4, map_isi_ms=200.0,
                      slot_ms=500.0, pulse_gap_ms=10.0, charge_pc=400.0, chunk_ms=500.0)
SMOKE_MODEL = dict(n_neurons=400, synapses_per_neuron=30.0, device="cpu")
REJECT = dict(rate_hi=25.0, exc_hi=15.0, rate_lo=0.02, exc_lo=0.005)
INV = dict(exc_med=(0.03, 2.0), exc_silent_max=0.50, rate_hz=(0.407, 3.592), bursts_min=(0.2, 4.425),
           local_share_min=0.70, burst_ms_min=350.0, burst_hz_max=110.0, small_max=0.45, trend_min=0.0,
           single_max=0.15, e_early_max=0.25, within_min=0.35, between_max=0.15)
N_BINS = ((0.0, 14.0), (14.0, 50.0), (50.0, 300.0))
PLAST_ARMS = {
    "off": {"rule": "off"},
    "mult_istdp_het": {"rule": "pair", "stdp_scale": 0.05, "multiplicative": True, "istdp_eta": 0.01, "het_beta": 1e-3,
                       "ih_eta": 0.0, "ih_max": 0.0},
    "rev_istdp_het": {"rule": "reversed", "stdp_scale": 0.05, "multiplicative": False, "istdp_eta": 0.01, "het_beta": 1e-3,
                      "ih_eta": 0.0, "ih_max": 0.0},
    "trip_istdp_het_ih": {"rule": "triplet", "stdp_scale": 0.05, "multiplicative": False, "istdp_eta": 0.01, "het_beta": 1e-3,
                          "ih_eta": 1e-3, "ih_max": 50.0},
}
RULE = dict(
    stage1a="64 scrambled Sobol points (32 cont clusters=0 bridge=1, 32 rosette clusters=3 bridge in 0.002-0.25) on wells=1 seed=0; "
            "20 s warm-up, 600 s quiet (60 s early reject), 24 interleaved all-8 pulses (80/160/300/450 pC), 16 rested 400 pC single pulses",
    invariants="tonic_e (0.03<=exc_med<=2.0, silent<=0.5), quiet_rate (0.407<=rate<=3.592, 0.2<=bursts_min<=4.425), "
               "local (local_share>=0.70), burst_shape (burst_ms>=350, burst_hz<=110), "
               "pulses (small<=0.45, trend>=0, single<=0.15, e_0_14_large<0.25), groups (within>=0.35, between<=0.15)",
    refine="if <3 arms pass all 6 invariants on 1A, run 24 refinement arms: 12 around top 3 Stage 1A arms (4 each, sigma=0.08) "
           "plus 12 rosette arms strictly inside SPACE around the slow-NMDA anchor (anchor + 11 at sigma=0.035)",
    stage1b="top 3 distinct arms (spacing>=0.15) on wells=4 seed=0: full 19-row card (native=True) plus 10-min alternating-pulse plasticity check "
            "(off vs mult_istdp_het, rev_istdp_het, trip_istdp_het_ih; stdp_scale=0.05)",
    unlock="at least 1 Stage 1B arm clears >=5 of 6 biophysical invariants (with tonic_e, positive pulse trend, local activity) on 4 organoids "
           "AND >=1 plasticity arm passes in >=2 eligible organoids (>=50% of eligible: rate in 2/3-1.5x, own>=2*cross, cross<=1, own>=0.5*off and >=0.1)",
    cap_h=BUDGET_H,
)


def params_of(u, family: str) -> dict:
    p = {}
    for x, (name, lo, hi, log) in zip(np.asarray(u, float), SPACE, strict=True):
        v = math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo))) if log else lo + x * (hi - lo)
        p[name] = round(float(v), 6)
    p["clusters"] = 0 if family == "cont" else 3
    if family == "cont":
        p["bridge"] = 1.0
    p["family"] = family
    return p


def unit_of(p: dict) -> np.ndarray:
    vals = []
    for name, lo, hi, log in SPACE:
        v = p.get(name, hi if name == "bridge" else lo)
        v = min(max(float(v), lo), hi)
        vals.append((math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) if log else (v - lo) / (hi - lo))
    return np.array(vals, float)


def configs_of(params: dict, wells: int, seed: int, model_override: dict | None = None) -> tuple:
    cult = {k: v for k, v in params.items() if k not in MEA_KEYS + STP_KEYS + ("family",)}
    cult["stp_ee"] = (params["stp_ee_u"], params["stp_ee_rec_ms"], 0.0)
    cult |= {"wells": wells, "seed": seed}
    if model_override:
        cult |= model_override
    mea = {k: params[k] for k in MEA_KEYS if k in params} | {"wells": wells, "seed": seed}
    return make_config_v2("fs_organoid_v2", **cult), make_mea_config("fs8_v2", **mea)


def sobol_arms(n_per_family: int = 32) -> list[dict]:
    u = qmc.Sobol(len(SPACE), scramble=True, seed=41).random(2 * n_per_family)
    arms = []
    for i in range(n_per_family):
        arms.append({"name": f"c{i:02d}", "params": params_of(u[i], "cont")})
        arms.append({"name": f"r{i:02d}", "params": params_of(u[n_per_family + i], "rosette")})
    return arms


def sweep_order_1a(pz: dict) -> list[int]:
    qs = [q for q in pz["charges"] for _ in range(pz["per_charge"])]
    idx = np.random.default_rng(7).permutation(len(qs))
    return [int(qs[i]) for i in idx]


def step_collect(dev: SimulatedBiocomputer, total_s: float, chunk_ms: float, g: Guard, stem: str, phase: str,
                 check_s: float | None = None, reject: dict | None = None) -> tuple[np.ndarray, np.ndarray, torch.Tensor, dict | None]:
    c = dev.culture
    n_chunks = int(round(total_s * 1000.0 / chunk_ms))
    check_at = int(round(check_s * 1000.0 / chunk_ms)) if check_s else 0
    et, ec = [], []
    counts = torch.zeros(c.n, dtype=torch.int64)
    t0 = float(c.t_ms)
    for k in range(n_chunks):
        if clv.stop_requested():
            raise clv.Stopped(f"{stem} at {phase} chunk {k}/{n_chunks}")
        at = float(c.t_ms) - t0
        b = dev.step(chunk_ms)
        et.append(at + b.times_ms)
        ec.append(b.channels.astype(np.int16))
        counts += torch.from_numpy(dev.oracle_counts.astype(np.int64))
        if g.due():
            g.check(bool(torch.isfinite(c.v).all()), "culture.v has NaN/Inf")
            g.beat(k, n_chunks, phase=phase)
        if check_at and k + 1 == check_at and reject:
            dur = (k + 1) * chunk_ms / 1000.0
            ch_so = np.concatenate(ec) if ec else np.zeros(0, int)
            el_rates = np.bincount(ch_so, minlength=dev.n_channels) / dur
            med_hz = float(np.median(el_rates))
            exc_hz = float(counts[c.excitatory.cpu()].float().mean() / dur)
            if med_hz > reject["rate_hi"] or exc_hz > reject["exc_hi"] or (med_hz < reject["rate_lo"] and exc_hz < reject["exc_lo"]):
                return np.concatenate(et), ch_so.astype(int), counts, {"reason": "early_reject", "at_s": dur, "rate_hz": round(med_hz, 4),
                                                                       "exc_hz": round(exc_hz, 4)}
    T = np.concatenate(et) if et else np.zeros(0, float)
    CH = np.concatenate(ec).astype(int) if ec else np.zeros(0, int)
    o = np.argsort(T, kind="stable")
    return T[o], CH[o], counts, None


def neuron_bins(dev: SimulatedBiocomputer) -> list[dict]:
    c, R = dev.culture, dev.last_raster
    dt, n_per, wells = c.cfg.dt_ms, c.n_per_well, c.cfg.wells
    exc = c.excitatory.to(R.device)
    out = []
    for w in range(wells):
        rw = R[:, w * n_per:(w + 1) * n_per]
        ew = exc[w * n_per:(w + 1) * n_per]
        rec = {}
        for lo, hi in N_BINS:
            sl = rw[int(round(lo / dt)):int(round(hi / dt))]
            key = f"{int(lo)}_{int(hi)}"
            rec[f"e_frac_{key}"] = float(sl[:, ew].any(0).float().mean()) if sl.shape[0] else 0.0
            rec[f"i_frac_{key}"] = float(sl[:, ~ew].any(0).float().mean()) if sl.shape[0] else 0.0
        out.append(rec)
    return out


def sample_direct(dev: SimulatedBiocomputer, els: list[int], q: float) -> list[dict]:
    c, m = dev.culture, dev.mea
    wells, n_per = c.cfg.wells, c.n_per_well
    amps = torch.zeros(m.n_channels, device=dev.device)
    for w in range(wells):
        for e in els:
            amps[8 * w + e] = q / F.MAX_PC
    fired = m.axon_fired(amps).any(1)
    exc = c.excitatory.reshape(wells, n_per)
    return [{"e": int((fired[w] & exc[w]).sum()), "i": int((fired[w] & ~exc[w]).sum())} for w in range(wells)]


def deliver_v2(dev: SimulatedBiocomputer, events: list[tuple[list[int], float]], pause_s: float, gap_ms: float,
               pulse_gap_ms: float, chunk_ms: float, g: Guard, stem: str, phase: str) -> tuple:
    c, wells = dev.culture, dev.culture.cfg.wells
    for _ in range(int(round(pause_s * 1000.0 / chunk_ms))):
        dev.step(chunk_ms)
    et, ec, st, st_e, st_q, nbins, direct = [], [], [], [], [], [], []
    dropped = dev.pulses_dropped
    n_chunks = max(1, int(round(gap_ms / chunk_ms)))
    sub_ms = gap_ms / n_chunks
    for i, (els, q) in enumerate(events):
        if clv.stop_requested():
            raise clv.Stopped(f"{stem} at {phase} pulse {i}/{len(events)}")
        st.append(float(c.t_ms))
        st_e.append(els[0] if len(els) == 1 else -1)
        st_q.append(float(q))
        chans = np.array([8 * w + x for w in range(wells) for x in els] * 2)
        n = len(chans) // 2
        dev.stimulate(chans, np.r_[np.zeros(n), np.full(n, pulse_gap_ms)], np.full(2 * n, q / F.MAX_PC))
        for k in range(n_chunks):
            at = float(c.t_ms)
            b = dev.step(sub_ms)
            et.append(at + b.times_ms)
            ec.append(b.channels.astype(np.int16))
            if k == 0 and dev.last_raster is not None:
                nbins.append(neuron_bins(dev))
        if i < 8:
            direct.append((q, sample_direct(dev, els, q)))
        if g.due():
            g.check(bool(torch.isfinite(c.v).all()), "culture.v has NaN/Inf")
            g.beat(i, len(events), phase=phase)
    g.check(dev.pulses_dropped == dropped, f"{dev.pulses_dropped - dropped} {phase} pulses dropped")
    T = np.concatenate(et) if et else np.zeros(0, float)
    CH = np.concatenate(ec).astype(int) if ec else np.zeros(0, int)
    o = np.argsort(T, kind="stable")
    return T[o], CH[o], np.array(st), np.array(st_e, int), np.array(st_q, int), nbins, direct


def summarize_nbins(nbins: list[list[dict]], charges: np.ndarray, small_pc=(80, 160), large_pc=(300, 450)) -> dict:
    if not nbins:
        return {}
    wells = len(nbins[0])
    keys = list(nbins[0][0].keys())
    out = {}
    for tag, m in (("small", (charges >= small_pc[0]) & (charges <= small_pc[1])),
                   ("large", (charges >= large_pc[0]) & (charges <= large_pc[1])),
                   ("all", np.ones(len(charges), bool))):
        idx = np.flatnonzero(m)
        if not len(idx):
            continue
        out[tag] = {k: round(float(np.mean([nbins[i][w][k] for i in idx for w in range(wells)])), 4) for k in keys}
    return out


def invariants_of(row: dict, inv=INV) -> dict:
    if row.get("rejected"):
        return {"passed": 0, "of": 6, "checks": {k: False for k in ("tonic_e", "quiet_rate", "local", "burst_shape", "pulses", "groups")},
                "penalty": 100.0}
    q = row.get("quiet") or {}
    qe = (row.get("quantiles") or {}).get("exc") or {}
    pl = row.get("pulses") or {}
    nb_l = ((row.get("neuron_reply") or {}).get("all8") or {}).get("large") or {}

    def gap_lo(x, lo, scale):
        return 2.0 if x is None else max(0.0, (lo - x) / scale)

    def gap_hi(x, hi, scale):
        return 2.0 if x is None else max(0.0, (x - hi) / scale)

    def gap_band(x, lo, hi):
        return 2.0 if x is None else max(0.0, lo - x, x - hi) / max(hi - lo, 1e-6)

    checks = {
        "tonic_e": (qe.get("median") is not None and inv["exc_med"][0] <= qe["median"] <= inv["exc_med"][1]
                    and qe.get("silent") is not None and qe["silent"] <= inv["exc_silent_max"]),
        "quiet_rate": (q.get("rate_hz") is not None and inv["rate_hz"][0] <= q["rate_hz"] <= inv["rate_hz"][1]
                       and q.get("bursts_min") is not None and inv["bursts_min"][0] <= q["bursts_min"] <= inv["bursts_min"][1]),
        "local": q.get("local_share") is not None and q["local_share"] >= inv["local_share_min"],
        "burst_shape": (q.get("burst_ms") is not None and q["burst_ms"] >= inv["burst_ms_min"]
                        and q.get("burst_hz") is not None and q["burst_hz"] <= inv["burst_hz_max"]),
        "pulses": (pl.get("small_all8") is not None and pl["small_all8"] <= inv["small_max"]
                   and pl.get("trend") is not None and pl["trend"] >= inv["trend_min"]
                   and pl.get("single") is not None and pl["single"] <= inv["single_max"]
                   and nb_l.get("e_frac_0_14") is not None and nb_l["e_frac_0_14"] < inv["e_early_max"]),
        "groups": (q.get("within") is not None and q["within"] >= inv["within_min"]
                   and q.get("between") is not None and q["between"] <= inv["between_max"]),
    }
    pen = (gap_band(qe.get("median"), *inv["exc_med"]) + gap_hi(qe.get("silent"), inv["exc_silent_max"], 0.5)
           + gap_band(q.get("rate_hz"), *inv["rate_hz"]) + gap_band(q.get("bursts_min"), *inv["bursts_min"])
           + gap_lo(q.get("local_share"), inv["local_share_min"], 0.3)
           + gap_lo(q.get("burst_ms"), inv["burst_ms_min"], 350.0) + gap_hi(q.get("burst_hz"), inv["burst_hz_max"], 100.0)
           + gap_hi(pl.get("small_all8"), inv["small_max"], 0.45) + gap_lo(pl.get("trend"), inv["trend_min"], 0.3)
           + gap_hi(pl.get("single"), inv["single_max"], 0.2) + gap_hi(nb_l.get("e_frac_0_14"), inv["e_early_max"], 0.25)
           + gap_lo(q.get("within"), inv["within_min"], 0.35) + gap_hi(q.get("between"), inv["between_max"], 0.15))
    return {"passed": int(sum(checks.values())), "of": len(checks), "checks": checks, "penalty": round(float(pen), 4)}


def stem_1a(arm: dict, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"s1a_{arm['name']}", {"params": arm["params"], "seed": seed, "proto": pz, "model": model})


def eval_1a(job: tuple) -> dict:
    arm, seed, pz, model, out = job
    name, params = arm["name"], arm["params"]
    stem = stem_1a(arm, seed, pz, model)
    path = Path(out) / "jobs" / f"{stem}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"s1a:{name}", Path(out) / "heartbeat")
    ccfg, mcfg = configs_of(params, wells=1, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg, keep_raster=True)
    for _ in range(int(round(pz["warm_s"] * 1000.0 / pz["chunk_ms"]))):
        dev.step(pz["chunk_ms"])
    tq, cq, counts, rej = step_collect(dev, pz["quiet_s"], pz["chunk_ms"], g, stem, "quiet",
                                       None if model else pz["check_s"], None if model else REJECT)
    if rej is not None:
        res = {"name": name, "stem": stem, "params": params, "seed": seed, "rejected": rej,
               "wall_s": round(time.time() - t0, 1)}
        res["invariants"] = invariants_of(res)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=1))
        return res
    quant = dev.culture.firing_quantiles(counts, pz["quiet_s"])
    dist = S.pair_dist(BR.model_xy())
    quiet = TC.measures(tq, cq, pz["quiet_s"], dist)
    sweep_q = sweep_order_1a(pz)
    sw_ev = [(list(range(8)), float(q)) for q in sweep_q]
    ts, cs, st_s, _, q_s, nb_s, dir_s = deliver_v2(dev, sw_ev, pz["pause_s"], pz["gap_ms"], pz["pulse_gap_ms"],
                                                   pz["chunk_ms"], g, stem, "sweep")
    sg_ev = [([k % 8], float(pz["single_pc"])) for k in range(pz["single_n"])]
    t1, c1, st_1, _, q_1, nb_1, dir_1 = deliver_v2(dev, sg_ev, pz["pause_s"], pz["gap_ms"], pz["pulse_gap_ms"],
                                                   pz["chunk_ms"], g, stem, "single")
    q_tup = (tq, cq, pz["quiet_s"])
    w8 = S.ignite_well(ts, cs, st_s, q_s, np.full(len(st_s), pz["gap_ms"]), q_tup, S.IGNITE["window_ms"])
    w1 = S.ignite_well(t1, c1, st_1, q_1, np.full(len(st_1), pz["gap_ms"]), q_tup, S.IGNITE["single_window_ms"])
    pulses = TC.well_pulses(w8, w1)
    nreply = {"all8": summarize_nbins(nb_s, q_s), "single": summarize_nbins(nb_1, q_1)}
    direct = {"all8": {str(int(q)): d[0] for q, d in dir_s}, "single_400": dir_1[0][1][0] if dir_1 else None}
    res = {"name": name, "stem": stem, "params": params, "seed": seed, "rejected": None, "quantiles": quant, "quiet": quiet,
           "pulses": pulses, "neuron_reply": nreply, "direct": direct, "wall_s": round(time.time() - t0, 1)}
    res["invariants"] = invariants_of(res)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return res


def _safe_1a(job):
    try:
        return eval_1a(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def rank_rows(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda r: (-r["invariants"]["passed"], r["invariants"]["penalty"], r["name"]))


def pick_top(rows: list[dict], k: int = 3, min_dist: float = 0.15) -> list[dict]:
    picked, us = [], []
    for r in rank_rows(rows):
        if r.get("rejected"):
            continue
        u = unit_of(r["params"])
        if all(np.linalg.norm(u - v) >= min_dist for v in us):
            picked.append(r)
            us.append(u)
            if len(picked) == k:
                break
    return picked


SLOW_ANCHOR = dict(
    tonic_exc=0.55, tonic_inh=0.45, tonic_spread=0.31, noise_mv=3.0, w_ee_ns=4.34, w_ei_ns=2.2, w_ie_ns=5.5,
    nmda_ratio=1.20, gaba_b_ratio=0.012, adapt_exc_ns=2.0, stp_ee_u=0.11, stp_ee_rec_ms=1000.0,
    length_um=130.0, length_inh_um=150.0, amp_uv=38.0, axon_reach_um=7.0, bridge=0.003, clusters=3, family="rosette",
)


def refine_arms(rows: list[dict], n_top: int = 3, per_parent: int = 4, sigma: float = 0.08,
                n_slow: int = 0, slow_sigma: float = 0.035) -> list[dict]:
    parents = pick_top(rows, n_top, 0.08)
    rng = np.random.default_rng(42)
    out = []
    for p_idx, r in enumerate(parents):
        u0 = unit_of(r["params"])
        fam = r["params"]["family"]
        checks = r["invariants"]["checks"]
        sole_groups = r["invariants"]["passed"] == 5 and not checks["groups"]
        for j in range(per_parent):
            u = np.clip(u0 + sigma * rng.standard_normal(len(SPACE)), 0.0, 1.0)
            f = ("rosette" if fam == "cont" else "cont") if (sole_groups and j == per_parent - 1) else fam
            out.append({"name": f"ref{p_idx}_{j}", "params": params_of(u, f), "parent": r["name"]})
    if n_slow > 0:
        us = unit_of(SLOW_ANCHOR)
        rng_s = np.random.default_rng(43)
        out.append({"name": "slow_0", "params": params_of(us, "rosette"), "parent": "slow_anchor"})
        for j in range(1, n_slow):
            u = np.clip(us + slow_sigma * rng_s.standard_normal(len(SPACE)), 0.0, 1.0)
            out.append({"name": f"slow_{j}", "params": params_of(u, "rosette"), "parent": "slow_anchor"})
    return out


def card_invariants(card: dict, inv=INV) -> dict:
    feats = {k: (v or {}).get("value") for k, v in (card.get("score") or card.get("features") or {}).items()}
    row = {"rejected": None, "quantiles": card.get("quantiles"), "neuron_reply": card.get("neuron_reply"),
           "quiet": {k: feats.get(k) for k in ("rate_hz", "bursts_min", "local_share", "burst_ms", "burst_hz", "within", "between")},
           "pulses": {k: feats.get(k) for k in ("small_all8", "large_all8", "trend", "single")}}
    iv = invariants_of(row, inv)
    ch = iv["checks"]
    iv["core_ok"] = bool(iv["passed"] >= 5 and ch["tonic_e"] and ch["pulses"] and ch["local"])
    return iv


def eval_1b_card(job: tuple) -> dict:
    arm, seed, pz, sweep, replay, model, out = job
    name, params = arm["name"], arm["params"]
    stem = job_key(f"s1b_card_{name}", {"params": params, "seed": seed, "proto": pz, "sweep": sweep,
                                        "replay_n": len(replay), "model": model})
    jobs_dir = Path(out) / "jobs"
    jpath, npz_p = jobs_dir / f"{stem}.json", jobs_dir / f"{stem}.npz"
    s_p, r_p = jobs_dir / f"{stem}.single.npz", jobs_dir / f"{stem}.replay.npz"
    if jpath.exists() and npz_p.exists() and s_p.exists() and r_p.exists():
        return json.loads(jpath.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"s1b_card:{name}", Path(out) / "heartbeat")
    ccfg, mcfg = configs_of(params, wells=4, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg, keep_raster=True)
    for _ in range(int(round(pz["warm_s"] * 1000.0 / pz["chunk_ms"]))):
        dev.step(pz["chunk_ms"])
    tq, cq, counts, _ = step_collect(dev, pz["quiet_s"], pz["chunk_ms"], g, stem, "quiet")
    quant = dev.culture.firing_quantiles(counts, pz["quiet_s"])
    sw_ev = [(list(range(8)), float(q)) for q in sweep]
    ts, cs, st_s, _, q_s, nb_s, _ = deliver_v2(dev, sw_ev, pz["pause_s"], pz["gap_ms"], pz["pulse_gap_ms"],
                                               pz["chunk_ms"], g, stem, "sweep")
    sg_ev = [([k % 8], float(pz["single_pc"])) for k in range(pz["single_n"])]
    t1, c1, st_1, e_1, q_1, nb_1, _ = deliver_v2(dev, sg_ev, pz["pause_s"], pz["gap_ms"], pz["pulse_gap_ms"],
                                                 pz["chunk_ms"], g, stem, "single")
    rp_pz = {"replay": replay, "replay_pause_s": pz["replay_pause_s"], "replay_tail_ms": pz["replay_tail_ms"],
             "pulse_gap_ms": pz["pulse_gap_ms"]}
    tr, cr, st_r, e_r, q_r, _, _ = S.run_replay(dev, rp_pz, None, g, stem)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_p, quiet_t_ms=tq, quiet_ch=cq, sweep_t_ms=ts, sweep_ch=cs,
                        sweep_start_ms=float(st_s[0]) if len(st_s) else 0.0, stim_ms=st_s, charges=q_s)
    np.savez_compressed(s_p, single_t_ms=t1, single_ch=c1, single_stim_ms=st_1, single_e=e_1, single_charges=q_1)
    np.savez_compressed(r_p, replay_t_ms=tr, replay_ch=cr, replay_stim_ms=st_r, replay_e=e_r, replay_q=q_r)
    nreply = {"all8": summarize_nbins(nb_s, q_s), "single": summarize_nbins(nb_1, q_1)}
    res = {"name": name, "stem": stem, "params": params, "seed": seed, "quantiles": quant, "neuron_reply": nreply,
           "wall_s": round(time.time() - t0, 1)}
    jpath.write_text(json.dumps(res, indent=1))
    return res


def _safe_1b_card(job):
    try:
        return eval_1b_card(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def make_v2_rules(arm: dict, culture, targets):
    from biocompute.culture.plasticity import STDP, Chain, Heterosynaptic, IntrinsicHomeostasis

    if arm["rule"] == "off":
        return None
    base = dict(D.BASE[arm["rule"]])
    k = arm["stdp_scale"] * (culture.cfg.w_ee_ns / culture.cfg.w_max if arm["rule"] == "reversed" else 1.0)
    base["a_plus"], base["a_minus"] = base["a_plus"] * k, base["a_minus"] * k
    rules = [STDP(**base, multiplicative=arm["multiplicative"], istdp_eta=arm["istdp_eta"],
                  istdp_ie_only=bool(arm["istdp_eta"]), w_max_inh=D.W_MAX_INH if arm["istdp_eta"] else None)]
    if arm["het_beta"]:
        rules.append(Heterosynaptic(beta=arm["het_beta"]))
    if arm["ih_eta"]:
        rules.append(IntrinsicHomeostasis(eta=arm["ih_eta"], max_shift=arm["ih_max"]))
    for r in rules:
        if hasattr(r, "set_targets"):
            r.set_targets(culture, targets)
    return Chain(*rules)


def eval_1b_plast(job: tuple) -> dict:
    arm, plast_name, plast_cfg, seed, pz, model, out = job
    name, params = arm["name"], arm["params"]
    stem = job_key(f"s1b_plast_{name}_{plast_name}", {"params": params, "plast": plast_cfg, "seed": seed, "proto": pz, "model": model})
    path = Path(out) / "jobs" / f"{stem}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"s1b_plast:{name}:{plast_name}", Path(out) / "heartbeat")
    ccfg, mcfg = configs_of(params, wells=4, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg)
    c = dev.culture
    for _ in range(int(round(pz["warm_s"] * 1000.0 / pz["chunk_ms"]))):
        dev.step(pz["chunk_ms"])
    _, cr, counts, _ = step_collect(dev, pz["rest_s"], pz["chunk_ms"], g, stem, "rest")
    targets = (counts.float() / pz["rest_s"]).clamp_min(D.FLOOR_HZ)
    rest_hz = [float(np.bincount(cr[(cr >= 8 * w) & (cr < 8 * w + 8)] - 8 * w, minlength=8).mean() / pz["rest_s"]) for w in range(4)]
    map_ev = [([e], pz["charge_pc"]) for _ in range(pz["map_stims"]) for e in range(8)]
    tm, cm, stm, em, _, _, _ = deliver_v2(dev, map_ev, 2.0, pz["map_isi_ms"], pz["pulse_gap_ms"], pz["map_isi_ms"], g, stem, "map")
    quads = []
    for w in range(4):
        chans = list(range(8 * w, 8 * w + 8))
        G, SE = D.map_gains(tm, cm, stm, em, chans)
        quads.append(D.choose_quad(G, SE))
    c.plasticity = make_v2_rules(plast_cfg, c, targets)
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
            dev.stimulate(arr, np.r_[np.zeros(n), np.full(n, pz["pulse_gap_ms"])], np.full(2 * n, pz["charge_pc"] / F.MAX_PC))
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


def _safe_1b_plast(job):
    try:
        return eval_1b_plast(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def score_plast(off_row: dict, arm_row: dict) -> dict:
    eligible, passed = 0, 0
    per = []
    for ow, aw in zip(off_row["wells"], arm_row["wells"]):
        if ow["quad"] is None or "own" not in ow:
            continue
        off_ok = (D.BAND[0] <= ow["rate_ratio"] <= D.BAND[1]
                  and all(o >= D.GATE["own_ratio"] * c and c <= D.GATE["cross_max"] for o, c in zip(ow["own"], ow["cross"])))
        if not off_ok:
            continue
        eligible += 1
        rate_ok = not arm_row["runaway"] and D.BAND[0] <= aw["rate_ratio"] <= D.BAND[1]
        sep_ok = "own" in aw and all(o >= D.GATE["own_ratio"] * c and c <= D.GATE["cross_max"] for o, c in zip(aw["own"], aw["cross"]))
        keep_ok = "own" in aw and all(o >= D.GATE["keep_own"] * o0 and o >= 0.1 for o, o0 in zip(aw["own"], ow["own"]))
        ok = bool(rate_ok and sep_ok and keep_ok)
        passed += int(ok)
        per.append({"well": aw["well"], "pass": ok, "rate_ok": rate_ok, "sep_ok": sep_ok, "keep_ok": keep_ok,
                    "rate_ratio": aw["rate_ratio"], "own": aw.get("own"), "cross": aw.get("cross")})
    return {"eligible": eligible, "passed": passed, "ok": eligible >= 2 and passed >= 2 and passed >= 0.5 * eligible, "wells": per}


def add_budget(out: Path, rows: list[dict]) -> float:
    p = out / "budget.json"
    st = json.loads(p.read_text()) if p.exists() else {"counted": [], "gpu_s": 0.0}
    seen = set(st["counted"])
    for r in rows:
        if r.get("stem") and r["stem"] not in seen and "wall_s" in r:
            seen.add(r["stem"])
            st["counted"].append(r["stem"])
            st["gpu_s"] += float(r["wall_s"])
    p.write_text(json.dumps(st, indent=1))
    return st["gpu_s"] / 3600.0


def run_pool(fn, jobs: list, workers: int) -> list[dict]:
    if not jobs:
        return []
    res = clv.pool_map(fn, jobs, min(workers, len(jobs)), 4)
    stopped = [r["stopped"] for r in res if isinstance(r, dict) and "stopped" in r]
    if stopped:
        print(json.dumps({"stopped": len(stopped), "first": stopped[0]}), flush=True)
        raise SystemExit(0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/stage1_v2")
    ap.add_argument("--phase", choices=("1a", "refine", "1b", "all"), default="1a")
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
    model = dict(SMOKE_MODEL) if a.smoke else {}
    p1a = dict(SMOKE_1A) if a.smoke else dict(PROTO_1A)
    n_fam = 1 if a.smoke else 32
    arms_1a = sobol_arms(n_fam)
    jobs_1a = [(arm, 0, p1a, model, out) for arm in arms_1a]
    if a.phase in ("1a", "refine", "1b", "all"):
        if a.score_only:
            rows_1a = [json.loads(p.read_text()) for arm in arms_1a
                       if (p := out / "jobs" / f"{stem_1a(arm, 0, p1a, model)}.json").exists()]
        else:
            rows_1a = run_pool(_safe_1a, jobs_1a, a.workers)
        used_h = add_budget(out, rows_1a)
        phase_h = sum(float(r.get("wall_s", 0.0)) for r in rows_1a) / 3600.0
        ranked = rank_rows(rows_1a)
        n_pass6 = sum(r["invariants"]["passed"] == 6 for r in rows_1a)
        s1a = {"rule": RULE, "proto": p1a, "arms": len(rows_1a), "rejected": sum(bool(r.get("rejected")) for r in rows_1a),
               "pass6": n_pass6, "gpu_h": round(phase_h, 3),
               "by_family": {f: {"n": sum(r["params"]["family"] == f for r in rows_1a),
                                 "best_passed": max((r["invariants"]["passed"] for r in rows_1a if r["params"]["family"] == f), default=0)}
                             for f in ("cont", "rosette")},
               "top10": [{"name": r["name"], "family": r["params"]["family"], "invariants": r["invariants"],
                          "quantiles": r.get("quantiles"), "quiet": r.get("quiet"), "pulses": r.get("pulses"),
                          "neuron_reply": r.get("neuron_reply"), "params": r["params"]} for r in ranked[:10]],
               "rows": rows_1a}
        (out / "stage1a.json").write_text(json.dumps(s1a, indent=1, default=str))
        print(json.dumps({"phase": "1a", "arms": len(rows_1a), "rejected": s1a["rejected"], "pass6": n_pass6,
                          "best": [(r["name"], r["invariants"]["passed"], r["invariants"]["penalty"]) for r in ranked[:5]],
                          "gpu_h": round(used_h, 3)}), flush=True)
        all_rows = list(rows_1a)
    if a.phase in ("refine", "1b", "all"):
        n_pass6 = sum(r["invariants"]["passed"] == 6 for r in all_rows)
        if n_pass6 < 3 and add_budget(out, []) < BUDGET_H:
            r_arms = refine_arms(all_rows, n_top=1 if a.smoke else 3, per_parent=1 if a.smoke else 4,
                                 n_slow=0 if a.smoke else 12)
            r_jobs = [(arm, 0, p1a, model, out) for arm in r_arms]
            if not a.score_only:
                r_rows = run_pool(_safe_1a, r_jobs, a.workers)
            else:
                r_rows = [json.loads(p.read_text()) for arm in r_arms
                          if (p := out / "jobs" / f"{stem_1a(arm, 0, p1a, model)}.json").exists()]
            used_h = add_budget(out, r_rows)
            ref_h = sum(float(r.get("wall_s", 0.0)) for r in r_rows) / 3600.0
            all_rows += r_rows
            ranked = rank_rows(all_rows)
            (out / "refine.json").write_text(json.dumps({"arms": len(r_rows), "gpu_h": round(ref_h, 3),
                                                         "top10": [{"name": r["name"], "invariants": r["invariants"], "params": r["params"]}
                                                                   for r in ranked[:10]], "rows": r_rows}, indent=1, default=str))
            print(json.dumps({"phase": "refine", "arms": len(r_rows),
                              "best": [(r["name"], r["invariants"]["passed"], r["invariants"]["penalty"]) for r in ranked[:5]],
                              "gpu_h": round(used_h, 3)}), flush=True)
    if a.phase in ("1b", "all") and add_budget(out, []) < BUDGET_H:
        top = pick_top(all_rows, 1 if a.smoke else 3, 0.15)
        if not top:
            print(json.dumps({"phase": "1b", "status": "no non-rejected arms"}), flush=True)
            return
        p1b_c = dict(SMOKE_1B_CARD) if a.smoke else dict(PROTO_1B_CARD)
        p1b_p = dict(SMOKE_1B_PLAST) if a.smoke else dict(PROTO_1B_PLAST)
        sweep = [80, 160, 300, 450] if a.smoke else S.real_sweep(p1b_c["per_charge"])
        replay = S.real_replay(RG.SMOKE_REPLAY["blocks"], RG.SMOKE_REPLAY["cap"]) if a.smoke else S.real_replay(RG.REPLAY["blocks"], RG.REPLAY["cap"])
        c_jobs = [(r, 0, p1b_c, sweep, replay, model, out) for r in top]
        c_rows = [] if a.score_only else run_pool(_safe_1b_card, c_jobs, a.workers)
        if a.score_only:
            for r in top:
                st = job_key(f"s1b_card_{r['name']}", {"params": r["params"], "seed": 0, "proto": p1b_c, "sweep": sweep,
                                                       "replay_n": len(replay), "model": model})
                if (out / "jobs" / f"{st}.json").exists():
                    c_rows.append(json.loads((out / "jobs" / f"{st}.json").read_text()))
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
            card["invariants"] = card_invariants(card)
            cards[cr["name"]] = card
        off_jobs = [(r, "off", PLAST_ARMS["off"], 0, p1b_p, model, out) for r in top]
        off_rows = [] if a.score_only else run_pool(_safe_1b_plast, off_jobs, a.workers)
        if a.score_only:
            for r in top:
                st = job_key(f"s1b_plast_{r['name']}_off", {"params": r["params"], "plast": PLAST_ARMS["off"], "seed": 0,
                                                            "proto": p1b_p, "model": model})
                if (out / "jobs" / f"{st}.json").exists():
                    off_rows.append(json.loads((out / "jobs" / f"{st}.json").read_text()))
        off_by = {r["name"]: r for r in off_rows}
        elig_top = [r for r in top if r["name"] in off_by and (a.smoke or score_plast(off_by[r["name"]], off_by[r["name"]])["eligible"] >= 2)]
        act_jobs = [(r, pn, pc, 0, p1b_p, model, out) for r in elig_top for pn, pc in PLAST_ARMS.items() if pn != "off"]
        act_rows = [] if a.score_only else run_pool(_safe_1b_plast, act_jobs, a.workers)
        if a.score_only:
            for r in top:
                for pn, pc in PLAST_ARMS.items():
                    if pn == "off":
                        continue
                    st = job_key(f"s1b_plast_{r['name']}_{pn}", {"params": r["params"], "plast": pc, "seed": 0, "proto": p1b_p, "model": model})
                    if (out / "jobs" / f"{st}.json").exists():
                        act_rows.append(json.loads((out / "jobs" / f"{st}.json").read_text()))
        p_rows = off_rows + act_rows
        used_h = add_budget(out, c_rows + p_rows)
        by_np = {(r["name"], r["plast"]): r for r in p_rows}
        plast_scores = {}
        for r in top:
            n = r["name"]
            if (n, "off") in by_np:
                off_r = by_np[(n, "off")]
                plast_scores[n] = {"off_eligible": score_plast(off_r, off_r)["eligible"],
                                   "off_quads": sum(w["quad"] is not None for w in off_r["wells"])} | {
                    pn: score_plast(off_r, by_np[(n, pn)]) for pn in PLAST_ARMS if pn != "off" and (n, pn) in by_np}
        unlock_arms = [n for n in cards if cards[n]["invariants"]["core_ok"]
                       and any(isinstance(s, dict) and s.get("ok") for s in (plast_scores.get(n) or {}).values())]
        res_1b = {"rule": RULE, "picked": [r["name"] for r in top], "gpu_h": round(used_h, 3), "cards": cards,
                  "plasticity": plast_scores, "unlock": {"pass": bool(unlock_arms), "arms": unlock_arms},
                  "sweep_sha256": hashlib.sha256(json.dumps(sweep).encode()).hexdigest()[:16]}
        (out / "stage1b.json").write_text(json.dumps(res_1b, indent=1, default=str))
        print(json.dumps({"phase": "1b", "picked": res_1b["picked"], "gpu_h": round(used_h, 3),
                          "card_inside": {k: v["verdict"]["inside"] for k, v in cards.items()},
                          "card_inv": {k: v["invariants"]["passed"] for k, v in cards.items()},
                          "plast_ok": {k: [pn for pn, s in v.items() if isinstance(s, dict) and s.get("ok")] for k, v in plast_scores.items()},
                          "unlock": res_1b["unlock"]}), flush=True)


if __name__ == "__main__":
    main()
