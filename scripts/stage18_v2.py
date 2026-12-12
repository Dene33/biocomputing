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
import stage17_v2 as S17  # noqa: E402
import structure_organoid as S  # noqa: E402
import twin_card as TC  # noqa: E402

from biocompute.culture.organoid_v2 import make_config_v2  # noqa: E402
from biocompute.device import SimulatedBiocomputer  # noqa: E402
from biocompute.mea.electrodes import make_mea_config  # noqa: E402
from biocompute.runguard import Guard, job_key  # noqa: E402

BUDGET_H = 4.5
BASE_FIXED = dict(
    clusters=3,
    bridge=0.004,
    long_exc_um=260.0,
    length_um=60.477288,
    stp_ee_rec_ms=211.090025,
    stp_ei_u=0.2112,
    stp_ei_fac_ms=97.507724,
    w_spread=1.134355,
    adapt_inh_ns=0.656614,
    tau_adapt_ms=500.0,
    refractory_exc_ms=7.5,
    refractory_inh_ms=3.081115,
    v_reset_exc_mv=-62.178379,
    tonic_inh=0.36,
    tonic_spread=0.32,
    noise_mv=3.0,
    conduction_um_per_ms=120.0,
    delay_buckets=16,
    tau_gaba_b_rise_ms=20.0,
    tau_gaba_b_ms=100.0,
    ib_tau_d_ms=140.0,
    ib_sahp_pa=50.0,
    ib_tau_s_ms=7000.0,
)
SPACE = (
    ("synapses_per_neuron", 130.0, 175.0, False),
    ("long_exc_frac", 0.36, 0.56, False),
    ("length_inh_um", 78.0, 118.0, False),
    ("w_ei_ns", 1.75, 2.35, False),
    ("w_ie_ns", 4.10, 5.20, False),
    ("stp_ee_u", 0.21, 0.31, False),
    ("gaba_b_ratio", 0.008, 0.025, True),
    ("nmda_ratio", 0.72, 1.05, False),
    ("adapt_exc_ns", 0.85, 1.25, False),
    ("tonic_exc", 0.38, 0.48, False),
    ("amp_d0_um", 32.0, 38.0, False),
    ("amp_uv", 66.0, 76.0, False),
    ("axon_reach_um", 14.5, 17.5, False),
    ("ib_frac", 0.13, 0.20, False),
    ("ib_plat_pa", 220.0, 310.0, False),
    ("ib_tau_dur_ms", 550.0, 950.0, True),
)
ANCHORS = (
    ("a0_s3_ib260", dict(synapses_per_neuron=145.0, long_exc_frac=0.45, length_inh_um=85.0, w_ei_ns=2.05, w_ie_ns=4.60,
                         stp_ee_u=0.24, gaba_b_ratio=0.015, nmda_ratio=0.88, adapt_exc_ns=1.10, tonic_exc=0.43,
                         amp_d0_um=35.0, amp_uv=71.0, axon_reach_um=15.8, ib_frac=0.16, ib_plat_pa=260.0, ib_tau_dur_ms=720.0)),
    ("a1_s3_ib240", dict(synapses_per_neuron=135.0, long_exc_frac=0.38, length_inh_um=81.413428, w_ei_ns=2.10, w_ie_ns=4.60,
                         stp_ee_u=0.230644, gaba_b_ratio=0.015, nmda_ratio=0.795161, adapt_exc_ns=1.15, tonic_exc=0.45,
                         amp_d0_um=34.0, amp_uv=70.0, axon_reach_um=16.0, ib_frac=0.14, ib_plat_pa=240.0, ib_tau_dur_ms=680.0)),
    ("a2_strong_syn", dict(synapses_per_neuron=165.0, long_exc_frac=0.52, length_inh_um=95.0, w_ei_ns=1.90, w_ie_ns=4.40,
                           stp_ee_u=0.28, gaba_b_ratio=0.012, nmda_ratio=0.92, adapt_exc_ns=1.00, tonic_exc=0.41,
                           amp_d0_um=36.5, amp_uv=72.0, axon_reach_um=15.2, ib_frac=0.16, ib_plat_pa=270.0, ib_tau_dur_ms=780.0)),
    ("a3_long_ib", dict(synapses_per_neuron=150.0, long_exc_frac=0.46, length_inh_um=110.0, w_ei_ns=2.00, w_ie_ns=4.50,
                        stp_ee_u=0.25, gaba_b_ratio=0.018, nmda_ratio=0.95, adapt_exc_ns=0.95, tonic_exc=0.42,
                        amp_d0_um=35.5, amp_uv=71.0, axon_reach_um=15.5, ib_frac=0.18, ib_plat_pa=290.0, ib_tau_dur_ms=880.0)),
)
CAL_18A = dict(base_warm_s=10.0, base_s=30.0, base_tries=3, warm_s=15.0, quiet_s=120.0, chunk_ms=1000.0, check_s=30.0,
               max_probes=4, bm_lo=1.4, bm_hi=3.8, rt_hi=4.2)
SMOKE_CAL = dict(base_warm_s=1.0, base_s=4.0, base_tries=1, warm_s=2.0, quiet_s=10.0, chunk_ms=500.0, check_s=5.0,
                 max_probes=2, bm_lo=0.0, bm_hi=100.0, rt_hi=100.0)
CAL_18B = dict(warm_s=15.0, quiet_s=120.0, chunk_ms=1000.0, max_probes=2, bm_lo=1.2, bm_hi=3.8, rt_hi=4.2)
SMOKE_CAL_18B = dict(warm_s=2.0, quiet_s=10.0, chunk_ms=500.0, max_probes=1, bm_lo=0.0, bm_hi=100.0, rt_hi=100.0)
NUDGE_CAP_H = 2.5
CAL_NUDGE = dict(warm_s=15.0, quiet_s=120.0, chunk_ms=1000.0, max_probes=4, bm_lo=1.4, bm_hi=3.8, rt_hi=4.0)
SMOKE_NUDGE = dict(warm_s=2.0, quiet_s=10.0, chunk_ms=500.0, max_probes=1, bm_lo=0.0, bm_hi=100.0, rt_hi=100.0)
NUDGE_ARMS = (
    ("n0_s3_ib220", dict(synapses_per_neuron=135.0, long_exc_frac=0.38, length_inh_um=81.413428, w_ee_ns=1.5172,
                         w_ei_ns=2.10, w_ie_ns=4.60, stp_ee_u=0.230644, gaba_b_ratio=0.015, nmda_ratio=0.795161,
                         adapt_exc_ns=1.15, tonic_exc=0.46, amp_d0_um=34.0, amp_uv=70.0, axon_reach_um=16.8,
                         ib_frac=0.14, ib_plat_pa=220.0, ib_tau_dur_ms=580.0, ib_gn_thr=1.75)),
    ("n1_a0_ib230", dict(synapses_per_neuron=145.0, long_exc_frac=0.45, length_inh_um=85.0, w_ee_ns=1.3925,
                         w_ei_ns=2.05, w_ie_ns=4.60, stp_ee_u=0.24, gaba_b_ratio=0.015, nmda_ratio=0.88,
                         adapt_exc_ns=1.10, tonic_exc=0.43, amp_d0_um=35.0, amp_uv=71.0, axon_reach_um=16.8,
                         ib_frac=0.15, ib_plat_pa=230.0, ib_tau_dur_ms=600.0, ib_gn_thr=2.50)),
    ("n2_s03_ib235", dict(synapses_per_neuron=153.374389, long_exc_frac=0.433293, length_inh_um=87.331121,
                          w_ee_ns=1.2815, w_ei_ns=2.246372, w_ie_ns=4.182645, stp_ee_u=0.219738,
                          gaba_b_ratio=0.009942, nmda_ratio=0.948994, adapt_exc_ns=1.009662, tonic_exc=0.400317,
                          amp_d0_um=36.228428, amp_uv=71.725708, axon_reach_um=16.5,
                          ib_frac=0.15, ib_plat_pa=235.0, ib_tau_dur_ms=640.0, ib_gn_thr=2.65)),
)
NUDGE_RULE = dict(
    base="3 targeted bridge points between scratch winner S3_IB_220pA and Stage 1.8B's 12/19 arms a0_s3_ib260 and s03 "
         "(ib_plat_pa 220-235 pA, ib_tau_dur_ms 580-640 ms, ib_frac 0.14-0.15, axon_reach_um 16.5-16.8 um), calibrating "
         "only ib_gn_thr on wells=4 seed=0 using <=4 short 120 s quiet probes into median 1.4-3.8 bursts/min and rate <=4.0 Hz",
    eval="exact unchanged Stage 1.8B validation on wells=4 seed=0: full 19-row card (native=True) + 10-min alternating-pulse "
         "plasticity (off-first eligibility gate, then fused mult_istdp_het, rev_istdp_het, trip_istdp_het_ih)",
    unlock=None,
    cap_h=NUDGE_CAP_H,
)
PROTO_18A = dict(S17.PROTO_17A)
SMOKE_18A = dict(S17.SMOKE_17A)
RULE = dict(
    pocket="Layer-5 intrinsically bursting dendritic plateaus (ib_frac 0.13-0.20, ib_plat_pa 220-310, ib_tau_dur_ms 550-950, "
           "ib_tau_s_ms 7000, ib_sahp_pa 50) over S3_IB_220pA's moderate 1x inhibition (w_ei 1.75-2.35, w_ie 4.1-5.2), "
           "milder faster adaptation (adapt_exc_ns 0.85-1.25, tau_adapt_ms 500), denser slower intra-cluster E tracts "
           "(synapses_per_neuron 130-175, long_exc_frac 0.36-0.56, long_exc_um 260, conduction 120 um/ms, delay_buckets 16, "
           "clusters=3, bridge=0.004), moderate axon_reach_um 14.5-17.5, and wider pickup amp_d0_um 32-38 (amp_uv 66-76, amp_min_uv 10)",
    stage18a="12 arms (4 anchors + 8 scrambled Sobol) on wells=1 seed=0; each arm first checks base w_ee_ns calm with ib_frac=0 "
             "(<=3 short 30 s checks, measuring NMDA gn_p98), then auto-calibrates ib_gn_thr on <=4 short 120 s quiet probes into "
             "1.4-3.8 bursts/min and rate <=4.2 Hz, then runs 20 s warm, 600 s quiet, 38x8 staggered 400 pC map (400 ms ISI), "
             "24 all-8 sweep, 16 rested single 400 pC; 7 invariants + responding penalty",
    stage18b="top 3 distinct arms (spacing>=0.15) on wells=4 seed=0: <=2 short 120 s 4-well ib_gn_thr verification probes into "
             "median 1.2-3.8 bursts/min, then exact unchanged full 19-row card (native=True) + 10-min alternating-pulse plasticity "
             "(off-first eligibility gate, then fused mult_istdp_het, rev_istdp_het, trip_istdp_het_ih)",
    unlock="at least 1 Stage 1.8B arm clears >=5 of 6 biophysical invariants (with tonic_e, pulses, local), has >=1 readable "
           "reply organoid with same>other on 400 pC replay, AND >=1 plasticity arm passes in >=2 eligible organoids (>=50% of eligible)",
    cap_h=BUDGET_H,
)


def init_w_ee(p: dict) -> float:
    w = 1.5172 * (135.0 / p["synapses_per_neuron"]) ** 0.75 * (p["w_ie_ns"] / 4.60) ** 0.55
    w *= (0.230644 / p["stp_ee_u"]) ** 0.30 * (0.795161 / p["nmda_ratio"]) ** 0.20
    return round(float(np.clip(w, 0.9, 2.8)), 4)


def params_of(u) -> dict:
    p = dict(BASE_FIXED)
    for x, (name, lo, hi, log) in zip(np.asarray(u, float), SPACE, strict=True):
        v = math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo))) if log else lo + x * (hi - lo)
        p[name] = round(float(v), 6)
    p["w_ee_ns"] = init_w_ee(p)
    p["ib_gn_thr"] = 1.75
    return p


def unit_of(p: dict) -> np.ndarray:
    vals = []
    for name, lo, hi, log in SPACE:
        v = min(max(float(p[name]), lo), hi)
        vals.append((math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) if log else (v - lo) / (hi - lo))
    return np.array(vals, float)


def configs_of(params: dict, wells: int, seed: int, model_override: dict | None = None) -> tuple:
    skip = ("amp_uv", "amp_d0_um", "axon_reach_um", "stp_ee_u", "stp_ee_rec_ms", "stp_ei_u", "stp_ei_fac_ms")
    cult = {k: v for k, v in params.items() if k not in skip}
    cult["clusters"] = int(round(params["clusters"]))
    cult["delay_buckets"] = int(round(params["delay_buckets"]))
    cult["stp_ee"] = (params["stp_ee_u"], params["stp_ee_rec_ms"], 0.0)
    cult["stp_ei"] = (params["stp_ei_u"], 200.0, params["stp_ei_fac_ms"])
    cult |= {"wells": wells, "seed": seed}
    if model_override:
        cult |= model_override
    mea = {"amp_uv": params["amp_uv"], "amp_d0_um": params["amp_d0_um"], "axon_reach_um": params["axon_reach_um"],
           "wells": wells, "seed": seed}
    return make_config_v2("fs_organoid_v2", **cult), make_mea_config("fs8_v2", **mea)


def arms_18a(n_sobol: int = 8, n_anchors: int = 4) -> list[dict]:
    arms = [{"name": n, "params": params_of(unit_of(BASE_FIXED | p))} for n, p in ANCHORS[:n_anchors]]
    if n_sobol > 0:
        u = qmc.Sobol(len(SPACE), scramble=True, seed=181).random(n_sobol)
        for i in range(n_sobol):
            arms.append({"name": f"s{i:02d}", "params": params_of(u[i])})
    return arms


def nudge_arms(n: int | None = None) -> list[dict]:
    items = NUDGE_ARMS if n is None else NUDGE_ARMS[:n]
    return [{"name": nm, "params": dict(BASE_FIXED) | dict(p)} for nm, p in items]


def next_ib_thr(thr: float, lo_t: float | None, hi_t: float | None, too_few: bool) -> tuple[float, float | None, float | None]:
    if too_few:
        hi_t = thr
        nxt = math.sqrt(lo_t * hi_t) if lo_t is not None else max(thr * 0.65, 0.25)
    else:
        lo_t = thr
        nxt = math.sqrt(lo_t * hi_t) if hi_t is not None else min(thr * 1.50, 12.0)
    return round(float(nxt), 4), lo_t, hi_t


def check_base_calm(name: str, params: dict, seed: int, cal: dict, model: dict, out: Path) -> tuple[float, float, list[dict]]:
    w = float(params["w_ee_ns"])
    trace = []
    gn_p98 = 4.2
    for _ in range(cal["base_tries"]):
        p = dict(params) | {"w_ee_ns": round(float(w), 4), "ib_frac": 0.0}
        g = Guard(f"base:{name}:{w:.2f}", out / "heartbeat")
        ccfg, mcfg = configs_of(p, wells=1, seed=seed, model_override=model)
        dev = SimulatedBiocomputer(ccfg, mcfg, keep_raster=False)
        for _ in range(int(round(cal["base_warm_s"] * 1000.0 / cal["chunk_ms"]))):
            dev.step(cal["chunk_ms"])
        n_steps = int(round(cal["base_s"] * 1000.0 / cal["chunk_ms"]))
        tot_ch, gns = 0, []
        exc_m = dev.culture.excitatory
        exc_cpu = exc_m.cpu()
        nmda_norm = dev.culture.constants()["nmda_norm"]
        counts = torch.zeros(dev.culture.n, dtype=torch.int64)
        for k in range(n_steps):
            if clv.stop_requested():
                raise clv.Stopped(f"base:{name} at step {k}/{n_steps}")
            b = dev.step(cal["chunk_ms"])
            tot_ch += len(b.channels)
            counts += torch.from_numpy(dev.oracle_counts.astype(np.int64))
            gn = ((dev.culture.nmda_a - dev.culture.nmda_b) * nmda_norm).clamp_min(0.0)[exc_m]
            gns.append(float(torch.quantile(gn, 0.98)))
            if g.due():
                g.check(bool(torch.isfinite(dev.culture.v).all()), "culture.v has NaN/Inf")
                g.beat(k, n_steps, phase="base")
        rt = tot_ch / (8.0 * cal["base_s"])
        exc_mean = float(counts[exc_cpu].float().mean() / cal["base_s"])
        gn_p98 = float(np.median(gns)) if gns else 4.2
        trace.append({"w_ee": round(float(w), 4), "rate_hz": round(rt, 3), "exc_mean": round(exc_mean, 3),
                      "gn_p98": round(gn_p98, 3)})
        if not model and (rt > 5.0 or exc_mean > 2.0):
            w = max(w * 0.85, 0.6)
        elif not model and exc_mean < 0.15:
            w = min(w * 1.12, 3.2)
        else:
            break
    return round(float(w), 4), gn_p98, trace


def probe_ib(name: str, params: dict, thr: float, wells: int, seed: int, cal: dict, model: dict, out: Path) -> dict:
    p = dict(params) | {"ib_gn_thr": round(float(thr), 4)}
    g = Guard(f"ib:{name}:{thr:.2f}", out / "heartbeat")
    ccfg, mcfg = configs_of(p, wells=wells, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg, keep_raster=False)
    for _ in range(int(round(cal["warm_s"] * 1000.0 / cal["chunk_ms"]))):
        dev.step(cal["chunk_ms"])
    chk = None if (model or wells > 1) else cal.get("check_s")
    tq, cq, counts, rej = S1.step_collect(dev, cal["quiet_s"], cal["chunk_ms"], g, f"ib_{name}", "cal",
                                          chk, None if chk is None else S15.REJECT)
    if rej is not None:
        return {"ib_gn_thr": round(float(thr), 4), "rejected": rej, "bm": None, "rate_hz": rej.get("rate_hz")}
    dist = S.pair_dist(BR.model_xy())
    bms, rts, bmss, bhzs, grps = [], [], [], [], []
    for wi in range(wells):
        m = (cq >= 8 * wi) & (cq < 8 * wi + 8)
        q = TC.measures(tq[m], cq[m] - 8 * wi, cal["quiet_s"], dist)
        lab = S.quiet_labels(tq[m] / 1000.0, cq[m] - 8 * wi, cal["quiet_s"])
        bms.append(float(q["bursts_min"]))
        rts.append(float(q["rate_hz"]))
        if q.get("burst_ms") is not None:
            bmss.append(float(q["burst_ms"]))
        if q.get("burst_hz") is not None:
            bhzs.append(float(q["burst_hz"]))
        grps.append(int(len(np.unique(lab[lab >= 0]))))
    qe = dev.culture.firing_quantiles(counts, cal["quiet_s"])["exc"]
    return {"ib_gn_thr": round(float(thr), 4), "rejected": None, "bm": round(float(np.median(bms)), 3),
            "rate_hz": round(float(np.median(rts)), 3), "exc_med": round(float(qe["median"]), 3),
            "burst_ms": round(float(np.median(bmss)), 1) if bmss else None,
            "burst_hz": round(float(np.median(bhzs)), 1) if bhzs else None,
            "bms": [round(x, 2) for x in bms], "grps": grps, "n_grp2": sum(x >= 2 for x in grps)}


def calibrate_ib(name: str, params: dict, seed: int, cal: dict, model: dict, out: Path) -> tuple[dict, dict]:
    w_cal, gn_p98, base_trace = check_base_calm(name, params, seed, cal, model, out)
    p = dict(params) | {"w_ee_ns": w_cal}
    thr = round(float(np.clip(0.42 * gn_p98, 0.4, 8.0)), 4)
    lo_t, hi_t = None, None
    trace = []
    for _ in range(cal["max_probes"]):
        r = probe_ib(name, p, thr, 1, seed, cal, model, out)
        trace.append(r)
        if r["rejected"] is None and cal["bm_lo"] <= r["bm"] <= cal["bm_hi"] and r["rate_hz"] <= cal["rt_hi"]:
            return p | {"ib_gn_thr": r["ib_gn_thr"]}, {"base": base_trace, "ib": trace}
        too_few = r["rejected"] is None and r["bm"] < cal["bm_lo"] and r["rate_hz"] <= cal["rt_hi"]
        thr, lo_t, hi_t = next_ib_thr(thr, lo_t, hi_t, too_few)
        if any(abs(thr - prev["ib_gn_thr"]) / max(prev["ib_gn_thr"], 1e-6) < 0.02 for prev in trace):
            break
        if any(abs(thr - prev["ib_gn_thr"]) / max(prev["ib_gn_thr"], 1e-6) < 0.02 for prev in trace):
            break
    ok = [r for r in trace if r["rejected"] is None and r["rate_hz"] <= cal["rt_hi"] * 1.25]
    pos = [r for r in ok if r["bm"] > 0.0]
    pool = pos or ok or trace
    best = min(pool, key=lambda r: abs((r["bm"] if r["bm"] is not None else 50.0) - 2.4))
    return p | {"ib_gn_thr": best["ib_gn_thr"]}, {"base": base_trace, "ib": trace}


def stem_18a(arm: dict, seed: int, cal: dict, pz: dict, model: dict) -> str:
    return job_key(f"s18a_{arm['name']}", {"params": arm["params"], "seed": seed, "cal": cal, "proto": pz, "model": model})


def eval_18a(job: tuple) -> dict:
    arm, seed, cal, pz, model, out = job
    name, base_params = arm["name"], arm["params"]
    stem = stem_18a(arm, seed, cal, pz, model)
    path = Path(out) / "jobs" / f"{stem}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    params, trace = calibrate_ib(name, base_params, seed, cal, model, Path(out))
    g = Guard(f"s18a:{name}", Path(out) / "heartbeat")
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
    map_ev = [([e], pz["map_pc"]) for _ in range(pz["map_stims"]) for e in S17.MAP_ORDER]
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


def _safe_18a(job):
    try:
        return eval_18a(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def pick_top_18(rows: list[dict], k: int = 3, min_dist: float = 0.15) -> list[dict]:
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


def eval_18b_cal(job: tuple) -> dict:
    arm, seed, cal, model, out = job
    name, params = arm["name"], arm["params"]
    stem = job_key(f"s18b_cal_{name}", {"params": params, "seed": seed, "cal": cal, "model": model})
    path = Path(out) / "jobs" / f"{stem}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    thr = float(params["ib_gn_thr"])
    lo_t, hi_t = None, None
    trace = []
    for _ in range(cal["max_probes"]):
        r = probe_ib(name, params, thr, 4, seed, cal, model, Path(out))
        trace.append(r)
        if r["rejected"] is None and cal["bm_lo"] <= r["bm"] <= cal["bm_hi"] and r["rate_hz"] <= cal["rt_hi"]:
            break
        too_few = r["rejected"] is None and r["bm"] < cal["bm_lo"] and r["rate_hz"] <= cal["rt_hi"]
        thr, lo_t, hi_t = next_ib_thr(thr, lo_t, hi_t, too_few)
        if any(abs(thr - prev["ib_gn_thr"]) / max(prev["ib_gn_thr"], 1e-6) < 0.02 for prev in trace):
            break
    best = min(trace, key=lambda r: (
        0 if (r["rejected"] is None and cal["bm_lo"] <= r["bm"] <= cal["bm_hi"] and r["rate_hz"] <= cal["rt_hi"]) else 1,
        -(r.get("n_grp2") or 0), abs((r["bm"] if r["bm"] is not None else 50.0) - 2.4)))
    res = {"name": name, "stem": stem, "params": dict(params) | {"ib_gn_thr": best["ib_gn_thr"]},
           "cal_trace": trace, "wall_s": round(time.time() - t0, 1)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return res


def _safe_18b_cal(job):
    try:
        return eval_18b_cal(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def eval_18b_card(job: tuple) -> dict:
    arm, seed, pz, sweep, replay, model, out = job
    name, params = arm["name"], arm["params"]
    stem = job_key(f"s18b_card_{name}", {"params": params, "seed": seed, "proto": pz, "sweep": sweep,
                                         "replay_n": len(replay), "model": model})
    jobs_dir = Path(out) / "jobs"
    jpath, npz_p = jobs_dir / f"{stem}.json", jobs_dir / f"{stem}.npz"
    s_p, r_p = jobs_dir / f"{stem}.single.npz", jobs_dir / f"{stem}.replay.npz"
    if jpath.exists() and npz_p.exists() and s_p.exists() and r_p.exists():
        return json.loads(jpath.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"s18b_card:{name}", Path(out) / "heartbeat")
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


def _safe_18b_card(job):
    try:
        return eval_18b_card(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def eval_18b_plast(job: tuple) -> dict:
    arm, plast_name, plast_cfg, seed, pz, model, out = job
    name, params = arm["name"], arm["params"]
    stem = job_key(f"s18b_plast_{name}_{plast_name}", {"params": params, "plast": plast_cfg, "seed": seed, "proto": pz, "model": model})
    path = Path(out) / "jobs" / f"{stem}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"s18b_plast:{name}:{plast_name}", Path(out) / "heartbeat")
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
    pre_e, post_e = c.excitatory[c.pre], c.excitatory[c.post]
    ee_m, ie_m = pre_e & post_e, (~pre_e) & post_e
    ee0 = float(c.w[ee_m].mean()) if ee_m.any() else 1.0
    ie0 = float(c.w[ie_m].mean()) if ie_m.any() else 1.0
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
    weights = {"ee_ratio": round(float(c.w[ee_m].mean()) / max(ee0, 1e-9), 4) if ee_m.any() else 1.0,
               "ie_ratio": round(float(c.w[ie_m].mean()) / max(ie0, 1e-9), 4) if ie_m.any() else 1.0}
    res = {"name": name, "plast": plast_name, "stem": stem, "seed": seed, "runaway": runaway, "weights": weights,
           "wells": wells, "wall_s": round(time.time() - t0, 1)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return res


def _safe_18b_plast(job):
    try:
        return eval_18b_plast(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def run_18b_block(top: list[dict], out: Path, w_1b: int, smoke: bool, score_only: bool, model: dict,
                  cap_h: float = BUDGET_H, spent_h: float = 0.0, track_budget: bool = True,
                  cal_override: dict | None = None) -> dict:
    cal_b = dict(cal_override) if cal_override is not None else (dict(SMOKE_CAL_18B) if smoke else dict(CAL_18B))
    p1b_c = dict(S1.SMOKE_1B_CARD) if smoke else dict(S1.PROTO_1B_CARD)
    p1b_p = dict(S1.SMOKE_1B_PLAST) if smoke else dict(S1.PROTO_1B_PLAST)
    sweep = [80, 160, 300, 450] if smoke else S.real_sweep(p1b_c["per_charge"])
    replay = S.real_replay(RG.SMOKE_REPLAY["blocks"], RG.SMOKE_REPLAY["cap"]) if smoke else S.real_replay(RG.REPLAY["blocks"], RG.REPLAY["cap"])
    cal_jobs = [(r, 0, cal_b, model, out) for r in top]
    if score_only:
        cal_rows = []
        for r in top:
            st = job_key(f"s18b_cal_{r['name']}", {"params": r["params"], "seed": 0, "cal": cal_b, "model": model})
            if (out / "jobs" / f"{st}.json").exists():
                cal_rows.append(json.loads((out / "jobs" / f"{st}.json").read_text()))
    else:
        cal_rows = S1.run_pool(_safe_18b_cal, cal_jobs, w_1b)
    by_cal = {r["name"]: r for r in cal_rows}
    cal_top = [by_cal[r["name"]] for r in top if r["name"] in by_cal]
    c_jobs = [(r, 0, p1b_c, sweep, replay, model, out) for r in cal_top]
    c_rows = [] if score_only else S1.run_pool(_safe_18b_card, c_jobs, w_1b)
    if score_only:
        for r in cal_top:
            st = job_key(f"s18b_card_{r['name']}", {"params": r["params"], "seed": 0, "proto": p1b_c, "sweep": sweep,
                                                    "replay_n": len(replay), "model": model})
            if (out / "jobs" / f"{st}.json").exists():
                c_rows.append(json.loads((out / "jobs" / f"{st}.json").read_text()))
    by_c = {r["name"]: r for r in c_rows}
    c_rows = [by_c[r["name"]] for r in cal_top if r["name"] in by_c]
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
    off_jobs = [(r, "off", S1.PLAST_ARMS["off"], 0, p1b_p, model, out) for r in cal_top]
    off_rows = [] if score_only else S1.run_pool(_safe_18b_plast, off_jobs, w_1b)
    if score_only:
        for r in cal_top:
            st = job_key(f"s18b_plast_{r['name']}_off", {"params": r["params"], "plast": S1.PLAST_ARMS["off"], "seed": 0,
                                                         "proto": p1b_p, "model": model})
            if (out / "jobs" / f"{st}.json").exists():
                off_rows.append(json.loads((out / "jobs" / f"{st}.json").read_text()))
    off_by = {r["name"]: r for r in off_rows}
    off_rows = [off_by[r["name"]] for r in cal_top if r["name"] in off_by]
    elig_top = [r for r in cal_top if r["name"] in off_by
                and (smoke or S1.score_plast(off_by[r["name"]], off_by[r["name"]])["eligible"] >= 2)]
    act_rows = []
    if score_only:
        for r in cal_top:
            for pn, pc in S1.PLAST_ARMS.items():
                if pn == "off":
                    continue
                st = job_key(f"s18b_plast_{r['name']}_{pn}", {"params": r["params"], "plast": pc, "seed": 0, "proto": p1b_p, "model": model})
                if (out / "jobs" / f"{st}.json").exists():
                    act_rows.append(json.loads((out / "jobs" / f"{st}.json").read_text()))
    else:
        ordered = sorted(elig_top, key=lambda r: (
            cards[r["name"]]["invariants"]["core_ok"], cards[r["name"]]["reply_ok"],
            cards[r["name"]]["invariants"]["passed"],
            S1.score_plast(off_by[r["name"]], off_by[r["name"]])["eligible"]), reverse=True)
        for r in ordered:
            cur_h = spent_h + sum(float(x.get("wall_s", 0.0)) for x in cal_rows + c_rows + off_rows + act_rows) / 3600.0
            if cur_h >= cap_h:
                break
            act_jobs = [(r, pn, pc, 0, p1b_p, model, out) for pn, pc in S1.PLAST_ARMS.items() if pn != "off"]
            act_rows.extend(S1.run_pool(_safe_18b_plast, act_jobs, w_1b))
    by_act = {(r["name"], r["plast"]): r for r in act_rows}
    act_rows = [by_act[(r["name"], pn)] for r in cal_top for pn in S1.PLAST_ARMS if pn != "off" and (r["name"], pn) in by_act]
    p_rows = off_rows + act_rows
    phase_b_h = sum(float(r.get("wall_s", 0.0)) for r in cal_rows + c_rows + p_rows) / 3600.0
    used_h = S1.add_budget(out, cal_rows + c_rows + p_rows) if track_budget else round(spent_h + phase_b_h, 3)
    by_np = {(r["name"], r["plast"]): r for r in p_rows}
    plast_scores = {}
    for r in cal_top:
        n = r["name"]
        if (n, "off") in by_np:
            off_r = by_np[(n, "off")]
            plast_scores[n] = {"off_eligible": S1.score_plast(off_r, off_r)["eligible"],
                               "off_quads": sum(w["quad"] is not None for w in off_r["wells"])} | {
                pn: S1.score_plast(off_r, by_np[(n, pn)]) | {"weights": by_np[(n, pn)].get("weights")}
                for pn in S1.PLAST_ARMS if pn != "off" and (n, pn) in by_np}
    unlock_arms = [n for n in cards if cards[n]["invariants"]["core_ok"] and cards[n]["reply_ok"]
                   and any(isinstance(s, dict) and s.get("ok") for s in (plast_scores.get(n) or {}).values())]
    cal_out = {r["name"]: {"w_ee_ns": r["params"]["w_ee_ns"], "ib_gn_thr": r["params"]["ib_gn_thr"],
                           "cal_trace": r["cal_trace"]} for r in cal_top}
    return {"picked": [r["name"] for r in cal_top], "calibration": cal_out, "gpu_h": round(phase_b_h, 3),
            "used_h": round(used_h, 3), "cards": cards, "plasticity": plast_scores,
            "unlock": {"pass": bool(unlock_arms), "arms": unlock_arms},
            "sweep_sha256": hashlib.sha256(json.dumps(sweep).encode()).hexdigest()[:16]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/stage18_v2")
    ap.add_argument("--phase", choices=("18a", "18b", "all", "nudge"), default="all")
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
        top_n = nudge_arms(1 if a.smoke else None)
        blk = run_18b_block(top_n, out, min(a.workers, 2), a.smoke, a.score_only, model,
                            cap_h=NUDGE_CAP_H, spent_h=0.0, track_budget=False, cal_override=cal_n)
        n_rule = NUDGE_RULE | {"unlock": RULE["unlock"]}
        res_n = {"rule": n_rule, "picked": blk["picked"], "calibration": blk["calibration"],
                 "gpu_h": blk["gpu_h"], "cards": blk["cards"], "plasticity": blk["plasticity"],
                 "unlock": blk["unlock"], "sweep_sha256": blk["sweep_sha256"]}
        (out / "stage18b_nudge.json").write_text(json.dumps(res_n, indent=1, default=str))
        print(json.dumps({"phase": "nudge", "picked": res_n["picked"], "gpu_h": res_n["gpu_h"],
                          "card_inside": {k: v["verdict"]["inside"] for k, v in blk["cards"].items()},
                          "card_inv": {k: v["invariants"]["passed"] for k, v in blk["cards"].items()},
                          "core_ok": {k: v["invariants"]["core_ok"] for k, v in blk["cards"].items()},
                          "reply_ok": {k: v["reply_ok"] for k, v in blk["cards"].items()},
                          "plast_ok": {k: [pn for pn, s in v.items() if isinstance(s, dict) and s.get("ok")] for k, v in blk["plasticity"].items()},
                          "unlock": res_n["unlock"]}), flush=True)
        return
    cal = dict(SMOKE_CAL) if a.smoke else dict(CAL_18A)
    p18a = dict(SMOKE_18A) if a.smoke else dict(PROTO_18A)
    arms = arms_18a(n_sobol=1 if a.smoke else 8, n_anchors=1 if a.smoke else 4)
    jobs_a = [(arm, 0, cal, p18a, model, out) for arm in arms]
    if a.score_only:
        rows_a = [json.loads(p.read_text()) for arm in arms
                  if (p := out / "jobs" / f"{stem_18a(arm, 0, cal, p18a, model)}.json").exists()]
    else:
        rows_a = S1.run_pool(_safe_18a, jobs_a, a.workers)
    by_a = {r["name"]: r for r in rows_a}
    rows_a = [by_a[arm["name"]] for arm in arms if arm["name"] in by_a]
    used_h = S1.add_budget(out, rows_a)
    phase_h = sum(float(r.get("wall_s", 0.0)) for r in rows_a) / 3600.0
    ranked = S1.rank_rows(rows_a)
    s18a = {"rule": RULE, "cal": cal, "proto": p18a, "arms": len(rows_a),
            "rejected": sum(bool(r.get("rejected")) for r in rows_a),
            "quads": sum(bool((r.get("map") or {}).get("quad")) for r in rows_a),
            "gpu_h": round(phase_h, 3),
            "top10": [{"name": r["name"], "invariants": r["invariants"], "quantiles": r.get("quantiles"),
                       "quiet": r.get("quiet"), "map": r.get("map"), "pulses": r.get("pulses"),
                       "neuron_reply": r.get("neuron_reply"), "params": r["params"]} for r in ranked[:10]],
            "rows": rows_a}
    (out / "stage18a.json").write_text(json.dumps(s18a, indent=1, default=str))
    print(json.dumps({"phase": "18a", "arms": len(rows_a), "rejected": s18a["rejected"], "quads": s18a["quads"],
                      "best": [(r["name"], r["invariants"]["passed"], r["invariants"]["penalty"]) for r in ranked[:5]],
                      "gpu_h": round(used_h, 3)}), flush=True)
    if a.phase in ("18b", "all") and (a.score_only or S1.add_budget(out, []) < BUDGET_H):
        top = pick_top_18(rows_a, 1 if a.smoke else 3, 0.15)
        if not top:
            print(json.dumps({"phase": "18b", "status": "no non-rejected arms"}), flush=True)
            return
        blk = run_18b_block(top, out, min(a.workers, 2), a.smoke, a.score_only, model, cap_h=BUDGET_H, spent_h=phase_h)
        res_18b = {"rule": RULE, "picked": blk["picked"], "calibration": blk["calibration"], "gpu_h": blk["gpu_h"],
                   "total_gpu_h": round(phase_h + blk["gpu_h"], 3), "cards": blk["cards"],
                   "plasticity": blk["plasticity"], "unlock": blk["unlock"],
                   "sweep_sha256": blk["sweep_sha256"]}
        (out / "stage18b.json").write_text(json.dumps(res_18b, indent=1, default=str))
        print(json.dumps({"phase": "18b", "picked": res_18b["picked"], "gpu_h": blk["used_h"],
                          "card_inside": {k: v["verdict"]["inside"] for k, v in blk["cards"].items()},
                          "card_inv": {k: v["invariants"]["passed"] for k, v in blk["cards"].items()},
                          "reply_ok": {k: v["reply_ok"] for k, v in blk["cards"].items()},
                          "plast_ok": {k: [pn for pn, s in v.items() if isinstance(s, dict) and s.get("ok")] for k, v in blk["plasticity"].items()},
                          "unlock": res_18b["unlock"]}), flush=True)


if __name__ == "__main__":
    main()
