from __future__ import annotations

import argparse
import hashlib
import json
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
import refit_grouped as RG  # noqa: E402
import stage1_v2 as S1  # noqa: E402
import stage15_v2 as S15  # noqa: E402
import structure_organoid as S  # noqa: E402
import twin_card as TC  # noqa: E402

from biocompute.culture.organoid_v2 import make_config_v2  # noqa: E402
from biocompute.device import SimulatedBiocomputer  # noqa: E402
from biocompute.mea.electrodes import make_mea_config  # noqa: E402
from biocompute.runguard import Guard, job_key  # noqa: E402

BUDGET_H = 3.5
SEEDS = (0, 1)
BASE_19 = dict(
    clusters=3,
    bridge=0.004,
    synapses_per_neuron=150.0,
    long_exc_frac=0.52,
    long_exc_um=260.0,
    length_um=60.0,
    length_inh_um=90.0,
    conduction_um_per_ms=100.0,
    delay_buckets=18,
    tau_ampa_ms=3.55,
    w_ee_ns=1.45,
    w_ei_ns=3.9,
    w_ie_ns=7.0,
    w_ii_ns=3.0,
    w_spread=1.05,
    stp_ee_u=0.40,
    stp_ee_rec_ms=200.0,
    stp_ei_u=0.14,
    stp_ei_fac_ms=80.0,
    stp_ie_u=0.16,
    stp_ie_rec_ms=180.0,
    nmda_ratio=0.22,
    gaba_b_ratio=0.006,
    tau_gaba_b_rise_ms=20.0,
    tau_gaba_b_ms=138.0,
    adapt_exc_ns=1.18,
    adapt_inh_ns=1.20,
    tau_adapt_ms=440.0,
    refractory_exc_ms=6.5,
    refractory_inh_ms=4.2,
    v_reset_exc_mv=-62.0,
    tonic_exc=0.422,
    tonic_inh=0.28,
    tonic_spread=0.16,
    noise_mv=3.1,
    amp_d0_um=41.0,
    amp_uv=75.0,
    axon_reach_um=15.2,
    axon_term_um=40.0,
    inh_reach_scale=1.0,
    ib_frac=0.26,
    ib_gn_thr=0.045,
    ib_plat_pa=460.0,
    ib_sahp_pa=90.0,
    ib_tau_d_ms=500.0,
    ib_tau_dur_ms=850.0,
    ib_tau_s_ms=16000.0,
    ib_mg_gate=True,
    ib_gb_shunt=40.0,
    ib_self_kick=0.0,
)
ARMS = (
    ("m2_r152", dict(BASE_19)),
    ("m1_r155", dict(BASE_19) | dict(tau_adapt_ms=380.0, adapt_exc_ns=1.22, tonic_exc=0.418, ib_frac=0.25,
                                     ib_plat_pa=450.0, ib_tau_dur_ms=800.0, ib_gb_shunt=38.0, ib_gn_thr=0.044,
                                     axon_reach_um=15.5)),
)
PLAST_ARMS_19 = {
    "off": dict(S1.PLAST_ARMS["off"]),
    "mult_istdp_g": {"rule": "pair", "stdp_scale": 0.05, "multiplicative": True, "istdp_eta": 0.0025,
                     "het_beta": 1e-3, "ih_eta": 0.0, "ih_max": 0.0},
    "rev_istdp_g": {"rule": "reversed", "stdp_scale": 0.50, "multiplicative": False, "istdp_eta": 0.0025,
                    "het_beta": 1e-3, "ih_eta": 0.0, "ih_max": 0.0},
    "mult_istdp_het": dict(S1.PLAST_ARMS["mult_istdp_het"]),
    "rev_istdp_het": dict(S1.PLAST_ARMS["rev_istdp_het"]),
    "trip_istdp_het_ih": dict(S1.PLAST_ARMS["trip_istdp_het_ih"]),
}
ACTIVE_ORDER = ("mult_istdp_g", "rev_istdp_g", "mult_istdp_het", "rev_istdp_het", "trip_istdp_het_ih")
RULE = dict(
    pocket="Mg2+/GABA-B gated Layer-5 IB plateaus (3e0ad59: ib_mg_gate=True, ib_gb_shunt=38-40, ib_self_kick=0, "
           "ib_tau_d_ms=500, ib_tau_s_ms=16000) + terminal-free MEA axon recruitment (49df656: axon_term_um=40.0, "
           "inh_reach_scale=1.0, axon_reach_um=15.2-15.5) + strong balanced inhibition (w_ei=3.9, w_ie=7.0, gaba_b=0.006) "
           "+ moderate adaptation (tau_adapt_ms=380-440) + tight tonic heterogeneity (tonic_spread=0.16)",
    eval="2 fixed arms (m2_r152, m1_r155) evaluated across BOTH seed=0 and unseen seed=1 (wells=4 per seed = 8 organoids/arm, "
         "zero retuning) on exact unchanged 19-row PROTO_1B_CARD (native=True) + exact unchanged 10-min PROTO_1B_PLAST "
         "with per-minute weight traces (off-first gate, then mult_istdp_g, rev_istdp_g at istdp_eta=0.0025 scaled for w_ie=7.0, "
         "and unchanged S1.PLAST_ARMS at istdp_eta=0.01 within the 3.5 GPU-h cap)",
    unlock="at least 1 arm clears core_ok=True and reply_ok=True on seed=0, unseen seed=1, AND pooled 8 organoids, AND at least "
           "1 active plasticity rule passes score_plast (ok=True: >=2 eligible and >=50% passing, 0 runaways, 0 takeovers) "
           "on BOTH pooled 8 organoids and unseen seed=1 with real E->E turnover (ee_gt10>=0.05) and bounded ie_ratio<=2.0",
    cap_h=BUDGET_H,
)


def arms_19(n: int | None = None) -> list[dict]:
    items = ARMS if n is None else ARMS[:n]
    return [{"name": nm, "params": dict(p)} for nm, p in items]


def configs_of(params: dict, wells: int, seed: int, model_override: dict | None = None) -> tuple:
    mea_keys = ("amp_uv", "amp_d0_um", "axon_reach_um", "axon_term_um", "inh_reach_scale", "stim_mode")
    stp_keys = ("stp_ee_u", "stp_ee_rec_ms", "stp_ei_u", "stp_ei_fac_ms", "stp_ie_u", "stp_ie_rec_ms")
    cult = {k: v for k, v in params.items() if k not in mea_keys and k not in stp_keys}
    cult["clusters"] = int(round(params["clusters"]))
    cult["delay_buckets"] = int(round(params["delay_buckets"]))
    cult["stp_ee"] = (params["stp_ee_u"], params["stp_ee_rec_ms"], 0.0)
    cult["stp_ei"] = (params["stp_ei_u"], 200.0, params["stp_ei_fac_ms"])
    cult["stp_ie"] = (params["stp_ie_u"], params["stp_ie_rec_ms"], 20.0)
    cult["stp_ii"] = (params["stp_ie_u"], params["stp_ie_rec_ms"], 20.0)
    cult |= {"wells": wells, "seed": seed}
    if model_override:
        cult |= model_override
    mea = {k: params[k] for k in mea_keys if k in params} | {"wells": wells, "seed": seed}
    return make_config_v2("fs_organoid_v2", **cult), make_mea_config("fs8_v2", **mea)


def card_stem(arm: dict, seed: int, pz: dict, sweep: list, replay: list, model: dict) -> str:
    return job_key(f"s19_card_{arm['name']}_s{seed}",
                   {"params": arm["params"], "seed": seed, "proto": pz, "sweep": sweep, "replay_n": len(replay), "model": model})


def plast_stem(arm: dict, plast_name: str, plast_cfg: dict, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"s19_plast_{arm['name']}_s{seed}_{plast_name}",
                   {"params": arm["params"], "plast": plast_cfg, "seed": seed, "proto": pz, "model": model})


def eval_19_card(job: tuple) -> dict:
    arm, seed, pz, sweep, replay, model, out = job
    name, params = arm["name"], arm["params"]
    stem = card_stem(arm, seed, pz, sweep, replay, model)
    path = Path(out) / "jobs" / f"{stem}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"s19c:{name}:s{seed}", Path(out) / "heartbeat")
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
    jobs_dir = Path(out) / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(jobs_dir / f"{stem}.npz", quiet_t_ms=tq, quiet_ch=cq, sweep_t_ms=ts, sweep_ch=cs,
                        sweep_start_ms=float(st_s[0]) if len(st_s) else 0.0, stim_ms=st_s, charges=q_s)
    np.savez_compressed(jobs_dir / f"{stem}.single.npz", single_t_ms=t1, single_ch=c1, single_stim_ms=st_1,
                        single_e=e_1, single_charges=q_1)
    np.savez_compressed(jobs_dir / f"{stem}.replay.npz", replay_t_ms=tr, replay_ch=cr, replay_stim_ms=st_r,
                        replay_e=e_r, replay_q=q_r)
    nreply = {"all8": S1.summarize_nbins(nb_s, q_s), "single": S1.summarize_nbins(nb_1, q_1)}
    res = {"name": name, "stem": stem, "params": params, "seed": seed, "quantiles": quant, "neuron_reply": nreply,
           "wall_s": round(time.time() - t0, 1)}
    path.write_text(json.dumps(res, indent=1))
    return res


def _safe_19_card(job):
    try:
        return eval_19_card(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def eval_19_plast(job: tuple) -> dict:
    arm, plast_name, plast_cfg, seed, pz, model, out = job
    name, params = arm["name"], arm["params"]
    stem = plast_stem(arm, plast_name, plast_cfg, seed, pz, model)
    path = Path(out) / "jobs" / f"{stem}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"s19p:{name}:s{seed}:{plast_name}", Path(out) / "heartbeat")
    ccfg, mcfg = configs_of(params, wells=4, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg)
    c = dev.culture
    for _ in range(int(round(pz["warm_s"] * 1000.0 / pz["chunk_ms"]))):
        dev.step(pz["chunk_ms"])
    _, cr, counts, _ = S1.step_collect(dev, pz["rest_s"], pz["chunk_ms"], g, stem, "rest")
    targets = (counts.float() / pz["rest_s"]).clamp_min(D.FLOOR_HZ)
    rest_hz = [float(np.bincount(cr[(cr >= 8 * w) & (cr < 8 * w + 8)] - 8 * w, minlength=8).mean() / pz["rest_s"])
               for w in range(4)]
    map_ev = [([e], pz["charge_pc"]) for _ in range(pz["map_stims"]) for e in range(8)]
    tm, cm, stm, em, _, _, _ = S1.deliver_v2(dev, map_ev, 2.0, pz["map_isi_ms"], pz["pulse_gap_ms"], pz["map_isi_ms"],
                                             g, stem, "map")
    quads = []
    for w in range(4):
        chans = list(range(8 * w, 8 * w + 8))
        G, SE = D.map_gains(tm, cm, stm, em, chans)
        quads.append(D.choose_quad(G, SE))
    pre_e, post_e = c.excitatory[c.pre], c.excitatory[c.post]
    ee_m, ie_m = pre_e & post_e, (~pre_e) & post_e
    w_ee0 = c.w[ee_m].clone()
    w_ie0 = c.w[ie_m].clone()
    ee0 = float(w_ee0.mean()) if ee_m.any() else 1.0
    ie0 = float(w_ie0.mean()) if ie_m.any() else 1.0
    c.plasticity = S1.make_v2_rules(plast_cfg, c, targets)
    n_slots = int(round(pz["task_s"] * 1000.0 / pz["slot_ms"]))
    slots_per_min = max(1, int(round(pz["minute_s"] * 1000.0 / pz["slot_ms"])))
    et, ec, st_t, st_k, mtrace = [], [], [], [], []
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
            dev.stimulate(arr, np.r_[np.zeros(n), np.full(n, pz["pulse_gap_ms"])],
                          np.full(2 * n, pz["charge_pc"] / S1.F.MAX_PC))
        at = float(c.t_ms)
        b = dev.step(pz["slot_ms"])
        et.append(at + b.times_ms)
        ec.append(b.channels.astype(np.int16))
        if (i + 1) % slots_per_min == 0:
            we, wi = c.w[ee_m], c.w[ie_m]
            mtrace.append({
                "min": (i + 1) // slots_per_min,
                "ee_ratio": round(float(we.mean()) / max(ee0, 1e-9), 4) if ee_m.any() else 1.0,
                "ee_gt10": round(float(((we - w_ee0).abs() / w_ee0.clamp_min(1e-6) > 0.10).float().mean()), 4) if ee_m.any() else 0.0,
                "ie_ratio": round(float(wi.mean()) / max(ie0, 1e-9), 4) if ie_m.any() else 1.0,
                "ie_p99": round(float(torch.quantile(wi / w_ie0.clamp_min(1e-6), 0.99)), 2) if ie_m.any() else 1.0,
                "ie_cap": round(float((wi >= D.W_MAX_INH - 0.1).float().mean()), 5) if ie_m.any() else 0.0,
            })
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
        rec = {"well": w, "quad": q, "rest_hz": round(rest_hz[w], 4), "task_hz": round(task_hz, 4),
               "rate_ratio": round(ratio, 3)}
        if q is not None and len(st_t):
            dec = [8 * w + d for d in q["dec"]]
            mg = D.minute_gains(T, CH, st_t, st_k, dec, t_start, pz["minute_s"] * 1000.0, mins)
            tail = np.nanmean(mg[-min(3, mins):], axis=0)
            rec |= {"own": [round(float(tail[0, 0]), 3), round(float(tail[1, 1]), 3)],
                    "cross": [round(float(abs(tail[0, 1])), 3), round(float(abs(tail[1, 0])), 3)]}
        wells.append(rec)
    we, wi = c.w[ee_m], c.w[ie_m]
    weights = {
        "ee_ratio": round(float(we.mean()) / max(ee0, 1e-9), 4) if ee_m.any() else 1.0,
        "ee_gt10": round(float(((we - w_ee0).abs() / w_ee0.clamp_min(1e-6) > 0.10).float().mean()), 4) if ee_m.any() else 0.0,
        "ie_ratio": round(float(wi.mean()) / max(ie0, 1e-9), 4) if ie_m.any() else 1.0,
        "ie_p99": round(float(torch.quantile(wi / w_ie0.clamp_min(1e-6), 0.99)), 2) if ie_m.any() else 1.0,
        "ie_cap": round(float((wi >= D.W_MAX_INH - 0.1).float().mean()), 5) if ie_m.any() else 0.0,
    }
    res = {"name": name, "plast": plast_name, "stem": stem, "seed": seed, "runaway": runaway, "weights": weights,
           "minute_trace": mtrace, "wells": wells, "wall_s": round(time.time() - t0, 1)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return res


def _safe_19_plast(job):
    try:
        return eval_19_plast(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def merge_quantiles(rows: list[dict]) -> dict:
    out = {}
    for kind in ("exc", "inh"):
        qs = [r["quantiles"][kind] for r in rows if (r.get("quantiles") or {}).get(kind)]
        if qs:
            out[kind] = {k: round(float(np.mean([q[k] for q in qs])), 4) for k in qs[0]}
    return out


def merge_nreply(rows: list[dict]) -> dict:
    out = {}
    for part in ("all8", "single"):
        sub = {}
        for tag in ("small", "large", "all"):
            xs = [((r.get("neuron_reply") or {}).get(part) or {}).get(tag) for r in rows]
            xs = [x for x in xs if x]
            if xs:
                sub[tag] = {k: round(float(np.mean([x[k] for x in xs])), 4) for k in xs[0]}
        if sub:
            out[part] = sub
    return out


def score_card_group(rows: list[dict], out: Path, pz: dict, bands: dict) -> dict:
    stems = [r["stem"] for r in rows]
    npzs = [out / "jobs" / f"{s}.npz" for s in stems]
    sgls = [out / "jobs" / f"{s}.single.npz" for s in stems]
    rpls = [out / "jobs" / f"{s}.replay.npz" for s in stems]
    card = TC.model_card(npzs, sgls, pz["quiet_s"], (pz["gap_ms"], pz["gap_ms"]), bands, replays=rpls,
                         native=True, tail_ms=pz["replay_tail_ms"]) | {"quantiles": merge_quantiles(rows),
                                                                       "neuron_reply": merge_nreply(rows)}
    card["invariants"] = S1.card_invariants(card)
    card["reply_ok"] = S15.reply_ok_card(card)
    return card


def pool_plast_rows(rows: list[dict]) -> dict:
    wells = []
    for r in rows:
        for w in r["wells"]:
            wells.append(w | {"seed": r["seed"]})
    return {"runaway": any(r.get("runaway") for r in rows), "wells": wells}


def summarize_plast_seed(off_r: dict, act_r: dict) -> dict:
    sc = S1.score_plast(off_r, act_r)
    tr = act_r.get("minute_trace") or []
    return sc | {"weights": act_r.get("weights"), "ie_trace": [x["ie_ratio"] for x in tr]}


def summarize_plast_pooled(off_rows: list[dict], act_rows: list[dict]) -> dict:
    sc = S1.score_plast(pool_plast_rows(off_rows), pool_plast_rows(act_rows))
    ws = [r.get("weights") or {} for r in act_rows]
    agg_w = {
        "ee_ratio": round(float(np.mean([w.get("ee_ratio", 1.0) for w in ws])), 4),
        "ee_gt10": round(float(np.mean([w.get("ee_gt10", 0.0) for w in ws])), 4),
        "ie_ratio": round(float(np.mean([w.get("ie_ratio", 1.0) for w in ws])), 4),
        "ie_p99_max": round(float(max(w.get("ie_p99", 1.0) for w in ws)), 2),
        "ie_cap_max": round(float(max(w.get("ie_cap", 0.0) for w in ws)), 5),
    } if ws else {}
    return sc | {"weights": agg_w}


def plast_unlock_ok(pooled_s: dict | None, seed1_s: dict | None) -> bool:
    if not pooled_s or not seed1_s:
        return False
    w = pooled_s.get("weights") or {}
    return bool(pooled_s.get("ok") and seed1_s.get("ok")
                and float(w.get("ee_gt10", 0.0)) >= 0.05 and float(w.get("ie_ratio", 99.0)) <= 2.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/stage19_v2")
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
    p_card = dict(S1.SMOKE_1B_CARD) if a.smoke else dict(S1.PROTO_1B_CARD)
    p_plast = dict(S1.SMOKE_1B_PLAST) if a.smoke else dict(S1.PROTO_1B_PLAST)
    seeds = (0, 1)
    arms = arms_19(1 if a.smoke else None)
    sweep = [80, 160, 300, 450] if a.smoke else S.real_sweep(p_card["per_charge"])
    replay = (S.real_replay(RG.SMOKE_REPLAY["blocks"], RG.SMOKE_REPLAY["cap"]) if a.smoke
              else S.real_replay(RG.REPLAY["blocks"], RG.REPLAY["cap"]))
    c_jobs = [(arm, sd, p_card, sweep, replay, model, out) for arm in arms for sd in seeds]
    if a.score_only:
        c_rows = [json.loads(p.read_text()) for arm, sd, *_ in c_jobs
                  if (p := out / "jobs" / f"{card_stem(arm, sd, p_card, sweep, replay, model)}.json").exists()]
    else:
        c_rows = S1.run_pool(_safe_19_card, c_jobs, a.workers)
    by_cs = {(r["name"], r["seed"]): r for r in c_rows}
    c_rows = [by_cs[(arm["name"], sd)] for arm in arms for sd in seeds if (arm["name"], sd) in by_cs]
    bands = ({r["feature"]: r["real"] for r in json.loads((TC.OUT / "card.json").read_text())["features"] if r.get("real")}
             if (TC.OUT / "card.json").exists() else TC.real_side()[0])
    cards = {}
    for arm in arms:
        nm = arm["name"]
        arows = [by_cs[(nm, sd)] for sd in seeds if (nm, sd) in by_cs]
        if not arows:
            continue
        per_s = {f"seed{r['seed']}": score_card_group([r], out, p_card, bands) for r in arows}
        pooled = score_card_group(arows, out, p_card, bands) if len(arows) > 1 else per_s[f"seed{arows[0]['seed']}"]
        cards[nm] = per_s | {"pooled": pooled}
    off_jobs = [(arm, "off", PLAST_ARMS_19["off"], sd, p_plast, model, out) for arm in arms for sd in seeds]
    if a.score_only:
        off_rows = [json.loads(p.read_text()) for arm, pn, pc, sd, *_ in off_jobs
                    if (p := out / "jobs" / f"{plast_stem(arm, pn, pc, sd, p_plast, model)}.json").exists()]
    else:
        off_rows = S1.run_pool(_safe_19_plast, off_jobs, a.workers)
    by_off = {(r["name"], r["seed"]): r for r in off_rows}
    off_rows = [by_off[(arm["name"], sd)] for arm in arms for sd in seeds if (arm["name"], sd) in by_off]
    off_elig_pooled = {}
    for arm in arms:
        nm = arm["name"]
        orows = [by_off[(nm, sd)] for sd in seeds if (nm, sd) in by_off]
        off_elig_pooled[nm] = S1.score_plast(pool_plast_rows(orows), pool_plast_rows(orows))["eligible"] if orows else 0
    act_rows = []
    if a.score_only:
        for arm in arms:
            for pn in ACTIVE_ORDER:
                pc = PLAST_ARMS_19[pn]
                for sd in seeds:
                    p = out / "jobs" / f"{plast_stem(arm, pn, pc, sd, p_plast, model)}.json"
                    if p.exists():
                        act_rows.append(json.loads(p.read_text()))
    else:
        ordered = sorted(arms, key=lambda arm: (
            int(off_elig_pooled[arm["name"]] >= 2),
            int(cards.get(arm["name"], {}).get("pooled", {}).get("invariants", {}).get("core_ok", False)),
            off_elig_pooled[arm["name"]],
            cards.get(arm["name"], {}).get("pooled", {}).get("verdict", {}).get("inside", 0),
        ), reverse=True)
        for arm in ordered:
            nm = arm["name"]
            if not a.smoke and off_elig_pooled[nm] < 2:
                continue
            for pn in ACTIVE_ORDER:
                spent = sum(float(r.get("wall_s", 0.0)) for r in c_rows + off_rows + act_rows) / 3600.0
                if not a.smoke and spent >= BUDGET_H:
                    break
                jobs = [(arm, pn, PLAST_ARMS_19[pn], sd, p_plast, model, out) for sd in seeds]
                act_rows.extend(S1.run_pool(_safe_19_plast, jobs, a.workers))
    by_act = {(r["name"], r["plast"], r["seed"]): r for r in act_rows}
    act_rows = [by_act[(arm["name"], pn, sd)] for arm in arms for pn in ACTIVE_ORDER for sd in seeds
                if (arm["name"], pn, sd) in by_act]
    all_rows = c_rows + off_rows + act_rows
    gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
    used_h = round(S1.add_budget(out, all_rows), 3)
    plast_scores = {}
    for arm in arms:
        nm = arm["name"]
        orows = [by_off[(nm, sd)] for sd in seeds if (nm, sd) in by_off]
        if not orows:
            continue
        per_s = {}
        for r in orows:
            sd = r["seed"]
            sd_sc = {"off_eligible": S1.score_plast(r, r)["eligible"],
                     "off_quads": sum(w["quad"] is not None for w in r["wells"]),
                     "off_wells": [{k: w.get(k) for k in ("well", "rest_hz", "task_hz", "rate_ratio", "own", "cross")}
                                   for w in r["wells"]]}
            for pn in ACTIVE_ORDER:
                if (nm, pn, sd) in by_act:
                    sd_sc[pn] = summarize_plast_seed(r, by_act[(nm, pn, sd)])
            per_s[f"seed{sd}"] = sd_sc
        pooled = {"off_eligible": off_elig_pooled[nm],
                  "off_quads": sum(sum(w["quad"] is not None for w in r["wells"]) for r in orows)}
        for pn in ACTIVE_ORDER:
            arows = [by_act[(nm, pn, sd)] for sd in seeds if (nm, pn, sd) in by_act]
            if len(arows) == len(orows):
                pooled[pn] = summarize_plast_pooled(orows, arows)
        plast_scores[nm] = per_s | {"pooled": pooled}
    unlock_arms, unlock_unchanged = [], []
    for arm in arms:
        nm = arm["name"]
        c_arm = cards.get(nm) or {}
        if not all(c_arm.get(k, {}).get("invariants", {}).get("core_ok") and c_arm.get(k, {}).get("reply_ok")
                   for k in ("seed0", "seed1", "pooled")):
            continue
        p_arm = plast_scores.get(nm) or {}
        p_pool, p_s1 = p_arm.get("pooled") or {}, p_arm.get("seed1") or {}
        if any(plast_unlock_ok(p_pool.get(pn), p_s1.get(pn)) for pn in ACTIVE_ORDER):
            unlock_arms.append(nm)
        if any(plast_unlock_ok(p_pool.get(pn), p_s1.get(pn)) for pn in ("mult_istdp_het", "rev_istdp_het", "trip_istdp_het_ih")):
            unlock_unchanged.append(nm)
    res = {
        "rule": RULE,
        "arms": [arm["name"] for arm in arms],
        "seeds": list(seeds),
        "gpu_h": gpu_h,
        "used_h": used_h,
        "cards": cards,
        "plasticity": plast_scores,
        "unlock": {"pass": bool(unlock_arms), "arms": unlock_arms, "unchanged_plast_arms": unlock_unchanged},
        "sweep_sha256": hashlib.sha256(json.dumps(sweep).encode()).hexdigest()[:16],
    }
    (out / "stage19.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({
        "phase": "stage19", "arms": res["arms"], "gpu_h": gpu_h, "used_h": used_h,
        "card_inside": {nm: {k: v["verdict"]["inside"] for k, v in c.items()} for nm, c in cards.items()},
        "core_ok": {nm: {k: v["invariants"]["core_ok"] for k, v in c.items()} for nm, c in cards.items()},
        "reply_ok": {nm: {k: v["reply_ok"] for k, v in c.items()} for nm, c in cards.items()},
        "off_elig": {nm: {k: v["off_eligible"] for k, v in p.items()} for nm, p in plast_scores.items()},
        "unlock": res["unlock"],
    }), flush=True)


if __name__ == "__main__":
    main()
