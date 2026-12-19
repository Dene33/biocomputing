from __future__ import annotations

import argparse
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
import stage19_v2 as S19  # noqa: E402
import stage2a_scout_v2 as S2A  # noqa: E402
import stage2ab_bracket_v2 as S2AB  # noqa: E402
import structure_organoid as S  # noqa: E402
import tier1_v2 as T1  # noqa: E402
import tier2_v2 as T2  # noqa: E402
import tier2b_is_v2 as TIS  # noqa: E402
import tier2c_fix_v2 as T2CF  # noqa: E402
import twin_card as TC  # noqa: E402

from biocompute.device import SimulatedBiocomputer  # noqa: E402
from biocompute.runguard import Guard, job_key  # noqa: E402

BUDGET_H = 4.2
B2_BASE = dict(S2AB.ARMS_2AB[1][1]) | {"ib_gn_thr": 0.05766}
ARMS_2B = (
    ("p1_dur500_b22", B2_BASE | dict(
        ib_tau_dur_ms=500.0, bridge=0.0022, tonic_spread=0.20, tonic_exc=0.382, ib_plat_pa=590.0,
        axon_reach_um=19.2, ib_gn_thr=0.058)),
    ("p2_dur480_r196", B2_BASE | dict(
        ib_tau_dur_ms=480.0, bridge=0.0022, tonic_spread=0.22, tonic_exc=0.384, ib_plat_pa=600.0,
        axon_reach_um=19.6, ib_gn_thr=0.058)),
    ("p3_dur450_b20_r197", B2_BASE | dict(
        ib_tau_dur_ms=450.0, bridge=0.0020, tonic_spread=0.24, tonic_exc=0.386, ib_plat_pa=610.0,
        conduction_um_per_ms=95.0, axon_reach_um=19.7, ib_gn_thr=0.058)),
)
PROTO_CAL_2B = dict(warm_s=20.0, quiet_s=120.0, chunk_ms=1000.0, max_probes=5, bm_lo=1.0, bm_hi=2.2, rate_hi=2.7)
PLAST_NR = {
    "off": {"rule": "off"},
    "is_nr2": {"rule": "pair", "stdp_scale": 0.04, "multiplicative": True, "het_beta": 1e-3,
               "inh_scaling_eta": 2e-6, "inh_tau_ms": 20000.0, "w_max_inh": 30.0, "min_scale": 0.88, "max_scale": 2.5},
    "is_nr3": {"rule": "pair", "stdp_scale": 0.04, "multiplicative": True, "het_beta": 1e-3,
               "inh_scaling_eta": 3e-6, "inh_tau_ms": 20000.0, "w_max_inh": 30.0, "min_scale": 0.88, "max_scale": 2.5},
}
NR_ARMS = ("is_nr2", "is_nr3")
RULE = dict(
    base="b2_a6_mid (Stage 2A-bis breakthrough: 18/19 s0 FIRST official twin_card PASS, 17/19 unseen s1 & pooled, 10/10 "
         "pulse+reply rows inside on both seeds; missed only local_share=0.654 & pooled join_ms=472)",
    part1="3 surgical quiet-locality polish arms around b2_a6_mid (ib_tau_dur_ms=450-500, bridge=0.0020-0.0022, modest "
          "tonic_spread=0.20-0.24 with tonic_exc=0.382-0.386 protecting exc_median>0.030, ib_plat_pa=590-610 protecting "
          "burst_hz, and axon_reach_um=19.2/19.6/19.7 protecting same_fast>=1.15 with e014~0.20<0.25); calibrate only "
          "ib_gn_thr on seed=0 into 1.0-2.2 bm & rate<=2.7, freeze for seed=0 & top-2 seed=1 confirmation (seeds 2-3 & "
          "standalone TU Munich strictly untouched)",
    part2="cheap plasticity gate on the #1 finalist: 10-min open-loop stability on seeds 0-1 with non-ratcheting "
          "InhibitoryScaling (min_scale=0.88, max_scale=2.5, w_max_inh=30.0, eta=2e-6 & 3e-6, stdp_scale=0.04, unfloored "
          "targets) + 1-seed (seed=0) 2B paired LTP sanity check (ltp_pair vs unpaired vs off, 200 pairings + 30 s washout)",
    gate="ready_for_holdout: finalist clears Stage 2A-bis pooled card gate (core_ok & reply_ok both seeds, >=15/19, "
         "local_share>=0.741, same_fast in [0.85,3.134], same_slow in [1.00,2.900], burst_hz>=33.92, single<=0.115, "
         "e014<0.25) AND >=1 non-ratcheting InhibitoryScaling rule passes 10-min stability on pooled & seed=1 (0 runaway, "
         "100% sep & keep, rate<=1.5x, ee_gt10 in [0.05,0.35], ie_ratio in [0.95,1.45], ie_p99<=2.55, late |die|<=0.06)",
    cap_h=BUDGET_H,
)


def build_dev_params(params: dict, seed: int, warm_s: float, chunk_ms: float, model: dict) -> tuple:
    ccfg, mcfg = S19.configs_of(params, wells=4, seed=seed, model_override=model)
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


def map_stem_p(name: str, params: dict, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"s2b_map_{name}_s{seed}", {"params": params, "seed": seed, "proto": pz, "model": model, "raw": True})


def stab_stem_p(name: str, params: dict, p_name: str, p_cfg: dict, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"s2b_stab_{name}_{p_name}_s{seed}",
                   {"params": params, "plast_name": p_name, "plast": p_cfg, "seed": seed, "proto": pz, "model": model})


def p2b_stem_p(name: str, params: dict, p_name: str, p_cfg: dict, cond: str, target_k: int, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"s2b_2b_{name}_{p_name}_{cond}_t{target_k}_s{seed}",
                   {"params": params, "plast_name": p_name, "plast": p_cfg, "cond": cond, "target": target_k,
                    "seed": seed, "proto": pz, "model": model})


def eval_map_p(job: tuple) -> dict:
    name, params, seed, pz, model, out = job
    st = map_stem_p(name, params, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    raw_p = path.with_suffix(".rest_raw.npy")
    if path.exists() and raw_p.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"s2bm:{name}:s{seed}", Path(out) / "heartbeat")
    ccfg, mcfg = S19.configs_of(params, wells=4, seed=seed, model_override=model)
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
    res = {"kind": "map", "name": name, "stem": st, "seed": seed, "rest_hz_per_organoid": rest_hz, "quads": quads,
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


def _safe_map_p(job):
    try:
        return eval_map_p(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def load_map_p(out: Path, name: str, params: dict, seed: int, pz_map: dict, model: dict) -> tuple[dict, torch.Tensor]:
    st = map_stem_p(name, params, seed, pz_map, model)
    p = out / "jobs" / f"{st}.json"
    return json.loads(p.read_text()), torch.as_tensor(np.load(p.with_suffix(".rest_raw.npy")), dtype=torch.float32)


def eval_stab_p(job: tuple) -> dict:
    name, params, p_name, p_cfg, seed, pz, pz_map, model, out = job
    st = stab_stem_p(name, params, p_name, p_cfg, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = load_map_p(Path(out), name, params, seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"s2bs:{p_name}:s{seed}", Path(out) / "heartbeat")
    dev, wpack = build_dev_params(params, seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    c.plasticity = T2CF.make_fix_rules(p_cfg, c, targets.to(c.device))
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
    res = {"kind": "stab", "name": name, "plast": p_name, "seed": seed, "stem": st, "runaway": runaway,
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


def _safe_stab_p(job):
    try:
        return eval_stab_p(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def eval_2b_p(job: tuple) -> dict:
    name, params, p_name, p_cfg, cond, target_k, seed, pz, pz_map, model, out = job
    st = p2b_stem_p(name, params, p_name, p_cfg, cond, target_k, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = load_map_p(Path(out), name, params, seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"s2b2b:{p_name}:{cond}:t{target_k}:s{seed}", Path(out) / "heartbeat")
    dev, wpack = build_dev_params(params, seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    amp = pz["charge_pc"] / S1.F.MAX_PC
    pre_dec, pre_all7 = T2.balanced_probe(dev, quads, pz["probe_n"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp, g, st, "pre")
    c.plasticity = T2CF.make_fix_rules(p_cfg, c, targets.to(c.device))
    runaway = False
    for i in range(pz["n_pair"]):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} at pair {i}/{pz['n_pair']}")
        chs, tts, amps = [], [], []
        for w, q in enumerate(quads):
            if q is None:
                continue
            enc, dec = 8 * w + q["enc"][target_k], 8 * w + q["dec"][target_k]
            if cond == "ltp_pair":
                ch_, tt_, am_ = [enc, dec], [0.0, 10.0], [amp, amp]
            else:
                ch_, tt_, am_ = [enc, dec], [0.0, pz["unpaired_ms"]], [amp, amp]
            chs.extend(ch_)
            tts.extend(tt_)
            amps.extend(am_)
        T2.deliver_pulses(dev, chs, tts, amps)
        b = dev.step(pz["pair_isi_ms"])
        if g.due():
            g.check(bool(torch.isfinite(c.v).all() and torch.isfinite(c.w).all()), "culture state has NaN/Inf")
            g.check(bool((c.w >= 0).all()), "negative weights")
            g.beat(i, pz["n_pair"], phase="pair")
            if i >= 20 and rest_hz:
                cur_hz = len(b.channels) / (dev.n_channels * pz["pair_isi_ms"] / 1000.0)
                if cur_hz > D.RUNAWAY * max(float(np.mean(rest_hz)), 0.1):
                    runaway = True
                    break
    w_pair = T1.weight_snapshot(c, *wpack)
    if not runaway:
        T2.step_quiet(dev, pz["wash_s"], pz["chunk_ms"], g, st, "wash")
        post_dec, post_all7 = T2.balanced_probe(dev, quads, pz["probe_n"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp, g, st, "post")
    else:
        post_dec, post_all7 = [[0.0, 0.0]] * 4, [[0.0, 0.0]] * 4
    res = {"kind": "2b", "name": name, "plast": p_name, "cond": cond, "target": target_k, "seed": seed, "stem": st,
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


def _safe_2b_p(job):
    try:
        return eval_2b_p(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def rank_pooled_2b(card_p: dict, g: dict) -> tuple:
    pk = g.get("pooled_key") or {}
    return (int(bool(g.get("strict_16_pass"))), int(bool(g.get("pass"))), int(pk.get("inside", 0)),
            int(bool(card_p.get("invariants", {}).get("core_ok"))),
            min(float(pk.get("same_fast", 0.0)), 1.6) + min(float(pk.get("local_share", 0.0)), 0.85))


def score_stab_nr(rows_by_p: dict, seeds: tuple[int, ...]) -> dict:
    off_rows = [rows_by_p["off"].get(s_) for s_ in seeds]
    if any(r is None for r in off_rows):
        return {"tested": False}
    off_pool = S19.pool_plast_rows(off_rows)
    out = {"off_eligible": S1.score_plast(off_pool, off_pool)["eligible"],
           "off_by_seed": {str(s_): S1.score_plast(rows_by_p["off"][s_], rows_by_p["off"][s_])["eligible"] for s_ in seeds}}
    for pn in NR_ARMS:
        arows = [rows_by_p[pn].get(s_) for s_ in seeds]
        if any(r is None for r in arows):
            out[pn] = {"tested": False, "pass": False}
            continue
        pooled = S19.summarize_plast_pooled(off_rows, arows)
        by_s = {f"seed{s_}": S19.summarize_plast_seed(rows_by_p["off"][s_], rows_by_p[pn][s_]) for s_ in seeds}
        w = pooled["weights"]
        s1_ok = by_s["seed1"]["ok"] if "seed1" in by_s else pooled["ok"]
        all_sep = all(x["sep_ok"] for x in pooled["wells"])
        all_keep = all(x["keep_ok"] for x in pooled["wells"])
        late_dies = []
        for s_ in seeds:
            tr = by_s[f"seed{s_}"].get("ie_trace") or []
            if len(tr) >= 4:
                late_dies.append(abs(float(tr[-1]) - float(tr[-4])))
        max_late_die = round(max(late_dies), 4) if late_dies else 0.0
        ok = bool(pooled["ok"] and s1_ok and all_sep and all_keep and not any(r.get("runaway") for r in arows)
                  and 0.05 <= w["ee_gt10"] <= 0.35 and 0.95 <= w["ie_ratio"] <= 1.45 and w["ie_p99_max"] <= 2.55
                  and max_late_die <= 0.06)
        out[pn] = {"tested": True, "pass": ok, "all_sep": all_sep, "all_keep": all_keep,
                   "max_late_die_3m": max_late_die, "pooled": pooled, **by_s}
    return out


def score_2b_sanity(rows_2b: dict, active_pn: str | None) -> dict:
    def dsel(r0, r1, key="dec"):
        out = []
        for w in range(4):
            a0 = r0[f"post_{key}"][w][0] - r0[f"pre_{key}"][w][0]
            b0 = r0[f"post_{key}"][w][1] - r0[f"pre_{key}"][w][1]
            a1 = r1[f"post_{key}"][w][0] - r1[f"pre_{key}"][w][0]
            b1 = r1[f"post_{key}"][w][1] - r1[f"pre_{key}"][w][1]
            out.append(0.5 * ((a0 - b0) + (b1 - a1)))
        return np.asarray(out, float)

    off0, off1 = rows_2b.get(("off", "ltp_pair", 0)), rows_2b.get(("off", "ltp_pair", 1))
    if not active_pn or off0 is None or off1 is None:
        return {"tested": False}
    l0, l1 = rows_2b.get((active_pn, "ltp_pair", 0)), rows_2b.get((active_pn, "ltp_pair", 1))
    u0, u1 = rows_2b.get((active_pn, "unpaired", 0)), rows_2b.get((active_pn, "unpaired", 1))
    if any(x is None for x in (l0, l1, u0, u1)):
        return {"tested": False}
    vo, vl, vu = dsel(off0, off1), dsel(l0, l1), dsel(u0, u1)
    d_off, p_off = T2.paired_ttest_gt0(vl - vo)
    d_unp, p_unp = T2.paired_ttest_gt0(vl - vu)
    ws_l = [l0["weights"], l1["weights"]]
    ws_u = [u0["weights"], u1["weights"]]
    return {
        "tested": True, "plast": active_pn, "runaways": sum(int(bool(x.get("runaway"))) for x in (l0, l1, u0, u1)),
        "ltp_ok": bool(float(vl.mean()) > 0.0 and d_off > 0.0 and d_unp > 0.0 and int((vl > 0).sum()) >= 3),
        "off_mean": round(float(vo.mean()), 4), "ltp_mean": round(float(vl.mean()), 4),
        "unpaired_mean": round(float(vu.mean()), 4), "ltp_pos_orgs": int((vl > 0).sum()),
        "ltp_vs_off": [d_off, p_off], "ltp_vs_unpaired": [d_unp, p_unp],
        "per_org_off": [round(float(x), 4) for x in vo], "per_org_ltp": [round(float(x), 4) for x in vl],
        "per_org_unpaired": [round(float(x), 4) for x in vu],
        "weights_ltp": {"ee_gt10": round(float(np.mean([w["ee_gt10"] for w in ws_l])), 4),
                        "ie_ratio": round(float(np.mean([w["ie_ratio"] for w in ws_l])), 4),
                        "ie_p99": round(float(max(w["ie_p99"] for w in ws_l)), 2)},
        "weights_unpaired": {"ee_gt10": round(float(np.mean([w["ee_gt10"] for w in ws_u])), 4),
                             "ie_ratio": round(float(np.mean([w["ie_ratio"] for w in ws_u])), 4),
                             "ie_p99": round(float(max(w["ie_p99"] for w in ws_u)), 2)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/stage2b_polish_v2")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--top-k", type=int, default=2)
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
    pcal = dict(S2A.SMOKE_CAL) if a.smoke else dict(PROTO_CAL_2B)
    pz_card = dict(S1.SMOKE_1B_CARD) if a.smoke else dict(S1.PROTO_1B_CARD)
    pz_map = dict(T2.SMOKE_MAP) if a.smoke else dict(T2.PROTO_MAP)
    pz_stab = dict(TIS.SMOKE_STAB) if a.smoke else dict(TIS.PROTO_STAB)
    pz_2b = dict(T2.SMOKE_2B) if a.smoke else dict(T2.PROTO_2B)
    arms = ARMS_2B[:1] if a.smoke else ARMS_2B
    top_k = 1 if a.smoke else a.top_k
    seeds_p = (0,) if a.smoke else (0, 1)
    sweep = [80, 160, 300, 450] if a.smoke else S.real_sweep(pz_card["per_charge"])
    replay = (S.real_replay(RG.SMOKE_REPLAY["blocks"], RG.SMOKE_REPLAY["cap"]) if a.smoke
              else S.real_replay(RG.REPLAY["blocks"], RG.REPLAY["cap"]))
    bands = ({r["feature"]: r["real"] for r in json.loads((TC.OUT / "card.json").read_text())["features"] if r.get("real")}
             if (TC.OUT / "card.json").exists() else TC.real_side()[0])
    used_h = 0.0

    def run_and_budget(fn, jobs):
        nonlocal used_h
        if a.score_only or not jobs:
            return []
        res = S1.run_pool(fn, jobs, a.workers)
        used_h = S1.add_budget(out, res)
        return res

    def load_cal(nm, base_p):
        p = out / "jobs" / f"{S2A.cal_stem(nm, base_p, pcal, model)}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def load_card(nm, params, sd):
        p = out / "jobs" / f"{S2A.card_stem(nm, params, sd, pz_card, sweep, replay, model)}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def load_json(stem: str):
        p = out / "jobs" / f"{stem}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def save_now(top_names: list[str], fin_name: str | None, fin_params: dict | None, active_2b_pn: str | None):
        cals, cards_out, gates = {}, {}, {}
        all_rows = []
        for nm, base_p in arms:
            cr = load_cal(nm, base_p)
            if cr is None:
                continue
            all_rows.append(cr)
            cals[nm] = {"ib_gn_thr": cr["ib_gn_thr"], "best": cr["best"], "n_probes": len(cr["probes"]), "wall_s": cr["wall_s"]}
            params = cr["params"]
            r0, r1 = load_card(nm, params, 0), load_card(nm, params, 1)
            c0 = S19.score_card_group([r0], out, pz_card, bands) if r0 else None
            c1 = S19.score_card_group([r1], out, pz_card, bands) if r1 else None
            cp = S19.score_card_group([r0, r1], out, pz_card, bands) if (r0 and r1) else None
            if r0:
                all_rows.append(r0)
            if r1:
                all_rows.append(r1)
            cards_out[nm] = {"params": params, "seed0": S2A.compact_card(c0) if c0 else None,
                             "seed1": S2A.compact_card(c1) if c1 else None,
                             "pooled": S2A.compact_card(cp) if cp else None}
            gates[nm] = S2AB.go_gate_2ab(c0, c1, cp)
        stab_out, p2b_out, quads_out = {"tested": False}, {"tested": False}, {}
        if fin_name and fin_params:
            for sd in seeds_p:
                mr = load_json(map_stem_p(fin_name, fin_params, sd, pz_map, model))
                if mr:
                    all_rows.append(mr)
                    quads_out[str(sd)] = sum(q is not None for q in mr.get("quads", []))
            rows_stab = {pn: {} for pn in ("off",) + NR_ARMS}
            for pn in ("off",) + NR_ARMS:
                for sd in seeds_p:
                    sr = load_json(stab_stem_p(fin_name, fin_params, pn, PLAST_NR[pn], sd, pz_stab, model))
                    rows_stab[pn][sd] = sr
                    if sr:
                        all_rows.append(sr)
            stab_out = score_stab_nr(rows_stab, seeds_p)
            rows_2b = {}
            for pn, conds in (("off", ("ltp_pair",)),) + (((active_2b_pn, ("ltp_pair", "unpaired")),) if active_2b_pn else ()):
                for cond in conds:
                    for tk in (0, 1):
                        r = load_json(p2b_stem_p(fin_name, fin_params, pn, PLAST_NR[pn], cond, tk, 0, pz_2b, model))
                        rows_2b[(pn, cond, tk)] = r
                        if r:
                            all_rows.append(r)
            p2b_out = score_2b_sanity(rows_2b, active_2b_pn)
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        card_winners = [nm for nm, g in gates.items() if g.get("pass")]
        strict16 = [nm for nm, g in gates.items() if g.get("strict_16_pass")]
        stab_pass = [pn for pn in NR_ARMS if (stab_out.get(pn) or {}).get("pass")]
        verdict = {
            "card_winners": card_winners, "strict_16_winners": strict16, "finalist": fin_name,
            "stab_pass": stab_pass, "ltp_ok": bool(p2b_out.get("ltp_ok")),
            "ready_for_holdout": bool(fin_name in card_winners and stab_pass),
        }
        summary = {
            "rule": RULE, "arms": [nm for nm, _ in arms], "top_seed1": top_names,
            "proto": {"cal": pcal, "card": pz_card, "map": pz_map, "stab": pz_stab, "2b": pz_2b},
            "plast_nr": PLAST_NR, "gpu_h": gpu_h, "used_h": uh,
            "calibrations": cals, "cards": cards_out, "card_gate": gates,
            "plasticity_gate": {"finalist": fin_name, "quads": quads_out, "stability_10m": stab_out, "sanity_2b_s0": p2b_out},
            "verdict": verdict,
        }
        (out / "stage2b_polish.json").write_text(json.dumps(summary, indent=1))
        return summary

    if not a.score_only:
        for nm, base_p in arms:
            if not a.smoke and used_h >= BUDGET_H:
                break
            run_and_budget(S2A._safe_cal, [(nm, base_p, pcal, model, str(out))])
            cr = load_cal(nm, base_p)
            if cr is not None and (a.smoke or used_h < BUDGET_H):
                run_and_budget(S2A._safe_card_2a, [(nm, cr["params"], 0, pz_card, sweep, replay, model, str(out))])
            save_now([], None, None, None)

    ranked_s0 = []
    for nm, base_p in arms:
        cr = load_cal(nm, base_p)
        if cr is None:
            continue
        r0 = load_card(nm, cr["params"], 0)
        if r0 is None:
            continue
        ranked_s0.append((S2A.rank_s0(S19.score_card_group([r0], out, pz_card, bands)), nm, cr["params"]))
    ranked_s0.sort(reverse=True)
    top_pick = ranked_s0[:top_k]
    top_names = [nm for _, nm, _ in top_pick]

    if not a.score_only:
        for _, nm, params in top_pick:
            if not a.smoke and used_h >= BUDGET_H:
                break
            run_and_budget(S2A._safe_card_2a, [(nm, params, 1, pz_card, sweep, replay, model, str(out))])
            save_now(top_names, None, None, None)

    ranked_fin = []
    for _, nm, params in top_pick:
        r0, r1 = load_card(nm, params, 0), load_card(nm, params, 1)
        if r0 and r1:
            c0 = S19.score_card_group([r0], out, pz_card, bands)
            c1 = S19.score_card_group([r1], out, pz_card, bands)
            cp = S19.score_card_group([r0, r1], out, pz_card, bands)
            ranked_fin.append((rank_pooled_2b(cp, S2AB.go_gate_2ab(c0, c1, cp)), nm, params))
    ranked_fin.sort(reverse=True)
    fin_name, fin_params = (ranked_fin[0][1], ranked_fin[0][2]) if ranked_fin else ("b2_a6_mid", B2_BASE)

    if not a.score_only and (a.smoke or used_h < BUDGET_H):
        run_and_budget(_safe_map_p, [(fin_name, fin_params, sd, pz_map, model, str(out)) for sd in seeds_p])
        for pn in ("off",) + NR_ARMS:
            if not a.smoke and used_h >= BUDGET_H:
                break
            run_and_budget(_safe_stab_p, [(fin_name, fin_params, pn, PLAST_NR[pn], sd, pz_stab, pz_map, model, str(out))
                                          for sd in seeds_p])
            save_now(top_names, fin_name, fin_params, None)

    s_mid = save_now(top_names, fin_name, fin_params, None)
    st_pass = s_mid["verdict"]["stab_pass"]
    active_2b_pn = st_pass[0] if st_pass else NR_ARMS[0]

    if not a.score_only and (a.smoke or used_h < BUDGET_H):
        jobs_2b = ([(fin_name, fin_params, "off", PLAST_NR["off"], "ltp_pair", tk, 0, pz_2b, pz_map, model, str(out))
                    for tk in (0, 1)]
                   + [(fin_name, fin_params, active_2b_pn, PLAST_NR[active_2b_pn], cond, tk, 0, pz_2b, pz_map, model, str(out))
                      for cond in ("ltp_pair", "unpaired") for tk in (0, 1)])
        run_and_budget(_safe_2b_p, jobs_2b)

    summary = save_now(top_names, fin_name, fin_params, active_2b_pn)
    print(json.dumps({"gpu_h": summary["gpu_h"], "top_seed1": summary["top_seed1"], "verdict": summary["verdict"]}, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
