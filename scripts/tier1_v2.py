from __future__ import annotations

import argparse
import json
import math
import shutil
import signal
import sys
import time
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import burst_rise as BR  # noqa: E402
import closed_loop_vestibular as clv  # noqa: E402
import drift_organoid as D  # noqa: E402
import stage1_v2 as S1  # noqa: E402
import stage19_v2 as S19  # noqa: E402
import structure_organoid as S  # noqa: E402
import twin_card as TC  # noqa: E402

from biocompute.device import SimulatedBiocomputer  # noqa: E402
from biocompute.runguard import Guard, job_key  # noqa: E402

BUDGET_H = 10.0
ARM_NAME = "m1_r155"
ARM_PARAMS = dict(dict(S19.ARMS)[ARM_NAME])
SEEDS = (0, 1)
RULES = ("mult_istdp_g", "rev_istdp_g")
PLAST_CFGS = {
    "off": dict(S19.PLAST_ARMS_19["off"]),
    "mult_istdp_g": dict(S19.PLAST_ARMS_19["mult_istdp_g"]),
    "rev_istdp_g": dict(S19.PLAST_ARMS_19["rev_istdp_g"]),
}
PROTO = dict(
    warm_s=30.0,
    rest_s=600.0,
    map_stims=38,
    map_isi_ms=200.0,
    spont_s=1200.0,
    block_s=300.0,
    task_s=3600.0,
    minute_s=60.0,
    slot_ms=500.0,
    pulse_gap_ms=10.0,
    charge_pc=400.0,
    chunk_ms=1000.0,
)
SMOKE_PROTO = dict(
    warm_s=1.0,
    rest_s=4.0,
    map_stims=4,
    map_isi_ms=200.0,
    spont_s=16.0,
    block_s=4.0,
    task_s=30.0,
    minute_s=7.5,
    slot_ms=500.0,
    pulse_gap_ms=10.0,
    charge_pc=400.0,
    chunk_ms=500.0,
)
WEIGHT_GATE = dict(
    ee_gt10_min=0.05,
    ee_ratio_band=(0.85, 1.15),
    ie_ratio_max=2.0,
    ie_cap_max=0.01,
    ie_tail_delta_max=0.05,
)
RULE = dict(
    model="m1_r155 (exact Stage 1.9 dual-seed unlock winner, zero retuning) across seeds 0 and 1 (8 organoids)",
    rules="off_long (matched 60-min plasticity-off control), mult_istdp_g (pair mult=True stdp_scale=0.05 istdp_eta=0.0025 "
          "het_beta=1e-3), rev_istdp_g (reversed stdp_scale=0.50 istdp_eta=0.0025 het_beta=1e-3)",
    protocol="per seed: map (30 s warm, 600 s quiet rest for targets/rest_hz, 38x8 map at 200 ms & 400 pC for quads); "
             "then off_long, long (stim 60 min), and unstim (quiet 60 min with plasticity ON): 30 s warm -> plasticity ON -> "
             "20 min spont_before (4x5 min CFP blocks) -> 60 min alternating 500 ms 400 pC task (or quiet for unstim) with "
             "per-minute weight & rate traces -> 20 min spont_after (4x5 min CFP blocks) -> frozen 38x8 map_after readout",
    gate="Tier 1 PASS for a rule requires: (1) F4 60-min hour_f4 pass (exact drift_organoid.arm_summary: >=5 eligible, "
         ">=5 & >=60% passing all 6 ten-min blocks in [2/3, 1.5], 0 runaways, separate, kept>=0.5x off, moved<=1; "
         "hour_core without moved<=1 also reported); (2) weights_ok at end of 60-min task (ee_gt10>=0.05, ee_ratio in "
         "[0.85, 1.15], ie_ratio<=2.0, ie_cap<=0.01, |ie_ratio(80m)-ie_ratio(60m)|<=0.05); (3) le Feber et al. 2010 T1 "
         "pass (frac_ratio<=2.0, abs_ratio<=1.5, |signed_change|<=0.30, site_ratio<=2.0; primary unchanged D.t1_reading, "
         "whole-window 20-min t1_full_persist fallback if strict has <5 persisting pairs; evoked map T1 reported alongside)",
    cap_h=BUDGET_H,
)


def map_stem(arm_name: str, params: dict, seed: int, pz: dict, model: dict) -> str:
    sub = {k: pz[k] for k in ("warm_s", "rest_s", "map_stims", "map_isi_ms", "pulse_gap_ms", "charge_pc", "chunk_ms")}
    return job_key(f"t1_map_{arm_name}_s{seed}", {"params": params, "seed": seed, "proto": sub, "model": model})


def run_stem(kind: str, arm_name: str, params: dict, rule_name: str, rule_cfg: dict, seed: int, pz: dict,
             model: dict) -> str:
    return job_key(f"t1_{kind}_{arm_name}_s{seed}_{rule_name}",
                   {"kind": kind, "params": params, "rule": rule_name, "plast": rule_cfg, "seed": seed, "proto": pz,
                    "model": model})


def weight_snapshot(c, ee_m: torch.Tensor, ie_m: torch.Tensor, w_ee0: torch.Tensor, w_ie0: torch.Tensor, ee0: float,
                    ie0: float) -> dict:
    we, wi = c.w[ee_m], c.w[ie_m]
    if ee_m.any():
        rel_e = (we - w_ee0).abs() / w_ee0.clamp_min(1e-6)
        ee_ratio = round(float(we.mean()) / max(ee0, 1e-9), 4)
        ee_gt10 = round(float((rel_e > 0.10).float().mean()), 4)
        ee_p90 = round(float(torch.quantile(rel_e, 0.90)), 4)
    else:
        ee_ratio, ee_gt10, ee_p90 = 1.0, 0.0, 0.0
    if ie_m.any():
        ie_ratio = round(float(wi.mean()) / max(ie0, 1e-9), 4)
        ie_p99 = round(float(torch.quantile(wi / w_ie0.clamp_min(1e-6), 0.99)), 2)
        ie_cap = round(float((wi >= D.W_MAX_INH - 0.1).float().mean()), 5)
    else:
        ie_ratio, ie_p99, ie_cap = 1.0, 1.0, 0.0
    return {"ee_ratio": ee_ratio, "ee_gt10": ee_gt10, "ee_p90": ee_p90, "ie_ratio": ie_ratio, "ie_p99": ie_p99,
            "ie_cap": ie_cap}


def well_rates_from_spikes(ch_list: list[np.ndarray], dur_s: float, rest_hz: list[float]) -> list[float]:
    if not ch_list:
        return [0.0] * 4
    ch = np.concatenate(ch_list)
    counts = np.bincount(ch.astype(int), minlength=32) if len(ch) else np.zeros(32, int)
    return [round(float(counts[8 * w:8 * w + 8].mean() / max(dur_s, 1e-6)) / max(rest_hz[w], 0.05), 3) for w in range(4)]


def step_quiet_minute(dev, minute_s: float, chunk_ms: float, g: Guard, stem: str, label: str,
                      et: list, ec: list) -> list[np.ndarray]:
    n = max(1, int(round(minute_s * 1000.0 / chunk_ms)))
    step_ms = minute_s * 1000.0 / n
    c = dev.culture
    local_ch = []
    for i in range(n):
        if clv.stop_requested():
            raise clv.Stopped(f"{stem} in {label} at {i}/{n}")
        at = float(c.t_ms)
        b = dev.step(step_ms)
        et.append(at + b.times_ms)
        ch = b.channels.astype(np.int16)
        ec.append(ch)
        local_ch.append(ch)
        if g.due():
            g.check(bool(torch.isfinite(c.v).all() and torch.isfinite(c.w).all()), "culture state has NaN/Inf")
            g.check(bool((c.w >= 0).all()), "negative weights")
            g.beat(i, n, phase=label)
    return local_ch


def eval_map(job: tuple) -> dict:
    arm_name, params, seed, pz, model, out = job
    stem = map_stem(arm_name, params, seed, pz, model)
    path = Path(out) / "jobs" / f"{stem}.json"
    rest_p = path.with_suffix(".rest.npy")
    if path.exists() and rest_p.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"t1m:{arm_name}:s{seed}", Path(out) / "heartbeat")
    ccfg, mcfg = S19.configs_of(params, wells=4, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg)
    for _ in range(int(round(pz["warm_s"] * 1000.0 / pz["chunk_ms"]))):
        dev.step(pz["chunk_ms"])
    _, cr, counts, _ = S1.step_collect(dev, pz["rest_s"], pz["chunk_ms"], g, stem, "rest")
    targets = (counts.float() / pz["rest_s"]).clamp_min(D.FLOOR_HZ).cpu().numpy()
    rest_hz = [float(np.bincount(cr[(cr >= 8 * w) & (cr < 8 * w + 8)] - 8 * w, minlength=8).mean() / pz["rest_s"])
               for w in range(4)]
    map_ev = [([e], pz["charge_pc"]) for _ in range(pz["map_stims"]) for e in range(8)]
    tm, cm, stm, em, _, _, _ = S1.deliver_v2(dev, map_ev, 2.0, pz["map_isi_ms"], pz["pulse_gap_ms"], pz["map_isi_ms"],
                                             g, stem, "map")
    quads, maps_g, maps_se = [], [], []
    for w in range(4):
        chans = list(range(8 * w, 8 * w + 8))
        G, SE = D.map_gains(tm, cm, stm, em, chans)
        quads.append(D.choose_quad(G, SE))
        maps_g.append(np.round(G, 4).tolist())
        maps_se.append(np.round(SE, 4).tolist())
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(rest_p, targets)
    res = {"kind": "map", "name": arm_name, "stem": stem, "seed": seed, "rest_hz_per_organoid": rest_hz, "quads": quads,
           "maps": maps_g, "maps_se": maps_se, "wall_s": round(time.time() - t0, 1)}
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


def eval_endurance(job: tuple) -> dict:
    kind, arm_name, params, rule_name, rule_cfg, seed, pz, model, out = job
    stem = run_stem(kind, arm_name, params, rule_name, rule_cfg, seed, pz, model)
    path = Path(out) / "jobs" / f"{stem}.json"
    if path.exists():
        return json.loads(path.read_text())
    m_stem = map_stem(arm_name, params, seed, pz, model)
    mp = json.loads((Path(out) / "jobs" / f"{m_stem}.json").read_text())
    targets = torch.as_tensor(np.load(Path(out) / "jobs" / f"{m_stem}.rest.npy"), dtype=torch.float32)
    rest_hz = mp["rest_hz_per_organoid"]
    quads = mp["quads"]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"t1:{kind}:s{seed}:{rule_name}", Path(out) / "heartbeat")
    ccfg, mcfg = S19.configs_of(params, wells=4, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg)
    c = dev.culture
    for _ in range(int(round(pz["warm_s"] * 1000.0 / pz["chunk_ms"]))):
        dev.step(pz["chunk_ms"])
    pre_e, post_e = c.excitatory[c.pre], c.excitatory[c.post]
    ee_m, ie_m = pre_e & post_e, (~pre_e) & post_e
    w_ee0, w_ie0 = c.w[ee_m].clone(), c.w[ie_m].clone()
    ee0 = float(w_ee0.mean()) if ee_m.any() else 1.0
    ie0 = float(w_ie0.mean()) if ie_m.any() else 1.0
    c.plasticity = S1.make_v2_rules(rule_cfg, c, targets.to(c.device))
    spont_mins = max(1, int(round(pz["spont_s"] / pz["minute_s"])))
    task_mins = max(1, int(round(pz["task_s"] / pz["minute_s"])))
    pre_et, pre_ec, pre_trace = [], [], []
    pre_t0 = float(c.t_ms)
    for mi in range(spont_mins):
        lch = step_quiet_minute(dev, pz["minute_s"], pz["chunk_ms"], g, stem, f"spont_pre_m{mi + 1}", pre_et, pre_ec)
        pre_trace.append({"min": mi + 1, "rate_ratio": well_rates_from_spikes(lch, pz["minute_s"], rest_hz)}
                         | weight_snapshot(c, ee_m, ie_m, w_ee0, w_ie0, ee0, ie0))
    w_after_pre = weight_snapshot(c, ee_m, ie_m, w_ee0, w_ie0, ee0, ie0)
    task_et, task_ec, st_t, st_k, task_trace = [], [], [], [], []
    task_t0 = float(c.t_ms)
    runaway = False
    slots_per_min = max(1, int(round(pz["minute_s"] * 1000.0 / pz["slot_ms"])))
    slot_idx = 0
    for mi in range(task_mins):
        if kind == "unstim":
            lch = step_quiet_minute(dev, pz["minute_s"], pz["chunk_ms"], g, stem, f"quiet_m{mi + 1}", task_et, task_ec)
        else:
            lch = []
            for si in range(slots_per_min):
                if clv.stop_requested():
                    raise clv.Stopped(f"{stem} at task min {mi + 1} slot {si}/{slots_per_min}")
                k = slot_idx % 2
                slot_idx += 1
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
                task_et.append(at + b.times_ms)
                ch = b.channels.astype(np.int16)
                task_ec.append(ch)
                lch.append(ch)
                if g.due():
                    g.check(bool(torch.isfinite(c.v).all() and torch.isfinite(c.w).all()), "culture state has NaN/Inf")
                    g.check(bool((c.w >= 0).all()), "negative weights")
                    g.beat(mi * slots_per_min + si, task_mins * slots_per_min, phase="task")
        rr_min = well_rates_from_spikes(lch, pz["minute_s"], rest_hz)
        task_trace.append({"min": mi + 1, "rate_ratio": rr_min} | weight_snapshot(c, ee_m, ie_m, w_ee0, w_ie0, ee0, ie0))
        min_ch = np.concatenate(lch) if lch else np.zeros(0, np.int16)
        cur_hz = len(min_ch) / (dev.n_channels * pz["minute_s"])
        if cur_hz > D.RUNAWAY * max(float(np.mean(rest_hz)), 0.1):
            runaway = f"electrode rate {cur_hz:.3g} Hz > {D.RUNAWAY}x rest in minute {mi + 1}"
            break
    w_after_task = weight_snapshot(c, ee_m, ie_m, w_ee0, w_ie0, ee0, ie0)
    post_et, post_ec, post_trace = [], [], []
    post_t0 = float(c.t_ms)
    map_after_g, map_after_se = None, None
    if not runaway:
        for mi in range(spont_mins):
            lch = step_quiet_minute(dev, pz["minute_s"], pz["chunk_ms"], g, stem, f"spont_post_m{mi + 1}", post_et,
                                    post_ec)
            post_trace.append({"min": mi + 1, "rate_ratio": well_rates_from_spikes(lch, pz["minute_s"], rest_hz)}
                              | weight_snapshot(c, ee_m, ie_m, w_ee0, w_ie0, ee0, ie0))
        w_final = weight_snapshot(c, ee_m, ie_m, w_ee0, w_ie0, ee0, ie0)
        c.plasticity = None
        map_ev = [([e], pz["charge_pc"]) for _ in range(pz["map_stims"]) for e in range(8)]
        tm, cm, stm, em, _, _, _ = S1.deliver_v2(dev, map_ev, 2.0, pz["map_isi_ms"], pz["pulse_gap_ms"],
                                                 pz["map_isi_ms"], g, stem, "map_after")
        map_after_g, map_after_se = [], []
        for w in range(4):
            chans = list(range(8 * w, 8 * w + 8))
            G, SE = D.map_gains(tm, cm, stm, em, chans)
            map_after_g.append(np.round(G, 4).tolist())
            map_after_se.append(np.round(SE, 4).tolist())
    else:
        w_final = dict(w_after_task)

    def pack(et_l, ec_l):
        if not et_l:
            return np.zeros(0, float), np.zeros(0, np.int16)
        T_a, C_a = np.concatenate(et_l), np.concatenate(ec_l).astype(np.int16)
        o = np.argsort(T_a, kind="stable")
        return T_a[o], C_a[o]

    T_pre, CH_pre = pack(pre_et, pre_ec)
    T_task, CH_task = pack(task_et, task_ec)
    T_post, CH_post = pack(post_et, post_ec)
    st_t_a, st_k_a = np.array(st_t, float), np.array(st_k, int)
    minute_ms = pz["minute_s"] * 1000.0
    dist = S.pair_dist(BR.model_xy())
    nb = max(1, int(round(pz["spont_s"] / pz["block_s"])))
    blk_ms = pz["block_s"] * 1000.0
    organoids = []
    for w in range(4):
        q = quads[w]
        chans = list(range(8 * w, 8 * w + 8))
        sel = (CH_task >= 8 * w) & (CH_task < 8 * w + 8)
        m = ((T_task[sel] - task_t0) // minute_ms).astype(int)
        per_min = np.bincount(m[(m >= 0) & (m < task_mins)], minlength=task_mins) / pz["minute_s"] / 8.0
        org = {
            "well": w,
            "quad": q,
            "rest_hz": round(rest_hz[w], 4),
            "rate_ratio_60s": np.round(per_min / max(rest_hz[w], 0.05), 3).tolist(),
        }
        if kind != "unstim" and q is not None and len(st_t_a):
            dec = [8 * w + q["dec"][k] for k in (0, 1)]
            mg = D.minute_gains(T_task, CH_task.astype(int), st_t_a, st_k_a, dec, task_t0, minute_ms, task_mins)
            org["gain_60s"] = np.round(mg, 3).tolist()
        sel_pre = (CH_pre >= 8 * w) & (CH_pre < 8 * w + 8)
        org["quiet_before"] = {k: (None if v is None else round(float(v), 4)) for k, v in
                               TC.measures(T_pre[sel_pre] - pre_t0, (CH_pre[sel_pre] - 8 * w).astype(int), pz["spont_s"],
                                           dist).items() if k in ("rate_hz", "bursts_min", "burst_ms", "local_share")}
        if not runaway:
            sel_post = (CH_post >= 8 * w) & (CH_post < 8 * w + 8)
            org["quiet_after"] = {k: (None if v is None else round(float(v), 4)) for k, v in
                                  TC.measures(T_post[sel_post] - post_t0, (CH_post[sel_post] - 8 * w).astype(int),
                                              pz["spont_s"], dist).items()
                                  if k in ("rate_hz", "bursts_min", "burst_ms", "local_share")}
            pre_blks = [D.block_strengths(T_pre, CH_pre.astype(int), chans, pre_t0 + b * blk_ms, pre_t0 + (b + 1) * blk_ms)
                        for b in range(nb)]
            post_blks = [D.block_strengths(T_post, CH_post.astype(int), chans, post_t0 + b * blk_ms,
                                           post_t0 + (b + 1) * blk_ms) for b in range(nb)]
            M_all = np.array([x[0] for x in pre_blks + post_blks])
            P_all = np.array([x[1] for x in pre_blks + post_blks])
            _, P_full_pre = D.block_strengths(T_pre, CH_pre.astype(int), chans, pre_t0, pre_t0 + pz["spont_s"] * 1000.0)
            _, P_full_post = D.block_strengths(T_post, CH_post.astype(int), chans, post_t0,
                                               post_t0 + pz["spont_s"] * 1000.0)
            org["cfp_M"] = np.round(M_all, 6).tolist()
            org["cfp_P"] = P_all.astype(int).tolist()
            org["cfp_full_P"] = np.stack([P_full_pre, P_full_post]).astype(int).tolist()
        organoids.append(org)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".spont.npz"), pre_t_ms=T_pre, pre_ch=CH_pre, pre_t0_ms=pre_t0,
                        post_t_ms=T_post, post_ch=CH_post, post_t0_ms=post_t0, spont_s=float(pz["spont_s"]))
    res = {
        "kind": kind,
        "name": arm_name,
        "plast": rule_name,
        "stem": stem,
        "seed": seed,
        "runaway": runaway,
        "rest_hz_per_organoid": rest_hz,
        "weights": {"after_pre": w_after_pre, "after_task": w_after_task, "final": w_final},
        "spont_before_trace": pre_trace,
        "task_trace": task_trace,
        "spont_after_trace": post_trace,
        "map_after": map_after_g,
        "map_after_se": map_after_se,
        "organoids": organoids,
        "wall_s": round(time.time() - t0, 1),
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(path)
    g.beat(1, 1, force=True, wall_s=res["wall_s"])
    on_gpu = c.device.type == "cuda"
    del dev, c
    if on_gpu:
        torch.cuda.empty_cache()
    return res


def _safe_endurance(job):
    try:
        return eval_endurance(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def connectivity_with_mask(M: np.ndarray, persist: np.ndarray, site: np.ndarray, t=D.T1) -> dict | None:
    from scipy import stats

    persist = np.asarray(persist, bool)
    if int(persist.sum()) < t["min_persisting"]:
        return None
    nb = M.shape[0] // 2
    before, after = M[:nb][:, persist], M[nb:][:, persist]
    p = stats.ttest_ind(before, after, axis=0).pvalue
    changed = p < t["p"]
    rel = after.mean(0) / np.maximum(before.mean(0), 1e-9) - 1.0
    s = site[persist]
    frac_site = changed[s].mean() if s.any() else np.nan
    frac_rest = changed[~s].mean() if (~s).any() else np.nan
    return {"persisting": int(persist.sum()), "frac_changed": float(changed.mean()),
            "abs_change": float(np.abs(rel).mean()), "signed_change": float(rel.mean()),
            "frac_site": float(frac_site), "frac_rest": float(frac_rest)}


def org_connectivity(org: dict, enc: list[int], mode: str = "strict", t=D.T1) -> dict | None:
    if "cfp_M" not in org or "cfp_P" not in org:
        return None
    M = np.asarray(org["cfp_M"], float)
    P = np.asarray(org["cfp_P"], bool)
    site = np.array([i in enc or j in enc for i, j in permutations(range(8), 2)])
    if mode == "strict":
        return D.connectivity_change(M, P, site, t)
    full_P = np.asarray(org["cfp_full_P"], bool)
    return connectivity_with_mask(M, full_P.all(0), site, t)


def evoked_change(G0: np.ndarray, SE0: np.ndarray, G1: np.ndarray, SE1: np.ndarray, enc: list[int],
                  t=D.T1) -> dict | None:
    G0, SE0, G1, SE1 = map(lambda x: np.asarray(x, float), (G0, SE0, G1, SE1))
    resp = (G0 >= D.RESP["min_gain"]) & (G0 > D.RESP["se"] * SE0)
    np.fill_diagonal(resp, False)
    pairs = [(i, j) for i in range(8) for j in range(8) if resp[i, j]]
    if len(pairs) < 2:
        return None
    g0 = np.array([G0[i, j] for i, j in pairs])
    g1 = np.array([G1[i, j] for i, j in pairs])
    se = np.sqrt(np.array([SE0[i, j] ** 2 + SE1[i, j] ** 2 for i, j in pairs]))
    z = np.abs(g1 - g0) / np.maximum(se, 1e-9)
    changed = z > 1.96
    rel = (g1 - g0) / np.maximum(g0, 1e-9)
    site = np.array([i in enc or j in enc for i, j in pairs])
    frac_site = changed[site].mean() if site.any() else np.nan
    frac_rest = changed[~site].mean() if (~site).any() else np.nan
    return {"persisting": len(pairs), "frac_changed": float(changed.mean()), "abs_change": float(np.abs(rel).mean()),
            "signed_change": float(rel.mean()), "frac_site": float(frac_site), "frac_rest": float(frac_rest)}


def block_stability(a: dict, o: dict, g=D.GATE) -> dict:
    rates = np.asarray(a["rate_ratio_60s"], float)
    ga, go = np.asarray(a["gain_60s"], float), np.asarray(o["gain_60s"], float)
    n_blk = max(1, len(rates) // D.BLOCK_MIN)
    r_blks = np.array_split(rates, n_blk)
    g_blks = np.array_split(ga, n_blk)
    o_blks = np.array_split(go, n_blk)
    out = []
    for rb, gb, ob in zip(r_blks, g_blks, o_blks):
        rm = float(np.nanmean(rb))
        gm = np.nanmean(gb, axis=0)
        om = np.nanmean(ob, axis=0)
        own = np.diag(gm)
        cross = np.array([abs(gm[0, 1]), abs(gm[1, 0])])
        o_own = np.diag(om)
        in_b = bool(D.BAND[0] <= rm <= D.BAND[1])
        sep = bool(all(own[k] >= g["own_ratio"] * cross[k] and cross[k] <= g["cross_max"] for k in (0, 1)))
        kept = bool(all(own[k] >= g["keep_own"] * o_own[k] and own[k] >= 0.1 for k in (0, 1)))
        out.append({"rate_ratio": round(rm, 3), "own": [round(float(x), 3) for x in own],
                    "cross": [round(float(x), 3) for x in cross], "in_band": in_b, "separate": sep, "kept": kept,
                    "ok": bool(in_b and sep and kept)})
    return {"blocks": out, "all_blocks_ok": bool(out and all(b["ok"] for b in out) and not a.get("runaway"))}


def score_hour_core(rows: dict, offs: dict, maps: dict, g=D.GATE) -> dict:
    per, n_el, n_ok, n_all_blk = {}, 0, 0, 0
    for s_, row in rows.items():
        if row is None:
            return {"tested": False, "pass": False}
        for w in range(4):
            q, o = maps[s_]["quads"][w], offs[s_]["organoids"][w]
            if not D.eligible(o, q):
                continue
            n_el += 1
            if row.get("runaway"):
                per[f"{s_}:{w}"] = {"pass": False, "runaway": True}
                continue
            a = row["organoids"][w]
            r = D.organoid_reading(a, o, g)
            own_ge = all(x >= 0.1 for x in r["own_end"])
            ok = bool(r["in_band"] and r["separate"] and r["kept"] and own_ge)
            bs = block_stability(a, o, g)
            n_ok += int(ok)
            n_all_blk += int(bs["all_blocks_ok"])
            per[f"{s_}:{w}"] = {k: r[k] for k in ("in_band", "blocks", "minutes_in_band", "moved", "separate", "kept",
                                                  "own_end", "cross_end")} | {"own_ge_01": own_ge, "pass": ok,
                                                                               "all_blocks_ok": bs["all_blocks_ok"],
                                                                               "block_trace": bs["blocks"]}
    passed = n_el > 0 and n_ok >= g["organoids_min"] and n_ok / n_el >= g["share_min"]
    return {"tested": True, "eligible": n_el, "passing": n_ok, "all_blocks_passing": n_all_blk, "pass": bool(passed),
            "organoids": per}


def score_weights(rows: dict, wg=WEIGHT_GATE) -> dict:
    valid = [r for r in rows.values() if r is not None]
    if not valid:
        return {"tested": False, "ok": False}
    at_pre = [r["weights"]["after_pre"] for r in valid]
    at_task = [r["weights"]["after_task"] for r in valid]
    at_final = [r["weights"]["final"] for r in valid]
    tail_deltas = []
    for r in valid:
        tr = r.get("task_trace") or []
        if len(tr) >= 3:
            k_back = max(1, len(tr) // 3)
            tail_deltas.append(float(tr[-1]["ie_ratio"]) - float(tr[-1 - k_back]["ie_ratio"]))
        else:
            tail_deltas.append(0.0)
    mean_d = lambda ds, k: round(float(np.mean([d[k] for d in ds])), 4)  # noqa: E731
    max_d = lambda ds, k: round(float(max(d[k] for d in ds)), 5)  # noqa: E731
    ee_ratio = mean_d(at_task, "ee_ratio")
    ee_gt10 = mean_d(at_task, "ee_gt10")
    ee_p90 = mean_d(at_task, "ee_p90")
    ie_ratio = mean_d(at_task, "ie_ratio")
    ie_p99_max = round(float(max(d["ie_p99"] for d in at_task)), 2)
    ie_cap_max = max_d(at_task, "ie_cap")
    ie_tail_max = round(float(max(abs(x) for x in tail_deltas)), 4)
    checks = {
        "ee_gt10": ee_gt10 >= wg["ee_gt10_min"],
        "ee_ratio": wg["ee_ratio_band"][0] <= ee_ratio <= wg["ee_ratio_band"][1],
        "ie_ratio": ie_ratio <= wg["ie_ratio_max"],
        "ie_cap": ie_cap_max <= wg["ie_cap_max"],
        "ie_plateau": ie_tail_max <= wg["ie_tail_delta_max"],
    }
    return {
        "tested": True,
        "ok": bool(all(checks.values())),
        "checks": checks,
        "after_pre": {k: mean_d(at_pre, k) for k in ("ee_ratio", "ee_gt10", "ie_ratio")},
        "after_task": {"ee_ratio": ee_ratio, "ee_gt10": ee_gt10, "ee_p90": ee_p90, "ie_ratio": ie_ratio,
                       "ie_p99_max": ie_p99_max, "ie_cap_max": ie_cap_max, "ie_tail_delta_max": ie_tail_max},
        "final": {k: mean_d(at_final, k) for k in ("ee_ratio", "ee_gt10", "ie_ratio")},
        "ie_traces": {str(s_): [x["ie_ratio"] for x in r["task_trace"]] for s_, r in rows.items() if r is not None},
        "ee_gt10_traces": {str(s_): [x["ee_gt10"] for x in r["task_trace"]] for s_, r in rows.items() if r is not None},
    }


def agg_quiet(rows: dict, offs: dict, maps: dict, key: str) -> dict:
    vals = {m: [] for m in ("rate_hz", "bursts_min", "burst_ms", "local_share")}
    for s_, row in rows.items():
        if row is None or row.get("runaway"):
            continue
        for w in range(4):
            if not D.eligible(offs[s_]["organoids"][w], maps[s_]["quads"][w]):
                continue
            q = row["organoids"][w].get(key) or {}
            for m in vals:
                if q.get(m) is not None:
                    vals[m].append(float(q[m]))
    return {m: (None if not xs else round(float(np.median(xs)), 4)) for m, xs in vals.items()}


def load_row(out: Path, stem: str) -> dict | None:
    p = out / "jobs" / f"{stem}.json"
    if not p.exists():
        return None
    row = json.loads(p.read_text())
    for o in row.get("organoids", []):
        o["runaway"] = bool(row.get("runaway"))
    return row


def summarize_tier1(seeds: tuple[int, ...], rules: tuple[str, ...], pz: dict, maps: dict, off_rows: dict,
                    long_by_rule: dict, unstim_by_rule: dict, used_h: float) -> dict:
    off_check = D.model_check(maps, off_rows) if all(off_rows.get(s_) is not None for s_ in seeds) else {"tested": False}
    el = [(s_, w) for s_ in seeds for w in range(4)
          if maps.get(s_) is not None and off_rows.get(s_) is not None
          and D.eligible(off_rows[s_]["organoids"][w], maps[s_]["quads"][w])]
    off_cfp_strict = [org_connectivity(off_rows[s_]["organoids"][w], maps[s_]["quads"][w]["enc"], "strict")
                      for s_, w in el if not off_rows[s_].get("runaway")]
    off_cfp_full = [org_connectivity(off_rows[s_]["organoids"][w], maps[s_]["quads"][w]["enc"], "full")
                    for s_, w in el if not off_rows[s_].get("runaway")]
    off_ev = [evoked_change(maps[s_]["maps"][w], maps[s_]["maps_se"][w], off_rows[s_]["map_after"][w],
                            off_rows[s_]["map_after_se"][w], maps[s_]["quads"][w]["enc"])
              for s_, w in el if off_rows[s_].get("map_after") is not None]
    by_rule = {}
    for rn in rules:
        lrows = long_by_rule.get(rn, {})
        urows = unstim_by_rule.get(rn, {})
        has_long = all(lrows.get(s_) is not None for s_ in seeds)
        has_unstim = all(urows.get(s_) is not None for s_ in seeds)
        if not has_long:
            by_rule[rn] = {"tested": False, "pass": False}
            continue
        hour_f4 = D.arm_summary(lrows, off_rows, maps)
        hour_core = score_hour_core(lrows, off_rows, maps)
        w_long = score_weights(lrows)
        t3 = {"off": D.t3_report(off_rows, off_rows, maps), "long": D.t3_report(lrows, off_rows, maps)}
        entry = {
            "tested": True,
            "runaways": sum(bool(lrows[s_].get("runaway")) for s_ in seeds),
            "hour_f4": hour_f4,
            "hour_core": hour_core,
            "t3_first_vs_rest": t3,
            "weights_long": w_long,
            "quiet_before": agg_quiet(lrows, off_rows, maps, "quiet_before"),
            "quiet_after": agg_quiet(lrows, off_rows, maps, "quiet_after"),
        }
        if has_unstim:
            w_un = score_weights(urows)
            ls = [org_connectivity(lrows[s_]["organoids"][w], maps[s_]["quads"][w]["enc"], "strict")
                  for s_, w in el if not lrows[s_].get("runaway")]
            us = [org_connectivity(urows[s_]["organoids"][w], maps[s_]["quads"][w]["enc"], "strict")
                  for s_, w in el if not urows[s_].get("runaway")]
            lf = [org_connectivity(lrows[s_]["organoids"][w], maps[s_]["quads"][w]["enc"], "full")
                  for s_, w in el if not lrows[s_].get("runaway")]
            uf = [org_connectivity(urows[s_]["organoids"][w], maps[s_]["quads"][w]["enc"], "full")
                  for s_, w in el if not urows[s_].get("runaway")]
            lev = [evoked_change(maps[s_]["maps"][w], maps[s_]["maps_se"][w], lrows[s_]["map_after"][w],
                                 lrows[s_]["map_after_se"][w], maps[s_]["quads"][w]["enc"])
                   for s_, w in el if lrows[s_].get("map_after") is not None]
            uev = [evoked_change(maps[s_]["maps"][w], maps[s_]["maps_se"][w], urows[s_]["map_after"][w],
                                 urows[s_]["map_after_se"][w], maps[s_]["quads"][w]["enc"])
                   for s_, w in el if urows[s_].get("map_after") is not None]
            t1_strict = D.t1_reading(ls, us)
            t1_full = D.t1_reading(lf, uf)
            t1_ev = D.t1_reading(lev, uev)
            t1_ok = bool(t1_strict["pass"] if t1_strict["tested"] else t1_full["pass"])
            entry |= {
                "weights_unstim": w_un,
                "t1_strict": t1_strict,
                "t1_full_persist": t1_full,
                "t1_evoked": t1_ev,
                "t1_detail": {
                    "strict_n": [sum(x is not None for x in ls), sum(x is not None for x in us)],
                    "full_persisting_mean": round(float(np.mean([x["persisting"] for x in lf if x])), 2)
                    if any(lf) else 0.0,
                    "long_full_frac": round(float(np.mean([x["frac_changed"] for x in lf if x])), 4) if any(lf) else None,
                    "unstim_full_frac": round(float(np.mean([x["frac_changed"] for x in uf if x])), 4) if any(uf) else None,
                    "long_ev_frac": round(float(np.mean([x["frac_changed"] for x in lev if x])), 4) if any(lev) else None,
                    "unstim_ev_frac": round(float(np.mean([x["frac_changed"] for x in uev if x])), 4) if any(uev) else None,
                },
                "pass": bool(hour_f4["pass"] and w_long["ok"] and t1_ok),
            }
        else:
            entry["pass"] = False
        by_rule[rn] = entry
    off_rows_ok = [r for r in off_rows.values() if r is not None]
    all_rows = [r for r in maps.values() if r] + off_rows_ok + [
        r for d in (long_by_rule, unstim_by_rule) for rs in d.values() for r in rs.values() if r]
    gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
    return {
        "rule": RULE,
        "arm": ARM_NAME,
        "seeds": list(seeds),
        "rules": list(rules),
        "proto": pz,
        "gpu_h": gpu_h,
        "used_h": round(used_h, 3),
        "off_check": off_check,
        "off_controls": {
            "quiet_before": agg_quiet(off_rows, off_rows, maps, "quiet_before") if off_rows_ok else {},
            "quiet_after": agg_quiet(off_rows, off_rows, maps, "quiet_after") if off_rows_ok else {},
            "cfp_strict_n": sum(x is not None for x in off_cfp_strict),
            "cfp_full_frac": round(float(np.mean([x["frac_changed"] for x in off_cfp_full if x])), 4)
            if any(off_cfp_full) else None,
            "evoked_frac": round(float(np.mean([x["frac_changed"] for x in off_ev if x])), 4) if any(off_ev) else None,
        },
        "by_rule": by_rule,
        "pass": bool(any(v.get("pass") for v in by_rule.values())),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/tier1_v2")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--rules", nargs="+", default=list(RULES), choices=list(RULES))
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
    pz = dict(SMOKE_PROTO) if a.smoke else dict(PROTO)
    seeds = (0,) if a.smoke else SEEDS
    rules = (a.rules[0],) if a.smoke else tuple(a.rules)
    used_h = 0.0

    def run_and_budget(fn, jobs):
        nonlocal used_h
        if a.score_only or not jobs:
            return []
        res = S1.run_pool(fn, jobs, a.workers)
        used_h = S1.add_budget(out, res)
        return res

    map_jobs = [(ARM_NAME, ARM_PARAMS, s_, pz, model, str(out)) for s_ in seeds]
    if not a.score_only:
        run_and_budget(_safe_map, map_jobs)
    maps = {s_: load_row(out, map_stem(ARM_NAME, ARM_PARAMS, s_, pz, model)) for s_ in seeds}

    off_jobs = [("off_long", ARM_NAME, ARM_PARAMS, "off", PLAST_CFGS["off"], s_, pz, model, str(out)) for s_ in seeds]
    if not a.score_only and (a.smoke or used_h < BUDGET_H):
        run_and_budget(_safe_endurance, off_jobs)
    off_rows = {s_: load_row(out, run_stem("off_long", ARM_NAME, ARM_PARAMS, "off", PLAST_CFGS["off"], s_, pz, model))
                for s_ in seeds}

    long_by_rule = {rn: {} for rn in rules}
    unstim_by_rule = {rn: {} for rn in rules}

    def save_now():
        b_path = out / "budget.json"
        bh = json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0 if b_path.exists() else None
        summary = summarize_tier1(seeds, rules, pz, maps, off_rows, long_by_rule, unstim_by_rule,
                                  0.0 if bh is None else bh)
        if bh is None:
            summary["used_h"] = summary["gpu_h"]
        (out / "tier1.json").write_text(json.dumps(summary, indent=1))
        return summary

    if not a.score_only:
        save_now()
    for rn in rules:
        cfg = PLAST_CFGS[rn]
        ljobs = [("long", ARM_NAME, ARM_PARAMS, rn, cfg, s_, pz, model, str(out)) for s_ in seeds]
        if not a.score_only and (a.smoke or used_h < BUDGET_H):
            run_and_budget(_safe_endurance, ljobs)
        long_by_rule[rn] = {s_: load_row(out, run_stem("long", ARM_NAME, ARM_PARAMS, rn, cfg, s_, pz, model))
                            for s_ in seeds}
        if not a.score_only:
            save_now()
        ujobs = [("unstim", ARM_NAME, ARM_PARAMS, rn, cfg, s_, pz, model, str(out)) for s_ in seeds]
        if not a.score_only and (a.smoke or used_h < BUDGET_H):
            run_and_budget(_safe_endurance, ujobs)
        unstim_by_rule[rn] = {s_: load_row(out, run_stem("unstim", ARM_NAME, ARM_PARAMS, rn, cfg, s_, pz, model))
                              for s_ in seeds}
        if not a.score_only:
            save_now()
    summary = save_now()
    print(json.dumps({
        "pass": summary["pass"],
        "gpu_h": summary["gpu_h"],
        "eligible": summary["off_check"].get("eligible"),
        "by_rule": {rn: {
            "pass": v.get("pass"),
            "hour_f4": (v.get("hour_f4") or {}).get("pass"),
            "hour_core": (v.get("hour_core") or {}).get("pass"),
            "weights_ok": (v.get("weights_long") or {}).get("ok"),
            "t1_strict": (v.get("t1_strict") or {}).get("pass"),
            "t1_full": (v.get("t1_full_persist") or {}).get("pass"),
        } for rn, v in summary["by_rule"].items()},
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()
