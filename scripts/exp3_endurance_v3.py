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
import burst_rise as BR
import closed_loop_vestibular as clv
import drift_organoid as D
import stage1_v2 as S1
import structure_organoid as S
import tier1_b2_v2 as TB2
import tier1_v2 as T1
import tier2_v2 as T2
import twin_card as TC
import v3_common as V3

from biocompute.runguard import Guard, job_key

BUDGET_H_60M = 48.0
BUDGET_H_180M = 30.0
RULE_NAME = "rev_mir_05"
PLAST_CFGS = {
    "off": {"rule": "off"},
    RULE_NAME: dict(V3.PLAST_BASE),
}
PROTO_60M = dict(
    warm_s=30.0,
    spont_s=1200.0,
    block_s=300.0,
    task_s=3600.0,
    minute_s=60.0,
    slot_ms=4000.0,
    pulse_gap_ms=10.0,
    charge_pc=400.0,
    chunk_ms=1000.0,
    map_stims=38,
    map_isi_ms=200.0,
)
PROTO_180M = dict(PROTO_60M) | {"task_s": 10800.0}
SMOKE_PROTO = dict(
    warm_s=1.0,
    spont_s=16.0,
    block_s=4.0,
    task_s=30.0,
    minute_s=7.5,
    slot_ms=2000.0,
    pulse_gap_ms=10.0,
    charge_pc=400.0,
    chunk_ms=500.0,
    map_stims=4,
    map_isi_ms=200.0,
)
RULE_60M = dict(
    twin="Frozen Digital Twin v2.0 (b2_a6_mid + rev_mir_05, zero retuning) on n=8 fresh chips (seeds 18-25 = 32 organoids)",
    registration="Specified in advance via local git commit before GPU launch (no git push / no external timestamp)",
    protocol="Unchanged 60-min 0.25 Hz doublet endurance (off_long, long, unstim: 20 min spont_before + 60 min task/quiet "
             "+ 20 min spont_after + frozen map_after), logging E->E, E->I, and I->E remodeling per minute",
    primary="32-organoid replication gate: 0 runaways across all 8 chips, >=24/32 (75%) off_sep-eligible organoids "
            "(coverage bar), >=60% of eligible passing core endurance gates (all 6 ten-min blocks in [2/3, 1.5]x off, "
            "end-of-hour own>=2*cross & cross<=1.0, kept>=0.50x off & >=0.1, no_hot_wire<=2.0x off), AND WEIGHT_GATE "
            "using explicit final 20-minute tail drift (min 40->60, |d_ie|<=0.05)",
    secondary="Per-chip breakdown, 55% retention sensitivity, legacy 8-well gate, and all three le Feber T1 tiers "
              "(t1_strict, t1_full_persist fallback, t1_evoked)",
    cap_h=BUDGET_H_60M,
)
RULE_180M = dict(
    twin="Exploratory 3-hour extension on nested subset seeds 18-19 (2 fresh chips = 8 organoids), zero retuning",
    registration="Specified in advance via local git commit before GPU launch (no git push / no external timestamp)",
    protocol="Identical 0.25 Hz doublet protocol with task_s=10800 s (180 min = 18 ten-min blocks), explicit final "
             "20-minute inhibitory tail contrast (min 160->180) plus legacy final-third (min 120->180) reported separately",
    cap_h=BUDGET_H_180M,
)


def run_stem_v3(mode: str, kind: str, rule_name: str, rule_cfg: dict, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"v3_e3_{mode}_{kind}_s{seed}_{rule_name}", {
        "mode": mode,
        "kind": kind,
        "params": V3.ARM_PARAMS,
        "rule": rule_name,
        "plast": rule_cfg,
        "seed": seed,
        "proto": pz,
        "model": model,
    })


def eval_endurance_v3(job: tuple) -> dict:
    mode, kind, rule_name, rule_cfg, seed, pz, pz_map, model, out, map_dir = job
    stem = run_stem_v3(mode, kind, rule_name, rule_cfg, seed, pz, model)
    path = Path(out) / "jobs" / f"{stem}.json"
    prov = V3.runtime_provenance()
    if path.exists():
        ex = json.loads(path.read_text())
        V3.assert_provenance_match(ex, prov, path)
        return ex
    mp, targets = V3.load_map_v3(Path(map_dir), seed, pz_map, model)
    rest_hz = mp["rest_hz_per_organoid"]
    quads = mp["quads"]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"e3_{mode}:{kind}:s{seed}:{rule_name}", Path(out) / "heartbeat")
    dev, masks = V3.build_dev_v3(V3.ARM_PARAMS, seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    c.plasticity = V3.make_v3_rules(rule_cfg, c, targets.to(c.device))
    spont_mins = max(1, int(round(pz["spont_s"] / pz["minute_s"])))
    task_mins = max(1, int(round(pz["task_s"] / pz["minute_s"])))
    pre_et, pre_ec, pre_trace = [], [], []
    pre_t0 = float(c.t_ms)
    dropped0 = dev.pulses_dropped
    for mi in range(spont_mins):
        lch = T1.step_quiet_minute(dev, pz["minute_s"], pz["chunk_ms"], g, stem, f"spont_pre_m{mi + 1}", pre_et, pre_ec)
        pre_trace.append({"min": mi + 1, "rate_ratio": T1.well_rates_from_spikes(lch, pz["minute_s"], rest_hz)}
                         | V3.weight_snapshot_full(c, masks))
    w_after_pre = V3.weight_snapshot_full(c, masks)

    task_et, task_ec, st_t, st_k, task_trace = [], [], [], [], []
    task_t0 = float(c.t_ms)
    runaway = False
    slots_per_min = max(1, int(round(pz["minute_s"] * 1000.0 / pz["slot_ms"])))
    amp = pz["charge_pc"] / S1.F.MAX_PC
    slot_idx = 0
    for mi in range(task_mins):
        if kind == "unstim":
            lch = T1.step_quiet_minute(dev, pz["minute_s"], pz["chunk_ms"], g, stem, f"quiet_m{mi + 1}", task_et, task_ec)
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
                    n = len(chans)
                    T2.deliver_pulses(dev, chans * 2, [0.0] * n + [pz["pulse_gap_ms"]] * n, [amp] * (2 * n))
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
        rr_min = T1.well_rates_from_spikes(lch, pz["minute_s"], rest_hz)
        task_trace.append({"min": mi + 1, "rate_ratio": rr_min} | V3.weight_snapshot_full(c, masks))
        min_ch = np.concatenate(lch) if lch else np.zeros(0, np.int16)
        cur_hz = len(min_ch) / (dev.n_channels * pz["minute_s"])
        if cur_hz > D.RUNAWAY * max(float(np.mean(rest_hz)), 0.1):
            runaway = f"electrode rate {cur_hz:.3g} Hz > {D.RUNAWAY}x rest in minute {mi + 1}"
            break

    g.check(dev.pulses_dropped == dropped0, f"{dev.pulses_dropped - dropped0} pulses dropped")
    w_after_task = V3.weight_snapshot_full(c, masks)
    post_et, post_ec, post_trace = [], [], []
    post_t0 = float(c.t_ms)
    map_after_g, map_after_se = None, None
    if not runaway:
        for mi in range(spont_mins):
            lch = T1.step_quiet_minute(dev, pz["minute_s"], pz["chunk_ms"], g, stem, f"spont_post_m{mi + 1}", post_et, post_ec)
            post_trace.append({"min": mi + 1, "rate_ratio": T1.well_rates_from_spikes(lch, pz["minute_s"], rest_hz)}
                              | V3.weight_snapshot_full(c, masks))
        w_final = V3.weight_snapshot_full(c, masks)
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
            _, P_full_post = D.block_strengths(T_post, CH_post.astype(int), chans, post_t0, post_t0 + pz["spont_s"] * 1000.0)
            org["cfp_M"] = np.round(M_all, 6).tolist()
            org["cfp_P"] = P_all.astype(int).tolist()
            org["cfp_full_P"] = np.stack([P_full_pre, P_full_post]).astype(int).tolist()
        organoids.append(org)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".spont.npz"), pre_t_ms=T_pre, pre_ch=CH_pre, pre_t0_ms=pre_t0,
                        post_t_ms=T_post, post_ch=CH_post, post_t0_ms=post_t0, spont_s=float(pz["spont_s"]))
    res = {
        "kind": kind,
        "mode": mode,
        "name": V3.ARM_NAME,
        "plast": rule_name,
        "stem": stem,
        "seed": seed,
        "provenance": prov,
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
    clv.write_json(path, res)
    g.beat(1, 1, force=True, wall_s=res["wall_s"])
    on_gpu = c.device.type == "cuda"
    del dev, c
    if on_gpu:
        torch.cuda.empty_cache()
    return res


def _safe_endurance_v3(job):
    try:
        return eval_endurance_v3(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def ie_tail_contrasts(task_trace: list[dict], window_min: int = 20) -> tuple[float, float]:
    n = len(task_trace)
    if n < 2:
        return 0.0, 0.0
    k_win = min(int(window_min), n - 1)
    d_win = float(task_trace[-1]["ie_ratio"]) - float(task_trace[-1 - k_win]["ie_ratio"])
    k_third = max(1, n // 3) if n >= 3 else 1
    d_third = float(task_trace[-1]["ie_ratio"]) - float(task_trace[-1 - k_third]["ie_ratio"])
    return round(d_win, 4), round(d_third, 4)


def score_weights_v3(rows: dict, wg=T1.WEIGHT_GATE, tail_window_min: int = 20) -> dict:
    valid = [r for r in rows.values() if r is not None]
    if not valid:
        return {"tested": False, "ok": False}
    at_pre = [r["weights"]["after_pre"] for r in valid]
    at_task = [r["weights"]["after_task"] for r in valid]
    at_final = [r["weights"]["final"] for r in valid]
    d20_list, d3_list = [], []
    for r in valid:
        d20, d3 = ie_tail_contrasts(r.get("task_trace") or [], tail_window_min)
        d20_list.append(d20)
        d3_list.append(d3)
    mean_d = lambda ds, k: round(float(np.mean([d[k] for d in ds])), 4)
    max_d = lambda ds, k: round(float(max(d[k] for d in ds)), 5)
    ee_ratio = mean_d(at_task, "ee_ratio")
    ee_gt10 = mean_d(at_task, "ee_gt10")
    ee_p90 = mean_d(at_task, "ee_p90")
    ei_ratio = mean_d(at_task, "ei_ratio")
    ei_gt10 = mean_d(at_task, "ei_gt10")
    ei_p90 = mean_d(at_task, "ei_p90")
    ie_ratio = mean_d(at_task, "ie_ratio")
    ie_gt10 = mean_d(at_task, "ie_gt10")
    ie_p99_max = round(float(max(d["ie_p99"] for d in at_task)), 2)
    ie_cap_max = max_d(at_task, "ie_cap")
    ie_tail_20m_max = round(float(max(abs(x) for x in d20_list)), 4)
    ie_tail_third_max = round(float(max(abs(x) for x in d3_list)), 4)
    checks = {
        "ee_gt10": ee_gt10 >= wg["ee_gt10_min"],
        "ee_ratio": wg["ee_ratio_band"][0] <= ee_ratio <= wg["ee_ratio_band"][1],
        "ie_ratio": ie_ratio <= wg["ie_ratio_max"],
        "ie_cap": ie_cap_max <= wg["ie_cap_max"],
        "ie_plateau_20m": ie_tail_20m_max <= wg["ie_tail_delta_max"],
    }
    return {
        "tested": True,
        "ok": bool(all(checks.values())),
        "checks": checks,
        "tail_window_min": int(tail_window_min),
        "after_pre": {k: mean_d(at_pre, k) for k in ("ee_ratio", "ee_gt10", "ei_ratio", "ei_gt10", "ie_ratio")},
        "after_task": {
            "ee_ratio": ee_ratio,
            "ee_gt10": ee_gt10,
            "ee_p90": ee_p90,
            "ei_ratio": ei_ratio,
            "ei_gt10": ei_gt10,
            "ei_p90": ei_p90,
            "ie_ratio": ie_ratio,
            "ie_gt10": ie_gt10,
            "ie_p99_max": ie_p99_max,
            "ie_cap_max": ie_cap_max,
            "ie_tail_20m_max": ie_tail_20m_max,
            "ie_tail_third_max": ie_tail_third_max,
        },
        "final": {k: mean_d(at_final, k) for k in ("ee_ratio", "ee_gt10", "ei_ratio", "ei_gt10", "ie_ratio")},
        "ie_traces": {str(s_): [x["ie_ratio"] for x in r["task_trace"]] for s_, r in rows.items() if r is not None},
        "ee_gt10_traces": {str(s_): [x["ee_gt10"] for x in r["task_trace"]] for s_, r in rows.items() if r is not None},
        "ei_gt10_traces": {str(s_): [x["ei_gt10"] for x in r["task_trace"]] for s_, r in rows.items() if r is not None},
        "ee_traces": {str(s_): [x["ee_ratio"] for x in r["task_trace"]] for s_, r in rows.items() if r is not None},
    }


def summarize_v3(mode: str, seeds: tuple[int, ...], pz: dict, maps: dict, off_rows: dict, long_rows: dict,
                 unstim_rows: dict, used_h: float, smoke: bool = False) -> dict:
    total_wells = 4 * len(seeds)
    min_el = 1 if smoke else (24 if len(seeds) >= 8 else max(5, int(math.ceil(0.625 * total_wells))))
    has_off = all(off_rows.get(s_) is not None for s_ in seeds)
    el = [(s_, w) for s_ in seeds for w in range(4)
          if maps.get(s_) is not None and off_rows.get(s_) is not None
          and TB2.off_sep_eligible(off_rows[s_]["organoids"][w], maps[s_]["quads"][w])]
    has_long = all(long_rows.get(s_) is not None for s_ in seeds)
    has_unstim = all(unstim_rows.get(s_) is not None for s_ in seeds)
    entry = {"tested": False, "pass": False}
    if has_off and has_long:
        hour_rel_50 = TB2.score_hour_rel(long_rows, off_rows, maps, g=D.GATE)
        gate_55 = dict(D.GATE) | {"keep_own": 0.55}
        hour_rel_55 = TB2.score_hour_rel(long_rows, off_rows, maps, g=gate_55)
        runaways = sum(int(bool(long_rows[s_].get("runaway"))) for s_ in seeds)
        n_el = int(hour_rel_50["eligible"])
        n_pass_50 = int(hour_rel_50["passing_core"])
        n_pass_55 = int(hour_rel_55["passing_core"])
        coverage_ok = bool(n_el >= min_el)
        share_ok_50 = bool(n_el > 0 and n_pass_50 / n_el >= D.GATE["share_min"])
        per_chip = {}
        for s_ in seeds:
            c_el = [w for w in range(4) if f"{s_}:{w}" in hour_rel_50["organoids"]]
            c_ok50 = [w for w in c_el if hour_rel_50["organoids"][f"{s_}:{w}"].get("pass_core")]
            c_ok55 = [w for w in c_el if hour_rel_55["organoids"][f"{s_}:{w}"].get("pass_core")]
            per_chip[str(s_)] = {
                "runaway": bool(long_rows[s_].get("runaway")),
                "eligible": len(c_el),
                "passing_50": len(c_ok50),
                "passing_55": len(c_ok55),
                "ie_tail_20m": ie_tail_contrasts(long_rows[s_]["task_trace"], 20)[0],
                "ie_tail_third": ie_tail_contrasts(long_rows[s_]["task_trace"], 20)[1],
            }
        w_long = score_weights_v3(long_rows, tail_window_min=20)
        entry = {
            "tested": True,
            "mode": mode,
            "exploratory": mode == "180m",
            "total_wells": total_wells,
            "min_eligible_required": min_el,
            "coverage_ok": coverage_ok,
            "runaways": runaways,
            "zero_runaways": runaways == 0,
            "eligible": n_el,
            "passing_50": n_pass_50,
            "passing_55": n_pass_55,
            "passing_share_50": round(n_pass_50 / max(n_el, 1), 4),
            "passing_share_55": round(n_pass_55 / max(n_el, 1), 4),
            "per_chip": per_chip,
            "hour_rel_50": hour_rel_50,
            "hour_rel_55": hour_rel_55,
            "weights_long": w_long,
            "quiet_before": TB2.agg_quiet_el(long_rows, el, "quiet_before"),
            "quiet_after": TB2.agg_quiet_el(long_rows, el, "quiet_after"),
        }
        if has_unstim:
            w_un = score_weights_v3(unstim_rows, tail_window_min=20)
            ls = [T1.org_connectivity(long_rows[s_]["organoids"][w], maps[s_]["quads"][w]["enc"], "strict")
                  for s_, w in el if not long_rows[s_].get("runaway")]
            us = [T1.org_connectivity(unstim_rows[s_]["organoids"][w], maps[s_]["quads"][w]["enc"], "strict")
                  for s_, w in el if not unstim_rows[s_].get("runaway")]
            lf = [T1.org_connectivity(long_rows[s_]["organoids"][w], maps[s_]["quads"][w]["enc"], "full")
                  for s_, w in el if not long_rows[s_].get("runaway")]
            uf = [T1.org_connectivity(unstim_rows[s_]["organoids"][w], maps[s_]["quads"][w]["enc"], "full")
                  for s_, w in el if not unstim_rows[s_].get("runaway")]
            lev = [T1.evoked_change(maps[s_]["maps"][w], maps[s_]["maps_se"][w], long_rows[s_]["map_after"][w],
                                    long_rows[s_]["map_after_se"][w], maps[s_]["quads"][w]["enc"])
                   for s_, w in el if long_rows[s_].get("map_after") is not None]
            uev = [T1.evoked_change(maps[s_]["maps"][w], maps[s_]["maps_se"][w], unstim_rows[s_]["map_after"][w],
                                    unstim_rows[s_]["map_after_se"][w], maps[s_]["quads"][w]["enc"])
                   for s_, w in el if unstim_rows[s_].get("map_after") is not None]
            t1_strict = D.t1_reading(ls, us)
            t1_full = D.t1_reading(lf, uf)
            t1_ev = D.t1_reading(lev, uev)
            t1_ok = bool(t1_strict["pass"] if t1_strict["tested"] else t1_full["pass"])
            endurance_primary_pass = bool(runaways == 0 and coverage_ok and share_ok_50 and w_long["ok"])
            entry |= {
                "weights_unstim": w_un,
                "t1_strict": t1_strict,
                "t1_full_persist": t1_full,
                "t1_evoked": t1_ev,
                "t1_detail": {
                    "strict_n": [sum(x is not None for x in ls), sum(x is not None for x in us)],
                    "full_persisting_mean": round(float(np.mean([x["persisting"] for x in lf if x])), 2) if any(lf) else 0.0,
                    "long_full_frac": round(float(np.mean([x["frac_changed"] for x in lf if x])), 4) if any(lf) else None,
                    "unstim_full_frac": round(float(np.mean([x["frac_changed"] for x in uf if x])), 4) if any(uf) else None,
                    "long_ev_frac": round(float(np.mean([x["frac_changed"] for x in lev if x])), 4) if any(lev) else None,
                    "unstim_ev_frac": round(float(np.mean([x["frac_changed"] for x in uev if x])), 4) if any(uev) else None,
                },
                "t1_ok": t1_ok,
                "endurance_primary_pass": endurance_primary_pass,
                "pass": bool(endurance_primary_pass and t1_ok),
                "legacy_pooled_pass": bool(hour_rel_50["pass"] and w_long["ok"] and t1_ok),
            }
        else:
            entry["endurance_primary_pass"] = False
            entry["pass"] = False
    all_rows = [r for d in (maps, off_rows, long_rows, unstim_rows) for r in d.values() if r is not None]
    gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
    return {
        "rule": RULE_180M if mode == "180m" else RULE_60M,
        "mode": mode,
        "arm": V3.ARM_NAME,
        "params": V3.ARM_PARAMS,
        "plast": PLAST_CFGS,
        "seeds": list(seeds),
        "proto": pz,
        "gpu_h": gpu_h,
        "used_h": round(used_h, 3),
        "provenance_check": V3.check_provenance(all_rows),
        "off_sep_eligible": len(el),
        RULE_NAME: entry,
        "pass": bool(entry.get("pass")),
    }


def _run_mode(mode: str, out: Path, map_dir: Path, workers: int, smoke: bool, score_only: bool) -> dict:
    model = dict(S1.SMOKE_MODEL) if smoke else {}
    pz_map = dict(V3.SMOKE_MAP) if smoke else dict(V3.PROTO_MAP)
    pz = dict(SMOKE_PROTO) if smoke else (dict(PROTO_180M) if mode == "180m" else dict(PROTO_60M))
    seeds = (V3.DEV_SEED,) if smoke else (V3.SEEDS_3HR if mode == "180m" else V3.SEEDS_8)
    cap_h = BUDGET_H_180M if mode == "180m" else BUDGET_H_60M
    sub_out = out / mode
    sub_out.mkdir(parents=True, exist_ok=True)
    b_init = sub_out / "budget.json"
    used_h = float(json.loads(b_init.read_text()).get("gpu_s", 0.0)) / 3600.0 if (not smoke and b_init.exists()) else 0.0

    def run_and_budget(fn, jobs):
        nonlocal used_h
        if score_only or not jobs:
            return []
        t0 = time.time()
        res = S1.run_pool(fn, jobs, workers)
        used_h = V3.add_wall_budget(sub_out, res, time.time() - t0)
        return res

    def load_row(stem: str, base_dir: Path):
        p = base_dir / "jobs" / f"{stem}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def save_now():
        maps = {s_: load_row(V3.map_stem_v3(s_, pz_map, model), map_dir) for s_ in seeds}
        off_r = {s_: load_row(run_stem_v3(mode, "off_long", "off", PLAST_CFGS["off"], s_, pz, model), sub_out) for s_ in seeds}
        long_r = {s_: load_row(run_stem_v3(mode, "long", RULE_NAME, PLAST_CFGS[RULE_NAME], s_, pz, model), sub_out) for s_ in seeds}
        un_r = {s_: load_row(run_stem_v3(mode, "unstim", RULE_NAME, PLAST_CFGS[RULE_NAME], s_, pz, model), sub_out) for s_ in seeds}
        b_path = sub_out / "budget.json"
        uh = json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0 if b_path.exists() else used_h
        summary = summarize_v3(mode, seeds, pz, maps, off_r, long_r, un_r, uh, smoke=smoke)
        clv.write_json(sub_out / f"exp3_{mode}.json", summary)
        return summary

    if not score_only:
        mjobs = [(sd, pz_map, model, str(map_dir)) for sd in seeds if not V3.map_ready_v3(map_dir, sd, pz_map, model)]
        run_and_budget(V3.safe_map_v3, mjobs)
        save_now()
        todo = []
        for kind, rn in (("off_long", "off"), ("long", RULE_NAME), ("unstim", RULE_NAME)):
            for sd in seeds:
                st = run_stem_v3(mode, kind, rn, PLAST_CFGS[rn], sd, pz, model)
                if not (sub_out / "jobs" / f"{st}.json").exists():
                    todo.append((mode, kind, rn, PLAST_CFGS[rn], sd, pz, pz_map, model, str(sub_out), str(map_dir)))
        if workers > 1 and len(todo) > 1:
            for i in range(0, len(todo), workers):
                if not smoke and used_h >= cap_h:
                    break
                run_and_budget(_safe_endurance_v3, todo[i : i + workers])
                save_now()
        else:
            for j in todo:
                if not smoke and used_h >= cap_h:
                    break
                run_and_budget(_safe_endurance_v3, [j])
                save_now()

    return save_now()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/v3_suite/exp3_endurance")
    ap.add_argument("--map-dir", default="")
    ap.add_argument("--mode", choices=("60m", "180m", "both"), default="60m")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    import faulthandler

    faulthandler.register(signal.SIGUSR1)
    torch.set_num_threads(4)
    out = Path(a.out) / "smoke" if a.smoke else Path(a.out)
    map_dir = Path(a.map_dir) if (a.map_dir and not a.smoke) else (out / "maps")
    if a.smoke and not a.score_only:
        shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    map_dir.mkdir(parents=True, exist_ok=True)
    modes = ("60m", "180m") if a.mode == "both" else (a.mode,)
    report = {}
    for m in modes:
        s = _run_mode(m, out, map_dir, a.workers, a.smoke, a.score_only)
        r = s.get(RULE_NAME) or {}
        report[m] = {
            "pass": s["pass"],
            "endurance_primary_pass": r.get("endurance_primary_pass"),
            "runaways": r.get("runaways"),
            "eligible": r.get("eligible"),
            "passing_50": r.get("passing_50"),
            "passing_55": r.get("passing_55"),
            "weights_ok": (r.get("weights_long") or {}).get("ok"),
            "ie_tail_20m_max": ((r.get("weights_long") or {}).get("after_task") or {}).get("ie_tail_20m_max"),
            "t1_ok": r.get("t1_ok"),
            "gpu_h": s["gpu_h"],
        }
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
