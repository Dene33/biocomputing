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
import burst_rise as BR  # noqa: E402
import closed_loop_vestibular as clv  # noqa: E402
import drift_organoid as D  # noqa: E402
import stage1_v2 as S1  # noqa: E402
import stage19_v2 as S19  # noqa: E402
import stage2b_polish_v2 as S2B  # noqa: E402
import structure_organoid as S  # noqa: E402
import tier1_v2 as T1  # noqa: E402
import tier2_v2 as T2  # noqa: E402
import tier2_opt1_v2 as TO1  # noqa: E402
import twin_card as TC  # noqa: E402

from biocompute.device import SimulatedBiocomputer  # noqa: E402
from biocompute.runguard import Guard, job_key  # noqa: E402

BUDGET_H = 7.0
ARM_NAME = "b2_a6_mid"
ARM_PARAMS = dict(S2B.B2_BASE)
SEEDS = (0, 1)
RULE_NAME = "rev_mir_05"
PLAST_CFGS = {
    "off": {"rule": "off"},
    RULE_NAME: dict(TO1.PLAST_OPT1["rev_mir_is3"]),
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
    slot_ms=4000.0,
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
    slot_ms=2000.0,
    pulse_gap_ms=10.0,
    charge_pc=400.0,
    chunk_ms=500.0,
)
RULE = dict(
    model="b2_a6_mid (frozen Stage 2C hold-out PASS winner, zero retuning) across seeds 0 and 1 (8 organoids)",
    plast="rev_mir_05: integral-balanced mirror reversed STDP (a_plus=0.012, a_minus=0.010, tau=20/20 ms, reversed=True, "
          "multiplicative=False, stdp_scale=0.05, het_beta=1e-3) + slow non-ratcheting InhibitoryScaling "
          "(eta=3e-7, tau=20 s, min_scale=0.88, max_scale=2.5, w_max_inh=30.0, unfloored 600 s rest targets)",
    protocol="per seed: map (30 s warm, 600 s quiet rest for unfloored targets & rest_hz, 38x8 map at 200 ms & 400 pC "
             "for quads & map_before); then off_long, long (60 min doublet_025hz: 2x400 pC @ 0.25 Hz, slot_ms=4000 ms), "
             "and unstim (60 min quiet with plasticity ON): 30 s warm -> plasticity ON -> 20 min spont_before (4x5 min "
             "CFP blocks) -> 60 min task/quiet with per-minute weight, rate & gain traces -> 20 min spont_after "
             "(4x5 min CFP blocks) -> frozen 38x8 map_after readout; hard stop for Digital Twin v2.0 right after completion",
    gates="Step 3B PASS requires: (1) hour_rel_core pass across off_sep-eligible organoids (>=5 eligible, >=5 & >=60% "
          "passing: 0 runaways, all 6 ten-min blocks active_hz/off_hz in [2/3, 1.5], end-of-hour separate own>=2*cross "
          "& cross<=1.0, kept>=0.5x off & >=0.1, no_hot_wire<=2.0x off; hour_rel_f4 adding moved<=1, all_blocks_passing, "
          "and legacy D.arm_summary reported alongside); (2) unchanged T1.WEIGHT_GATE at t=80 min (ee_gt10>=0.05, "
          "ee_ratio in [0.85, 1.15], ie_ratio<=2.0, ie_cap<=0.01, |ie(80m)-ie(60m)|<=0.05); (3) le Feber et al. 2010 T1 "
          "pass (frac_ratio<=2.0, abs_ratio<=1.5, |signed_change|<=0.30, site_ratio<=2.0; strict CFP primary with "
          "20-min t1_full_persist fallback if <5 persisting pairs; evoked map T1, T3, quiet_before/after reported alongside)",
    cap_h=BUDGET_H,
)


def map_stem_b2(seed: int, pz: dict, model: dict) -> str:
    sub = {k: pz[k] for k in ("warm_s", "rest_s", "map_stims", "map_isi_ms", "pulse_gap_ms", "charge_pc", "chunk_ms")}
    return job_key(f"t1b2_map_{ARM_NAME}_s{seed}", {"params": ARM_PARAMS, "seed": seed, "proto": sub, "model": model, "raw": True})


def run_stem_b2(kind: str, rule_name: str, rule_cfg: dict, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"t1b2_{kind}_{ARM_NAME}_s{seed}_{rule_name}",
                   {"kind": kind, "params": ARM_PARAMS, "rule": rule_name, "plast": rule_cfg, "seed": seed, "proto": pz,
                    "model": model})


def eval_map_b2(job: tuple) -> dict:
    seed, pz, model, out = job
    stem = map_stem_b2(seed, pz, model)
    path = Path(out) / "jobs" / f"{stem}.json"
    raw_p = path.with_suffix(".rest_raw.npy")
    if path.exists() and raw_p.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"t1b2m:{ARM_NAME}:s{seed}", Path(out) / "heartbeat")
    ccfg, mcfg = S19.configs_of(ARM_PARAMS, wells=4, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg)
    for _ in range(max(1, int(round(pz["warm_s"] * 1000.0 / pz["chunk_ms"])))):
        dev.step(pz["chunk_ms"])
    _, cr, counts, _ = S1.step_collect(dev, pz["rest_s"], pz["chunk_ms"], g, stem, "rest")
    targets_raw = (counts.float() / pz["rest_s"]).clamp_min(0.0).cpu().numpy()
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
    np.save(raw_p, targets_raw)
    res = {"kind": "map", "name": ARM_NAME, "stem": stem, "seed": seed, "rest_hz_per_organoid": rest_hz, "quads": quads,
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


def _safe_map_b2(job):
    try:
        return eval_map_b2(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def eval_endurance_b2(job: tuple) -> dict:
    kind, rule_name, rule_cfg, seed, pz, model, out = job
    stem = run_stem_b2(kind, rule_name, rule_cfg, seed, pz, model)
    path = Path(out) / "jobs" / f"{stem}.json"
    if path.exists():
        return json.loads(path.read_text())
    m_stem = map_stem_b2(seed, pz, model)
    mp = json.loads((Path(out) / "jobs" / f"{m_stem}.json").read_text())
    targets = torch.as_tensor(np.load(Path(out) / "jobs" / f"{m_stem}.rest_raw.npy"), dtype=torch.float32)
    rest_hz = mp["rest_hz_per_organoid"]
    quads = mp["quads"]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"t1b2:{kind}:s{seed}:{rule_name}", Path(out) / "heartbeat")
    dev, (ee_m, ie_m, w_ee0, w_ie0, ee0, ie0) = S2B.build_dev_params(ARM_PARAMS, seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    c.plasticity = TO1.make_opt1_rules(rule_cfg, c, targets.to(c.device))
    spont_mins = max(1, int(round(pz["spont_s"] / pz["minute_s"])))
    task_mins = max(1, int(round(pz["task_s"] / pz["minute_s"])))
    pre_et, pre_ec, pre_trace = [], [], []
    pre_t0 = float(c.t_ms)
    dropped0 = dev.pulses_dropped
    for mi in range(spont_mins):
        lch = T1.step_quiet_minute(dev, pz["minute_s"], pz["chunk_ms"], g, stem, f"spont_pre_m{mi + 1}", pre_et, pre_ec)
        pre_trace.append({"min": mi + 1, "rate_ratio": T1.well_rates_from_spikes(lch, pz["minute_s"], rest_hz)}
                         | T1.weight_snapshot(c, ee_m, ie_m, w_ee0, w_ie0, ee0, ie0))
    w_after_pre = T1.weight_snapshot(c, ee_m, ie_m, w_ee0, w_ie0, ee0, ie0)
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
        task_trace.append({"min": mi + 1, "rate_ratio": rr_min}
                          | T1.weight_snapshot(c, ee_m, ie_m, w_ee0, w_ie0, ee0, ie0))
        min_ch = np.concatenate(lch) if lch else np.zeros(0, np.int16)
        cur_hz = len(min_ch) / (dev.n_channels * pz["minute_s"])
        if cur_hz > D.RUNAWAY * max(float(np.mean(rest_hz)), 0.1):
            runaway = f"electrode rate {cur_hz:.3g} Hz > {D.RUNAWAY}x rest in minute {mi + 1}"
            break
    g.check(dev.pulses_dropped == dropped0, f"{dev.pulses_dropped - dropped0} pulses dropped")
    w_after_task = T1.weight_snapshot(c, ee_m, ie_m, w_ee0, w_ie0, ee0, ie0)
    post_et, post_ec, post_trace = [], [], []
    post_t0 = float(c.t_ms)
    map_after_g, map_after_se = None, None
    if not runaway:
        for mi in range(spont_mins):
            lch = T1.step_quiet_minute(dev, pz["minute_s"], pz["chunk_ms"], g, stem, f"spont_post_m{mi + 1}", post_et,
                                       post_ec)
            post_trace.append({"min": mi + 1, "rate_ratio": T1.well_rates_from_spikes(lch, pz["minute_s"], rest_hz)}
                              | T1.weight_snapshot(c, ee_m, ie_m, w_ee0, w_ie0, ee0, ie0))
        w_final = T1.weight_snapshot(c, ee_m, ie_m, w_ee0, w_ie0, ee0, ie0)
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
        "name": ARM_NAME,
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


def _safe_endurance_b2(job):
    try:
        return eval_endurance_b2(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def off_sep_eligible(off_org: dict | None, quad: dict | None, g=D.GATE) -> bool:
    if quad is None or off_org is None or off_org.get("runaway") or "gain_60s" not in off_org:
        return False
    go = np.asarray(off_org["gain_60s"], float)
    if go.ndim != 3 or len(go) == 0:
        return False
    tail = np.nanmean(go[-min(3, len(go)):], axis=0)
    own = np.diag(tail)
    cross = np.array([abs(tail[0, 1]), abs(tail[1, 0])])
    return bool(all(np.isfinite(own[k]) and np.isfinite(cross[k]) and own[k] >= 0.1
                    and own[k] >= g["own_ratio"] * cross[k] and cross[k] <= g["cross_max"] for k in (0, 1)))


def score_hour_rel(rows: dict, offs: dict, maps: dict, g=D.GATE) -> dict:
    per, n_el, n_core, n_f4, n_all_blk = {}, 0, 0, 0, 0
    all_end_gains, all_rel_blks = [], []
    for s_, row in rows.items():
        if row is None or offs.get(s_) is None or maps.get(s_) is None:
            return {"tested": False, "pass": False}
        for w in range(4):
            q, o = maps[s_]["quads"][w], offs[s_]["organoids"][w]
            if not off_sep_eligible(o, q, g):
                continue
            n_el += 1
            if row.get("runaway"):
                per[f"{s_}:{w}"] = {"pass_core": False, "pass_f4": False, "runaway": True}
                continue
            a = row["organoids"][w]
            ra, ro = np.asarray(a["rate_ratio_60s"], float), np.asarray(o["rate_ratio_60s"], float)
            ga, go = np.asarray(a["gain_60s"], float), np.asarray(o["gain_60s"], float)
            n_blk = max(1, len(ra) // D.BLOCK_MIN)
            ra_b, ro_b = np.array_split(ra, n_blk), np.array_split(ro, n_blk)
            ga_b, go_b = np.array_split(ga, n_blk), np.array_split(go, n_blk)
            blocks_out = []
            rel_blks = []
            for rb_a, rb_o, gb_a, gb_o in zip(ra_b, ro_b, ga_b, go_b):
                rv = float(np.nanmean(rb_a)) / max(float(np.nanmean(rb_o)), 1e-6)
                rel_blks.append(round(rv, 3))
                all_rel_blks.append(rv)
                gm, om = np.nanmean(gb_a, axis=0), np.nanmean(gb_o, axis=0)
                own = np.diag(gm)
                cross = np.array([abs(gm[0, 1]), abs(gm[1, 0])])
                o_own = np.diag(om)
                wg = [round(float(own[k]) / max(float(o_own[k]), 1e-6), 3) for k in (0, 1)]
                in_b = bool(D.BAND[0] <= rv <= D.BAND[1])
                sep = bool(all(own[k] >= g["own_ratio"] * cross[k] and cross[k] <= g["cross_max"] for k in (0, 1)))
                kept = bool(all(own[k] >= g["keep_own"] * o_own[k] and own[k] >= 0.1 for k in (0, 1)))
                no_hot = bool(all(x <= 2.0 for x in wg))
                blocks_out.append({"rate_vs_off": round(rv, 3), "own": [round(float(x), 3) for x in own],
                                   "cross": [round(float(x), 3) for x in cross], "wire_gain": wg,
                                   "in_band_rel": in_b, "separate": sep, "kept": kept, "no_hot_wire": no_hot,
                                   "ok": bool(in_b and sep and kept and no_hot)})
            k_tail = min(3, len(ga))
            last_a, last_o = np.nanmean(ga[-k_tail:], axis=0), np.nanmean(go[-k_tail:], axis=0)
            own_end = np.diag(last_a)
            cross_end = np.array([abs(last_a[0, 1]), abs(last_a[1, 0])])
            o_own_end = np.diag(last_o)
            wg_end = [round(float(own_end[k]) / max(float(o_own_end[k]), 1e-6), 3) for k in (0, 1)]
            all_end_gains.extend(wg_end)
            if len(ga) > 2:
                se = np.sqrt(np.nanstd(ga[1:], 0, ddof=1) ** 2 / k_tail + np.nanstd(go[1:], 0, ddof=1) ** 2 / k_tail)
                moved = int((np.abs(last_a - last_o) > 2.0 * se).sum())
            else:
                moved = 0
            in_band_rel = bool(all(D.BAND[0] <= x <= D.BAND[1] for x in rel_blks))
            separate = bool(all(own_end[k] >= g["own_ratio"] * cross_end[k] and cross_end[k] <= g["cross_max"] for k in (0, 1)))
            kept = bool(all(own_end[k] >= g["keep_own"] * o_own_end[k] and own_end[k] >= 0.1 for k in (0, 1)))
            no_hot = bool(all(x <= 2.0 for x in wg_end))
            pass_core = bool(in_band_rel and separate and kept and no_hot)
            pass_f4 = bool(pass_core and moved <= g["moved_max"])
            all_blk_ok = bool(blocks_out and all(b["ok"] for b in blocks_out))
            n_core += int(pass_core)
            n_f4 += int(pass_f4)
            n_all_blk += int(all_blk_ok)
            per[f"{s_}:{w}"] = {
                "in_band_rel": in_band_rel, "rel_blocks": rel_blks, "moved": moved,
                "separate": separate, "kept": kept, "no_hot_wire": no_hot,
                "own_end": [round(float(x), 3) for x in own_end],
                "off_own_end": [round(float(x), 3) for x in o_own_end],
                "cross_end": [round(float(x), 3) for x in cross_end],
                "wire_gain_end": wg_end,
                "pass_core": pass_core, "pass_f4": pass_f4, "all_blocks_ok": all_blk_ok,
                "block_trace": blocks_out,
            }
    core_ok = bool(n_el >= g["organoids_min"] and n_core >= g["organoids_min"] and n_core / max(n_el, 1) >= g["share_min"])
    f4_ok = bool(n_el >= g["organoids_min"] and n_f4 >= g["organoids_min"] and n_f4 / max(n_el, 1) >= g["share_min"])
    return {
        "tested": True, "eligible": n_el,
        "passing_core": n_core, "passing_f4": n_f4, "all_blocks_passing": n_all_blk,
        "pass": core_ok, "pass_f4": f4_ok,
        "rate_vs_off_block_range": [round(float(min(all_rel_blks)), 3), round(float(max(all_rel_blks)), 3)] if all_rel_blks else None,
        "wire_gain_end_range": [min(all_end_gains), max(all_end_gains)] if all_end_gains else None,
        "organoids": per,
    }


def agg_quiet_el(rows: dict, el: list[tuple[int, int]], key: str) -> dict:
    vals = {m: [] for m in ("rate_hz", "bursts_min", "burst_ms", "local_share")}
    for s_, w in el:
        row = rows.get(s_)
        if row is None or row.get("runaway"):
            continue
        q = row["organoids"][w].get(key) or {}
        for m in vals:
            if q.get(m) is not None:
                vals[m].append(float(q[m]))
    return {m: (None if not xs else round(float(np.median(xs)), 4)) for m, xs in vals.items()}


def t3_report_el(rows: dict, el: list[tuple[int, int]]) -> float | None:
    v = [D.t3_ratio(rows[s_]["organoids"][w]) for s_, w in el
         if rows.get(s_) is not None and not rows[s_].get("runaway")]
    v = [x for x in v if x is not None]
    return round(float(np.median(v)), 3) if v else None


def summarize_b2(seeds: tuple[int, ...], pz: dict, maps: dict, off_rows: dict, long_rows: dict,
                 unstim_rows: dict, used_h: float) -> dict:
    has_off = all(off_rows.get(s_) is not None for s_ in seeds)
    el = [(s_, w) for s_ in seeds for w in range(4)
          if maps.get(s_) is not None and off_rows.get(s_) is not None
          and off_sep_eligible(off_rows[s_]["organoids"][w], maps[s_]["quads"][w])]
    off_check_legacy = D.model_check(maps, off_rows) if has_off else {"tested": False}
    off_rrs = [round(float(np.nanmean(off_rows[s_]["organoids"][w]["rate_ratio_60s"])), 3)
               for s_ in seeds for w in range(4) if off_rows.get(s_) is not None]
    off_cfp_strict = [T1.org_connectivity(off_rows[s_]["organoids"][w], maps[s_]["quads"][w]["enc"], "strict")
                      for s_, w in el if not off_rows[s_].get("runaway")]
    off_cfp_full = [T1.org_connectivity(off_rows[s_]["organoids"][w], maps[s_]["quads"][w]["enc"], "full")
                    for s_, w in el if not off_rows[s_].get("runaway")]
    off_ev = [T1.evoked_change(maps[s_]["maps"][w], maps[s_]["maps_se"][w], off_rows[s_]["map_after"][w],
                               off_rows[s_]["map_after_se"][w], maps[s_]["quads"][w]["enc"])
              for s_, w in el if off_rows[s_].get("map_after") is not None]
    has_long = all(long_rows.get(s_) is not None for s_ in seeds)
    has_unstim = all(unstim_rows.get(s_) is not None for s_ in seeds)
    entry = {"tested": False, "pass": False}
    if has_off and has_long:
        hour_rel = score_hour_rel(long_rows, off_rows, maps)
        hour_legacy = D.arm_summary(long_rows, off_rows, maps)
        w_long = T1.score_weights(long_rows)
        w_long["ee_traces"] = {str(s_): [x["ee_ratio"] for x in long_rows[s_]["task_trace"]] for s_ in seeds}
        t3 = {"off": t3_report_el(off_rows, el), "long": t3_report_el(long_rows, el)}
        entry = {
            "tested": True,
            "runaways": sum(bool(long_rows[s_].get("runaway")) for s_ in seeds),
            "hour_rel": hour_rel,
            "hour_f4_legacy": hour_legacy,
            "t3_first_vs_rest": t3,
            "weights_long": w_long,
            "quiet_before": agg_quiet_el(long_rows, el, "quiet_before"),
            "quiet_after": agg_quiet_el(long_rows, el, "quiet_after"),
        }
        if has_unstim:
            w_un = T1.score_weights(unstim_rows)
            w_un["ee_traces"] = {str(s_): [x["ee_ratio"] for x in unstim_rows[s_]["task_trace"]] for s_ in seeds}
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
                "pass": bool(hour_rel["pass"] and w_long["ok"] and t1_ok),
                "pass_with_moved": bool(hour_rel["pass_f4"] and w_long["ok"] and t1_ok),
            }
        else:
            entry["pass"] = False
            entry["pass_with_moved"] = False
    all_rows = [r for d in (maps, off_rows, long_rows, unstim_rows) for r in d.values() if r is not None]
    gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
    return {
        "rule": RULE,
        "arm": ARM_NAME,
        "params": ARM_PARAMS,
        "plast": PLAST_CFGS,
        "seeds": list(seeds),
        "proto": pz,
        "gpu_h": gpu_h,
        "used_h": round(used_h, 3),
        "off_sep_eligible": len(el),
        "off_rate_ratios_60m": off_rrs,
        "off_check_legacy": off_check_legacy,
        "off_controls": {
            "quiet_before": agg_quiet_el(off_rows, el, "quiet_before") if has_off else {},
            "quiet_after": agg_quiet_el(off_rows, el, "quiet_after") if has_off else {},
            "cfp_strict_n": sum(x is not None for x in off_cfp_strict),
            "cfp_full_frac": round(float(np.mean([x["frac_changed"] for x in off_cfp_full if x])), 4) if any(off_cfp_full) else None,
            "evoked_frac": round(float(np.mean([x["frac_changed"] for x in off_ev if x])), 4) if any(off_ev) else None,
        },
        RULE_NAME: entry,
        "pass": bool(entry.get("pass")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/tier1_b2_v2")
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
    pz = dict(SMOKE_PROTO) if a.smoke else dict(PROTO)
    seeds = (0,) if a.smoke else SEEDS
    used_h = 0.0

    def run_and_budget(fn, jobs):
        nonlocal used_h
        if a.score_only or not jobs:
            return []
        res = S1.run_pool(fn, jobs, a.workers)
        used_h = S1.add_budget(out, res)
        return res

    maps, off_rows, long_rows, unstim_rows = {}, {}, {}, {}

    def load_all():
        for s_ in seeds:
            maps[s_] = T1.load_row(out, map_stem_b2(s_, pz, model))
            off_rows[s_] = T1.load_row(out, run_stem_b2("off_long", "off", PLAST_CFGS["off"], s_, pz, model))
            long_rows[s_] = T1.load_row(out, run_stem_b2("long", RULE_NAME, PLAST_CFGS[RULE_NAME], s_, pz, model))
            unstim_rows[s_] = T1.load_row(out, run_stem_b2("unstim", RULE_NAME, PLAST_CFGS[RULE_NAME], s_, pz, model))

    def save_now():
        load_all()
        b_path = out / "budget.json"
        bh = json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0 if b_path.exists() else None
        summary = summarize_b2(seeds, pz, maps, off_rows, long_rows, unstim_rows, 0.0 if bh is None else bh)
        if bh is None:
            summary["used_h"] = summary["gpu_h"]
        (out / "tier1_b2.json").write_text(json.dumps(summary, indent=1))
        return summary

    if not a.score_only:
        run_and_budget(_safe_map_b2, [(s_, pz, model, str(out)) for s_ in seeds])
        save_now()
        for kind, rn in (("off_long", "off"), ("long", RULE_NAME), ("unstim", RULE_NAME)):
            for s_ in seeds:
                if not a.smoke and used_h >= BUDGET_H:
                    break
                run_and_budget(_safe_endurance_b2, [(kind, rn, PLAST_CFGS[rn], s_, pz, model, str(out))])
                save_now()

    summary = save_now()
    r = summary.get(RULE_NAME) or {}
    print(json.dumps({
        "pass": summary["pass"],
        "gpu_h": summary["gpu_h"],
        "off_sep_eligible": summary["off_sep_eligible"],
        "hour_rel_pass": (r.get("hour_rel") or {}).get("pass"),
        "hour_rel_passing": (r.get("hour_rel") or {}).get("passing_core"),
        "weights_ok": (r.get("weights_long") or {}).get("ok"),
        "t1_strict": (r.get("t1_strict") or {}).get("pass"),
        "t1_full": (r.get("t1_full_persist") or {}).get("pass"),
        "t1_ok": r.get("t1_ok"),
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()
