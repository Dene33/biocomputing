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
import organoid_scorecard as OS  # noqa: E402
import public_data_targets as PDT  # noqa: E402
import refit_grouped as RG  # noqa: E402
import stage1_v2 as S1  # noqa: E402
import stage19_v2 as S19  # noqa: E402
import stage2a_scout_v2 as S2A  # noqa: E402
import stage2b_polish_v2 as S2B  # noqa: E402
import stage2b2_v2 as S2B2  # noqa: E402
import structure_organoid as S  # noqa: E402
import tier1_v2 as T1  # noqa: E402
import tier2_v2 as T2  # noqa: E402
import tier2c_fix_v2 as T2CF  # noqa: E402
import twin_card as TC  # noqa: E402

from biocompute.runguard import Guard, job_key  # noqa: E402

BUDGET_H = 2.6
ROOT = Path(__file__).resolve().parent.parent
TUM_PATH = ROOT / "outputs/public_data/tum_targets.json"
ARM_NAME = "b2_a6_mid"
ARM_PARAMS = dict(S2B.B2_BASE)
HOLD_SEEDS = (2, 3)
STAB_SEEDS = (0, 1)
PROTO_SINGLE_05HZ = dict(warm_s=30.0, task_s=600.0, minute_s=60.0, slot_ms=2000.0, n_pulses=1,
                         pulse_gap_ms=10.0, charge_pc=400.0, chunk_ms=1000.0)
PROTO_DOUBLET_025HZ = dict(warm_s=30.0, task_s=600.0, minute_s=60.0, slot_ms=4000.0, n_pulses=2,
                           pulse_gap_ms=10.0, charge_pc=400.0, chunk_ms=1000.0)
SMOKE_SINGLE_05HZ = dict(warm_s=1.0, task_s=16.0, minute_s=8.0, slot_ms=2000.0, n_pulses=1,
                         pulse_gap_ms=10.0, charge_pc=400.0, chunk_ms=500.0)
SMOKE_DOUBLET_025HZ = dict(warm_s=1.0, task_s=16.0, minute_s=8.0, slot_ms=4000.0, n_pulses=2,
                           pulse_gap_ms=10.0, charge_pc=400.0, chunk_ms=500.0)
PLAST_2C = dict(S2B2.PLAST_SLOW)
RULE = dict(
    base="b2_a6_mid (frozen Stage 2A-bis record: 18/19 s0 FIRST official twin_card PASS, 17/19 s1 & pooled, 10/10 evoked "
         "rows, wires=1.00 [8/8], plus Stage 2B-bis 8/8=100% dual-seed timing-specific Hebbian LTP PASS under is_s3 eta=3e-7)",
    part1="one-shot unseen hold-out stamp on frozen b2_a6_mid (ib_gn_thr=0.05766, ZERO retuning): full 19-row twin_card on "
          "never-touched seeds 2 & 3 (8 brand-new virtual organoids) PLUS standalone TU Munich spontaneous validation against "
          "outputs/public_data/tum_targets.json (44 independent FinalSpark organoids: 5 F3-gated metrics & all 9 metrics)",
    part2="10-min stability on seeds 0-1 (8 organoids) testing single-pulse 400 pC @ 0.5 Hz (off, is_s3, is_s5) AND "
          "two-pulse 400 pC @ 0.25 Hz (off, is_s3) under real-reply relative stability bounds (active_task_hz / off_task_hz "
          "in [0.667, 1.50], zero runaway, 100% wire separation & survival, no hot-wire explosion max(own/off_own)<=2.0, "
          "ee_gt10 in [0.05, 0.35], ie_ratio in [0.95, 1.35], ie_p99<=2.55, late 3-min |die|<=0.04), alongside raw rate/rest",
    gate="stage2c_pass: unseen pooled seeds 2-3 clear >=15/19 with 0 unread, reply_ok on both seeds, single<=0.115, "
         "e014<0.25, wires>=0.50, same_fast>=0.85, same_slow>=1.00, other<=0.161/0.129, rest_ratio in [0.831,3.088], "
         "standalone TU Munich >=4/5 gated metrics inside p5-p95, AND >=1 active rule clears Part 2 relative stability",
    cap_h=BUDGET_H,
)


def stab_stem_2c(tag: str, name: str, params: dict, p_name: str, p_cfg: dict, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"s2c_{tag}_{name}_{p_name}_s{seed}",
                   {"tag": tag, "params": params, "plast_name": p_name, "plast": p_cfg,
                    "seed": seed, "proto": pz, "model": model})


def eval_stab_2c(job: tuple) -> dict:
    tag, name, params, p_name, p_cfg, seed, pz, pz_map, model, out = job
    st = stab_stem_2c(tag, name, params, p_name, p_cfg, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = S2B.load_map_p(Path(out), name, params, seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"s2c:{tag}:{p_name}:s{seed}", Path(out) / "heartbeat")
    dev, wpack = S2B.build_dev_params(params, seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    c.plasticity = T2CF.make_fix_rules(p_cfg, c, targets.to(c.device))
    n_slots = int(round(pz["task_s"] * 1000.0 / pz["slot_ms"]))
    slots_per_min = max(1, int(round(pz["minute_s"] * 1000.0 / pz["slot_ms"])))
    amp = pz["charge_pc"] / S1.F.MAX_PC
    n_pulses = int(pz.get("n_pulses", 1))
    et, ec, st_t, st_k, mtrace = [], [], [], [], []
    t_start = float(c.t_ms)
    dropped0 = dev.pulses_dropped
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
            if n_pulses == 1:
                T2.deliver_pulses(dev, chans, [0.0] * n, [amp] * n)
            else:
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
            if i >= 10 and rest_hz:
                cur_hz = len(b.channels) / (dev.n_channels * pz["slot_ms"] / 1000.0)
                if cur_hz > D.RUNAWAY * max(float(np.mean(rest_hz)), 0.1):
                    runaway = True
                    break
    g.check(dev.pulses_dropped == dropped0, f"{dev.pulses_dropped - dropped0} pulses dropped")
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
    res = {"kind": "stab2c", "tag": tag, "name": name, "plast": p_name, "seed": seed, "stem": st, "runaway": runaway,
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


def _safe_stab_2c(job):
    try:
        return eval_stab_2c(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def score_tum_standalone(rows: list[dict], out: Path, quiet_s: float) -> dict:
    if not rows or not TUM_PATH.exists():
        return {"tested": False}
    tum = json.loads(TUM_PATH.read_text())
    targets = tum["targets"]
    per_org = []
    for r in rows:
        npz = np.load(out / "jobs" / f"{r['stem']}.npz")
        tq, cq = npz["quiet_t_ms"], npz["quiet_ch"]
        for w in range(4):
            m = (cq >= 8 * w) & (cq < 8 * w + 8)
            st = PDT.spike_stats(tq[m] / 1000.0, cq[m] - 8 * w, quiet_s, 8)
            per_org.append({"seed": r["seed"], "well": w} | st)
    metrics = {}
    gated_in, all_in, iqr_in = 0, 0, 0
    for k in PDT.STAT_KEYS:
        vals = [x[k] for x in per_org if x.get(k) is not None]
        med_v = round(float(np.median(vals)), 3) if vals else None
        t = targets[k]
        lo, hi = t["p5_p95"]
        q1, q3 = t["iqr"]
        in_band = bool(med_v is not None and lo <= med_v <= hi)
        in_iqr = bool(med_v is not None and q1 <= med_v <= q3)
        all_in += int(in_band)
        iqr_in += int(in_iqr)
        if k in OS.GATED:
            gated_in += int(in_band)
        metrics[k] = {"model_median": med_v, "n_orgs": len(vals), "tum_median": t["median"],
                      "tum_iqr": t["iqr"], "tum_p5_p95": t["p5_p95"], "in_p5_p95": in_band,
                      "in_iqr": in_iqr, "gated": k in OS.GATED}
    return {
        "tested": True, "source": tum["source"], "n_tum_organoids": tum["kept"],
        "n_model_organoids": len(per_org),
        "gated_in": gated_in, "gated_total": len(OS.GATED), "gated_pass": gated_in >= 4,
        "all_in": all_in, "all_total": len(PDT.STAT_KEYS), "iqr_in": iqr_in,
        "metrics": metrics,
    }


def score_holdout_gate(c2: dict | None, c3: dict | None, cp: dict | None, tum: dict) -> dict:
    if not (c2 and c3 and cp and tum.get("tested")):
        return {"tested": False, "pass": False}
    sc = cp["score"]
    v = lambda k, d=0.0: float(sc[k]["value"]) if k in sc and sc[k].get("value") is not None else d
    e014 = float(((cp.get("neuron_reply") or {}).get("all8") or {}).get("large", {}).get("e_frac_0_14", 1.0))
    checks = {
        "zero_unread": len(cp["verdict"]["unread"]) == 0,
        "inside_15": cp["verdict"]["inside"] >= 15,
        "reply_both": bool(c2.get("reply_ok") and c3.get("reply_ok")),
        "same_fast": 0.85 <= v("same_fast", -1.0) <= 3.134,
        "same_slow": 1.00 <= v("same_slow", -1.0) <= 2.900,
        "other": v("other_fast", 9.0) <= 0.161 and v("other_slow", 9.0) <= 0.129,
        "rest_ratio": 0.831 <= v("rest_ratio", 99.0) <= 3.088,
        "wires": v("wires", 0.0) >= 0.50,
        "single": v("single", 1.0) <= 0.115,
        "e014": e014 < 0.25,
        "tum_gated_4of5": bool(tum.get("gated_pass")),
    }
    strict_card_pass = bool(cp["verdict"]["pass"])
    return {
        "tested": True, "pass": all(checks.values()), "strict_card_pass": strict_card_pass,
        "checks": checks,
        "key": {"inside": cp["verdict"]["inside"], "s2_inside": c2["verdict"]["inside"],
                "s3_inside": c3["verdict"]["inside"], "s2_pass": bool(c2["verdict"]["pass"]),
                "s3_pass": bool(c3["verdict"]["pass"]), "same_fast": round(v("same_fast", -1.0), 3),
                "same_slow": round(v("same_slow", -1.0), 3), "rest_ratio": round(v("rest_ratio", 99.0), 3),
                "wires": round(v("wires", 0.0), 3), "single": round(v("single", 1.0), 3),
                "burst_hz": round(v("burst_hz", 0.0), 2), "local_share": round(v("local_share", 0.0), 3),
                "join_ms": round(v("join_ms", 999.0), 1), "e014": round(e014, 4),
                "tum_gated": f"{tum['gated_in']}/{tum['gated_total']}",
                "tum_all": f"{tum['all_in']}/{tum['all_total']}"},
    }


def score_stab_rel(rows_by_p: dict, active_names: tuple[str, ...], seeds: tuple[int, ...]) -> dict:
    off_rows = [rows_by_p["off"].get(s_) for s_ in seeds]
    if any(r is None for r in off_rows):
        return {"tested": False}
    off_pool = S19.pool_plast_rows(off_rows)
    off_rrs = [round(float(w["rate_ratio"]), 3) for r in off_rows for w in r.get("wells", [])]
    off_owns = [round(float(x), 3) for r in off_rows for w in r.get("wells", []) for x in w.get("own", [])]
    off_sep_elig = []
    for r in off_rows:
        for w in r.get("wells", []):
            if w.get("quad") is None or "own" not in w:
                continue
            sep = all(o >= D.GATE["own_ratio"] * c and c <= D.GATE["cross_max"] and o >= 0.1
                      for o, c in zip(w["own"], w["cross"]))
            if sep:
                off_sep_elig.append((r["seed"], w["well"]))
    out = {
        "off_rest_eligible": S1.score_plast(off_pool, off_pool)["eligible"],
        "off_sep_eligible": len(off_sep_elig),
        "off_rate_ratios": off_rrs,
        "off_own_min": min(off_owns) if off_owns else None,
        "off_own_max": max(off_owns) if off_owns else None,
    }
    min_elig = max(2, int(0.5 * 4 * len(seeds)))
    for pn in active_names:
        arows = [rows_by_p[pn].get(s_) for s_ in seeds]
        if any(r is None for r in arows):
            out[pn] = {"tested": False, "pass": False}
            continue
        pooled = S19.summarize_plast_pooled(off_rows, arows)
        by_s = {f"seed{s_}": S19.summarize_plast_seed(rows_by_p["off"][s_], rows_by_p[pn][s_]) for s_ in seeds}
        w = pooled["weights"]
        per_well = []
        rel_ratios, wire_gains = [], []
        for orow, arow in zip(off_rows, arows):
            for ow, aw in zip(orow["wells"], arow["wells"]):
                if ow.get("quad") is None or "own" not in ow or "own" not in aw:
                    continue
                off_sep = all(o >= D.GATE["own_ratio"] * c and c <= D.GATE["cross_max"] and o >= 0.1
                              for o, c in zip(ow["own"], ow["cross"]))
                vs_off = round(float(aw["task_hz"]) / max(float(ow["task_hz"]), 1e-6), 3)
                gains = [round(float(a) / max(float(o), 1e-6), 3) for a, o in zip(aw["own"], ow["own"])]
                sep_ok = all(o >= D.GATE["own_ratio"] * c and c <= D.GATE["cross_max"]
                             for o, c in zip(aw["own"], aw["cross"]))
                keep_ok = all(a >= D.GATE["keep_own"] * o and a >= 0.1 for a, o in zip(aw["own"], ow["own"]))
                no_hot = all(g <= 2.0 for g in gains)
                rate_rel_ok = D.BAND[0] <= vs_off <= D.BAND[1]
                rel_ratios.append(vs_off)
                if off_sep:
                    wire_gains.extend(gains)
                per_well.append({"seed": arow["seed"], "well": aw["well"], "off_sep": off_sep,
                                 "rate_ratio": aw["rate_ratio"], "rate_vs_off": vs_off,
                                 "own": aw["own"], "cross": aw["cross"], "wire_gain": gains,
                                 "rate_rel_ok": rate_rel_ok, "sep_ok": sep_ok, "keep_ok": keep_ok,
                                 "no_hot_wire": no_hot,
                                 "rel_pass": bool(rate_rel_ok and sep_ok and keep_ok and no_hot)})
        elig_w = [x for x in per_well if x["off_sep"]]
        n_rel_pass = sum(int(x["rel_pass"]) for x in elig_w)
        all_rel_rate = bool(elig_w) and all(x["rate_rel_ok"] for x in elig_w)
        all_sep = bool(elig_w) and all(x["sep_ok"] for x in elig_w)
        all_keep = bool(elig_w) and all(x["keep_ok"] for x in elig_w)
        no_hot_all = bool(elig_w) and all(x["no_hot_wire"] for x in elig_w)
        late_dies = []
        for s_ in seeds:
            tr = by_s[f"seed{s_}"].get("ie_trace") or []
            if len(tr) >= 4:
                late_dies.append(abs(float(tr[-1]) - float(tr[-4])))
        max_late_die = round(max(late_dies), 4) if late_dies else 0.0
        ok = bool(len(elig_w) >= min_elig and n_rel_pass == len(elig_w)
                  and not any(r.get("runaway") for r in arows)
                  and 0.05 <= w["ee_gt10"] <= 0.35 and 0.95 <= w["ie_ratio"] <= 1.35 and w["ie_p99_max"] <= 2.55
                  and max_late_die <= 0.04)
        out[pn] = {
            "tested": True, "pass": ok, "strict_rest_ok": bool(pooled["ok"]),
            "elig": len(elig_w), "rel_passed": n_rel_pass,
            "all_rel_rate": all_rel_rate, "all_sep": all_sep, "all_keep": all_keep, "no_hot_wire": no_hot_all,
            "rate_vs_off_range": [min(rel_ratios), max(rel_ratios)] if rel_ratios else None,
            "wire_gain_range": [min(wire_gains), max(wire_gains)] if wire_gains else None,
            "max_late_die_3m": max_late_die,
            "weights": w,
            "ie_traces": {f"seed{s_}": by_s[f"seed{s_}"].get("ie_trace") for s_ in seeds},
            "wells": per_well,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/stage2c_holdout_v2")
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
    pz_card = dict(S1.SMOKE_1B_CARD) if a.smoke else dict(S1.PROTO_1B_CARD)
    pz_map = dict(T2.SMOKE_MAP) if a.smoke else dict(T2.PROTO_MAP)
    pz_s05 = dict(SMOKE_SINGLE_05HZ) if a.smoke else dict(PROTO_SINGLE_05HZ)
    pz_d025 = dict(SMOKE_DOUBLET_025HZ) if a.smoke else dict(PROTO_DOUBLET_025HZ)
    hold_seeds = (2,) if a.smoke else HOLD_SEEDS
    stab_seeds = (0,) if a.smoke else STAB_SEEDS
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

    def load_card(sd):
        p = out / "jobs" / f"{S2A.card_stem(ARM_NAME, ARM_PARAMS, sd, pz_card, sweep, replay, model)}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def load_json(stem: str):
        p = out / "jobs" / f"{stem}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def save_now():
        all_rows = []
        h_rows = {}
        for sd in hold_seeds:
            r = load_card(sd)
            h_rows[sd] = r
            if r:
                all_rows.append(r)
        c_by_s = {sd: (S19.score_card_group([r], out, pz_card, bands) if r else None) for sd, r in h_rows.items()}
        ready_h = [r for r in h_rows.values() if r is not None]
        cp = S19.score_card_group(ready_h, out, pz_card, bands) if len(ready_h) == len(hold_seeds) else None
        tum = score_tum_standalone(ready_h, out, pz_card["quiet_s"]) if len(ready_h) == len(hold_seeds) else {"tested": False}
        c2 = c_by_s.get(2)
        c3 = c_by_s.get(3) if 3 in c_by_s else c2
        h_gate = score_holdout_gate(c2, c3, cp, tum)

        quads_out = {}
        for sd in stab_seeds:
            mr = load_json(S2B.map_stem_p(ARM_NAME, ARM_PARAMS, sd, pz_map, model))
            if mr:
                all_rows.append(mr)
                quads_out[str(sd)] = sum(q is not None for q in mr.get("quads", []))

        rows_s05 = {pn: {} for pn in ("off", "is_s3", "is_s5")}
        for pn in ("off", "is_s3", "is_s5"):
            for sd in stab_seeds:
                sr = load_json(stab_stem_2c("s05", ARM_NAME, ARM_PARAMS, pn, PLAST_2C[pn], sd, pz_s05, model))
                rows_s05[pn][sd] = sr
                if sr:
                    all_rows.append(sr)
        stab_s05 = score_stab_rel(rows_s05, ("is_s3", "is_s5"), stab_seeds)

        rows_d025 = {pn: {} for pn in ("off", "is_s3")}
        for pn in ("off", "is_s3"):
            for sd in stab_seeds:
                sr = load_json(stab_stem_2c("d025", ARM_NAME, ARM_PARAMS, pn, PLAST_2C[pn], sd, pz_d025, model))
                rows_d025[pn][sd] = sr
                if sr:
                    all_rows.append(sr)
        stab_d025 = score_stab_rel(rows_d025, ("is_s3",), stab_seeds)

        s05_pass = [pn for pn in ("is_s3", "is_s5") if (stab_s05.get(pn) or {}).get("pass")]
        d025_pass = [pn for pn in ("is_s3",) if (stab_d025.get(pn) or {}).get("pass")]
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        verdict = {
            "arm": ARM_NAME, "holdout_pass": bool(h_gate.get("pass")),
            "strict_card_pass_unseen": bool(h_gate.get("strict_card_pass")),
            "tum_gated_pass": bool(tum.get("gated_pass")),
            "single_05hz_pass": s05_pass, "doublet_025hz_pass": d025_pass,
            "stage2c_pass": bool(h_gate.get("pass") and (s05_pass or d025_pass)),
        }
        summary = {
            "rule": RULE, "arm": ARM_NAME, "params": ARM_PARAMS,
            "hold_seeds": list(hold_seeds), "stab_seeds": list(stab_seeds),
            "proto": {"card": pz_card, "map": pz_map, "single_05hz": pz_s05, "doublet_025hz": pz_d025},
            "plast": PLAST_2C, "gpu_h": gpu_h, "used_h": uh,
            "holdout_cards": {**{f"seed{sd}": S2A.compact_card(c) if c else None for sd, c in c_by_s.items()},
                              "pooled_unseen": S2A.compact_card(cp) if cp else None},
            "tum_standalone": tum,
            "holdout_gate": h_gate,
            "stability": {"quads": quads_out, "single_05hz": stab_s05, "doublet_025hz": stab_d025},
            "verdict": verdict,
        }
        (out / "stage2c_holdout.json").write_text(json.dumps(summary, indent=1))
        return summary

    if not a.score_only:
        for sd in hold_seeds:
            if not a.smoke and used_h >= BUDGET_H:
                break
            run_and_budget(S2A._safe_card_2a, [(ARM_NAME, ARM_PARAMS, sd, pz_card, sweep, replay, model, str(out))])
            save_now()
        if a.smoke or used_h < BUDGET_H:
            run_and_budget(S2B._safe_map_p, [(ARM_NAME, ARM_PARAMS, sd, pz_map, model, str(out)) for sd in stab_seeds])
            save_now()
        for pn in ("off", "is_s3", "is_s5"):
            if not a.smoke and used_h >= BUDGET_H:
                break
            run_and_budget(_safe_stab_2c, [("s05", ARM_NAME, ARM_PARAMS, pn, PLAST_2C[pn], sd, pz_s05, pz_map, model, str(out))
                                           for sd in stab_seeds])
            save_now()
        for pn in ("off", "is_s3"):
            if not a.smoke and used_h >= BUDGET_H:
                break
            run_and_budget(_safe_stab_2c, [("d025", ARM_NAME, ARM_PARAMS, pn, PLAST_2C[pn], sd, pz_d025, pz_map, model, str(out))
                                           for sd in stab_seeds])
            save_now()

    summary = save_now()
    print(json.dumps({"gpu_h": summary["gpu_h"], "verdict": summary["verdict"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
