from __future__ import annotations

import argparse
import json
import shutil
import signal
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refit_grouped as RG  # noqa: E402
import stage1_v2 as S1  # noqa: E402
import stage19_v2 as S19  # noqa: E402
import stage2a_scout_v2 as S2A  # noqa: E402
import stage2ab_bracket_v2 as S2AB  # noqa: E402
import stage2b_polish_v2 as S2B  # noqa: E402
import structure_organoid as S  # noqa: E402
import tier2_v2 as T2  # noqa: E402
import twin_card as TC  # noqa: E402

BUDGET_H = 4.0
B2_BASE = dict(S2B.B2_BASE)
ARMS_2B2 = (
    ("z1_dur580_b25", B2_BASE | dict(
        ib_tau_dur_ms=580.0, bridge=0.0025, ib_plat_pa=560.0, axon_reach_um=19.2,
        tonic_exc=0.372, tonic_spread=0.16, ib_gn_thr=0.059)),
    ("z2_dur550_b25_r195", B2_BASE | dict(
        ib_tau_dur_ms=550.0, bridge=0.0025, ib_plat_pa=575.0, axon_reach_um=19.5,
        tonic_exc=0.372, tonic_spread=0.16, ib_gn_thr=0.059)),
)
PROTO_CAL_2B2 = dict(warm_s=20.0, quiet_s=120.0, chunk_ms=1000.0, max_probes=5, bm_lo=0.85, bm_hi=1.50, rate_hi=2.3)
PROTO_STAB_05HZ = dict(warm_s=30.0, task_s=600.0, minute_s=60.0, slot_ms=2000.0, pulse_gap_ms=10.0, charge_pc=400.0,
                       chunk_ms=1000.0)
SMOKE_STAB_05HZ = dict(warm_s=1.0, task_s=16.0, minute_s=8.0, slot_ms=2000.0, pulse_gap_ms=10.0, charge_pc=400.0,
                       chunk_ms=500.0)
PLAST_SLOW = {
    "off": {"rule": "off"},
    "is_s3": {"rule": "pair", "stdp_scale": 0.05, "multiplicative": True, "het_beta": 1e-3,
              "inh_scaling_eta": 3e-7, "inh_tau_ms": 20000.0, "w_max_inh": 30.0, "min_scale": 0.88, "max_scale": 2.5},
    "is_s5": {"rule": "pair", "stdp_scale": 0.05, "multiplicative": True, "het_beta": 1e-3,
              "inh_scaling_eta": 5e-7, "inh_tau_ms": 20000.0, "w_max_inh": 30.0, "min_scale": 0.88, "max_scale": 2.5},
}
SLOW_ARMS = ("is_s3", "is_s5")
RULE = dict(
    base="b2_a6_mid (Stage 2A-bis breakthrough: 18/19 s0 FIRST official twin_card PASS, 17/19 unseen s1 & pooled, 10/10 "
         "pulse+reply rows inside on both seeds; missed only local_share=0.654 & pooled join_ms=472)",
    part1="2 zero-tonic-change polish arms around b2_a6_mid locking tonic_exc=0.372 & tonic_spread=0.16 unchanged "
          "(z1_dur580_b25: ib_tau_dur_ms=580, bridge=0.0025, ib_plat_pa=560, axon_reach_um=19.2; "
          "z2_dur550_b25_r195: ib_tau_dur_ms=550, bridge=0.0025, ib_plat_pa=575, axon_reach_um=19.5), calibrating only "
          "ib_gn_thr on seed=0 into real-median bm=[0.85,1.50] & rate<=2.3, then freezing for full 19-row dual-seed "
          "(seeds 0-1) cards; if neither polish arm clears go_gate_2ab with >=16/19 pooled, wires>=0.75 & 0 unread, Part 2 falls back "
          "to calm b2_a6_mid directly (seeds 2-3 & standalone TU Munich strictly untouched)",
    part2="pre-registered protocol cadence update from 2 Hz (slot_ms=500) to 0.5 Hz total / 0.25 Hz per encoder "
          "(slot_ms=2000, matching le Feber 0.25-0.5 Hz) for real-strength 1.0-1.5 spike/pair replies: 10-min stability "
          "on seeds 0-1 with slower non-ratcheting InhibitoryScaling (min_scale=0.88, max_scale=2.5, w_max_inh=30.0, "
          "stdp_scale=0.05, het_beta=1e-3, eta=3e-7 & 5e-7, unfloored targets) + dual-seed (seeds 0-1, 8 organoids) 2B "
          "paired LTP verification (ltp_pair vs unpaired vs off, 200 pairings @ 1 Hz + 30 s washout)",
    gate="ready_for_holdout: Part 2 finalist (passing polish arm or b2_a6_mid fallback) clears 0.5 Hz 10-min stability "
         "on pooled & seed=1 (0 runaway, 100% sep & keep, rate in [0.5,1.5]x, ee_gt10 in [0.05,0.35], ie_ratio in "
         "[0.95,1.35], ie_p99<=2.55, late 3-min |die|<=0.04) AND proves net positive, timing-specific Hebbian LTP in 2B "
         "(0 runaway, ltp_mean>0, ltp>off p<0.05, ltp>unpaired p<0.05, >=6/8 positive organoids)",
    cap_h=BUDGET_H,
)


def score_stab_slow(rows_by_p: dict, seeds: tuple[int, ...]) -> dict:
    off_rows = [rows_by_p["off"].get(s_) for s_ in seeds]
    if any(r is None for r in off_rows):
        return {"tested": False}
    off_pool = S19.pool_plast_rows(off_rows)
    off_rrs = [round(float(w["rate_ratio"]), 3) for r in off_rows for w in r.get("wells", [])]
    off_owns = [round(float(x), 3) for r in off_rows for w in r.get("wells", []) for x in w.get("own", [])]
    out = {
        "off_eligible": S1.score_plast(off_pool, off_pool)["eligible"],
        "off_by_seed": {str(s_): S1.score_plast(rows_by_p["off"][s_], rows_by_p["off"][s_])["eligible"] for s_ in seeds},
        "off_rate_ratios": off_rrs,
        "off_own_min": min(off_owns) if off_owns else None,
        "off_own_max": max(off_owns) if off_owns else None,
    }
    for pn in SLOW_ARMS:
        arows = [rows_by_p[pn].get(s_) for s_ in seeds]
        if any(r is None for r in arows):
            out[pn] = {"tested": False, "pass": False}
            continue
        pooled = S19.summarize_plast_pooled(off_rows, arows)
        by_s = {f"seed{s_}": S19.summarize_plast_seed(rows_by_p["off"][s_], rows_by_p[pn][s_]) for s_ in seeds}
        w = pooled["weights"]
        s1_ok = by_s["seed1"]["ok"] if "seed1" in by_s else pooled["ok"]
        all_sep = bool(pooled["wells"]) and all(x["sep_ok"] for x in pooled["wells"])
        all_keep = bool(pooled["wells"]) and all(x["keep_ok"] for x in pooled["wells"])
        all_rrs = [round(float(wl["rate_ratio"]), 3) for r in arows for wl in r.get("wells", [])]
        late_dies = []
        for s_ in seeds:
            tr = by_s[f"seed{s_}"].get("ie_trace") or []
            if len(tr) >= 4:
                late_dies.append(abs(float(tr[-1]) - float(tr[-4])))
        max_late_die = round(max(late_dies), 4) if late_dies else 0.0
        ok = bool(pooled["ok"] and s1_ok and all_sep and all_keep and not any(r.get("runaway") for r in arows)
                  and 0.05 <= w["ee_gt10"] <= 0.35 and 0.95 <= w["ie_ratio"] <= 1.35 and w["ie_p99_max"] <= 2.55
                  and max_late_die <= 0.04)
        out[pn] = {"tested": True, "pass": ok, "all_sep": all_sep, "all_keep": all_keep,
                   "max_late_die_3m": max_late_die, "all_rate_ratios": all_rrs, "pooled": pooled, **by_s}
    return out


def score_2b_dual(rows_2b: dict, active_pn: str | None, seeds: tuple[int, ...]) -> dict:
    def dsel(r0, r1, key="dec"):
        out = []
        for w in range(4):
            a0 = r0[f"post_{key}"][w][0] - r0[f"pre_{key}"][w][0]
            b0 = r0[f"post_{key}"][w][1] - r0[f"pre_{key}"][w][1]
            a1 = r1[f"post_{key}"][w][0] - r1[f"pre_{key}"][w][0]
            b1 = r1[f"post_{key}"][w][1] - r1[f"pre_{key}"][w][1]
            out.append(0.5 * ((a0 - b0) + (b1 - a1)))
        return out

    if not active_pn:
        return {"tested": False}
    vo_l, vl_l, vu_l = [], [], []
    va_o, va_l, va_u = [], [], []
    ws_l, ws_u = [], []
    runaways = 0
    for sd in seeds:
        off0, off1 = rows_2b.get(("off", "ltp_pair", 0, sd)), rows_2b.get(("off", "ltp_pair", 1, sd))
        l0, l1 = rows_2b.get((active_pn, "ltp_pair", 0, sd)), rows_2b.get((active_pn, "ltp_pair", 1, sd))
        u0, u1 = rows_2b.get((active_pn, "unpaired", 0, sd)), rows_2b.get((active_pn, "unpaired", 1, sd))
        if any(x is None for x in (off0, off1, l0, l1, u0, u1)):
            return {"tested": False}
        vo_l.extend(dsel(off0, off1, "dec"))
        vl_l.extend(dsel(l0, l1, "dec"))
        vu_l.extend(dsel(u0, u1, "dec"))
        va_o.extend(dsel(off0, off1, "all7"))
        va_l.extend(dsel(l0, l1, "all7"))
        va_u.extend(dsel(u0, u1, "all7"))
        ws_l.extend([l0["weights"], l1["weights"]])
        ws_u.extend([u0["weights"], u1["weights"]])
        runaways += sum(int(bool(x.get("runaway"))) for x in (l0, l1, u0, u1))
    vo, vl, vu = np.asarray(vo_l, float), np.asarray(vl_l, float), np.asarray(vu_l, float)
    d_off, p_off = T2.paired_ttest_gt0(vl - vo)
    d_unp, p_unp = T2.paired_ttest_gt0(vl - vu)
    d_a7_unp, p_a7_unp = T2.paired_ttest_gt0(np.asarray(va_l, float) - np.asarray(va_u, float))
    n_orgs = len(vl)
    pos_orgs = int((vl > 0).sum())
    min_pos = 6 if n_orgs >= 8 else 3
    dir_ok = bool(runaways == 0 and float(vl.mean()) > 0.0 and d_off > 0.0 and d_unp > 0.0 and pos_orgs >= min_pos)
    sig_ok = bool(dir_ok and p_off < 0.05 and p_unp < 0.05)
    return {
        "tested": True, "plast": active_pn, "n_orgs": n_orgs, "runaways": runaways,
        "ltp_dir_ok": dir_ok, "ltp_ok": sig_ok,
        "off_mean": round(float(vo.mean()), 4), "ltp_mean": round(float(vl.mean()), 4),
        "unpaired_mean": round(float(vu.mean()), 4), "ltp_pos_orgs": pos_orgs,
        "ltp_vs_off": [d_off, p_off], "ltp_vs_unpaired": [d_unp, p_unp],
        "ltp_vs_unpaired_all7": [d_a7_unp, p_a7_unp],
        "per_org_off": [round(float(x), 4) for x in vo],
        "per_org_ltp": [round(float(x), 4) for x in vl],
        "per_org_unpaired": [round(float(x), 4) for x in vu],
        "weights_ltp": {"ee_gt10": round(float(np.mean([w["ee_gt10"] for w in ws_l])), 4),
                        "ee_ratio": round(float(np.mean([w["ee_ratio"] for w in ws_l])), 4),
                        "ie_ratio": round(float(np.mean([w["ie_ratio"] for w in ws_l])), 4),
                        "ie_p99": round(float(max(w["ie_p99"] for w in ws_l)), 2)},
        "weights_unpaired": {"ee_gt10": round(float(np.mean([w["ee_gt10"] for w in ws_u])), 4),
                             "ee_ratio": round(float(np.mean([w["ee_ratio"] for w in ws_u])), 4),
                             "ie_ratio": round(float(np.mean([w["ie_ratio"] for w in ws_u])), 4),
                             "ie_p99": round(float(max(w["ie_p99"] for w in ws_u)), 2)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/stage2b2_v2")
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
    pcal = dict(S2A.SMOKE_CAL) if a.smoke else dict(PROTO_CAL_2B2)
    pz_card = dict(S1.SMOKE_1B_CARD) if a.smoke else dict(S1.PROTO_1B_CARD)
    pz_map = dict(T2.SMOKE_MAP) if a.smoke else dict(T2.PROTO_MAP)
    pz_stab = dict(SMOKE_STAB_05HZ) if a.smoke else dict(PROTO_STAB_05HZ)
    pz_2b = dict(T2.SMOKE_2B) if a.smoke else dict(T2.PROTO_2B)
    arms = ARMS_2B2[:1] if a.smoke else ARMS_2B2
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

    def pick_finalist():
        passing = []
        for nm, base_p in arms:
            cr = load_cal(nm, base_p)
            if cr is None:
                continue
            params = cr["params"]
            r0, r1 = load_card(nm, params, 0), load_card(nm, params, 1)
            if not (r0 and r1):
                continue
            c0 = S19.score_card_group([r0], out, pz_card, bands)
            c1 = S19.score_card_group([r1], out, pz_card, bands)
            cp = S19.score_card_group([r0, r1], out, pz_card, bands)
            g = S2AB.go_gate_2ab(c0, c1, cp)
            if g.get("pass") and cp["inside"] >= 16 and not cp["unread"] and float(cp["vals"].get("wires") or 0.0) >= 0.75:
                passing.append((S2B.rank_pooled_2b(cp, g), nm, params))
        if passing:
            passing.sort(reverse=True)
            return passing[0][1], passing[0][2], False
        return "b2_a6_mid", dict(B2_BASE), True

    def save_now(fin_name: str | None, fin_params: dict | None, fallback_b2: bool, active_2b_pn: str | None):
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
                mr = load_json(S2B.map_stem_p(fin_name, fin_params, sd, pz_map, model))
                if mr:
                    all_rows.append(mr)
                    quads_out[str(sd)] = sum(q is not None for q in mr.get("quads", []))
            rows_stab = {pn: {} for pn in ("off",) + SLOW_ARMS}
            for pn in ("off",) + SLOW_ARMS:
                for sd in seeds_p:
                    sr = load_json(S2B.stab_stem_p(fin_name, fin_params, pn, PLAST_SLOW[pn], sd, pz_stab, model))
                    rows_stab[pn][sd] = sr
                    if sr:
                        all_rows.append(sr)
            stab_out = score_stab_slow(rows_stab, seeds_p)
            rows_2b = {}
            spec = (("off", ("ltp_pair",)),) + (((active_2b_pn, ("ltp_pair", "unpaired")),) if active_2b_pn else ())
            for pn, conds in spec:
                for cond in conds:
                    for tk in (0, 1):
                        for sd in seeds_p:
                            r = load_json(S2B.p2b_stem_p(fin_name, fin_params, pn, PLAST_SLOW[pn], cond, tk, sd, pz_2b, model))
                            rows_2b[(pn, cond, tk, sd)] = r
                            if r:
                                all_rows.append(r)
            p2b_out = score_2b_dual(rows_2b, active_2b_pn, seeds_p)
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        card_winners = [nm for nm, g in gates.items() if g.get("pass")]
        strict16 = [nm for nm, g in gates.items() if g.get("strict_16_pass")]
        stab_pass = [pn for pn in SLOW_ARMS if (stab_out.get(pn) or {}).get("pass")]
        verdict = {
            "card_winners": card_winners, "strict_16_winners": strict16,
            "finalist": fin_name, "fallback_b2": fallback_b2,
            "stab_pass": stab_pass,
            "ltp_dir_ok": bool(p2b_out.get("ltp_dir_ok")),
            "ltp_ok": bool(p2b_out.get("ltp_ok")),
            "ready_for_holdout": bool(stab_pass and p2b_out.get("ltp_ok")),
        }
        summary = {
            "rule": RULE, "arms": [nm for nm, _ in arms],
            "proto": {"cal": pcal, "card": pz_card, "map": pz_map, "stab": pz_stab, "2b": pz_2b},
            "plast_slow": PLAST_SLOW, "gpu_h": gpu_h, "used_h": uh,
            "calibrations": cals, "cards": cards_out, "card_gate": gates,
            "plasticity_gate": {"finalist": fin_name, "fallback_b2": fallback_b2, "quads": quads_out,
                                "stability_10m_05hz": stab_out, "verify_2b_dual": p2b_out},
            "verdict": verdict,
        }
        (out / "stage2b2.json").write_text(json.dumps(summary, indent=1))
        return summary

    if not a.score_only:
        for nm, base_p in arms:
            if not a.smoke and used_h >= BUDGET_H:
                break
            run_and_budget(S2A._safe_cal, [(nm, base_p, pcal, model, str(out))])
            cr = load_cal(nm, base_p)
            if cr is not None:
                for sd in seeds_p:
                    if not a.smoke and used_h >= BUDGET_H:
                        break
                    run_and_budget(S2A._safe_card_2a, [(nm, cr["params"], sd, pz_card, sweep, replay, model, str(out))])
                    save_now(None, None, False, None)

    fin_name, fin_params, fallback_b2 = pick_finalist()

    if not a.score_only and (a.smoke or used_h < BUDGET_H):
        run_and_budget(S2B._safe_map_p, [(fin_name, fin_params, sd, pz_map, model, str(out)) for sd in seeds_p])
        for pn in ("off",) + SLOW_ARMS:
            if not a.smoke and used_h >= BUDGET_H:
                break
            run_and_budget(S2B._safe_stab_p, [(fin_name, fin_params, pn, PLAST_SLOW[pn], sd, pz_stab, pz_map, model, str(out))
                                              for sd in seeds_p])
            save_now(fin_name, fin_params, fallback_b2, None)

    s_mid = save_now(fin_name, fin_params, fallback_b2, None)
    st_pass = s_mid["verdict"]["stab_pass"]
    active_2b_pn = st_pass[0] if st_pass else SLOW_ARMS[0]

    if not a.score_only and (a.smoke or used_h < BUDGET_H):
        jobs_2b = ([(fin_name, fin_params, "off", PLAST_SLOW["off"], "ltp_pair", tk, sd, pz_2b, pz_map, model, str(out))
                    for sd in seeds_p for tk in (0, 1)]
                   + [(fin_name, fin_params, active_2b_pn, PLAST_SLOW[active_2b_pn], cond, tk, sd, pz_2b, pz_map, model, str(out))
                      for cond in ("ltp_pair", "unpaired") for sd in seeds_p for tk in (0, 1)])
        run_and_budget(S2B._safe_2b_p, jobs_2b)

    summary = save_now(fin_name, fin_params, fallback_b2, active_2b_pn)
    print(json.dumps({"gpu_h": summary["gpu_h"], "verdict": summary["verdict"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
