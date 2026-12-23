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
import app1_asimov_adapt_v2 as A1  # noqa: E402
import app2_confirm_v2 as A2C  # noqa: E402
import closed_loop_vestibular as clv  # noqa: E402
import stage1_v2 as S1  # noqa: E402
import stage2b_polish_v2 as S2B  # noqa: E402

BUDGET_H = 16.0
ARM_NAME = A1.ARM_NAME
ARM_PARAMS = dict(A1.ARM_PARAMS)
PLAST_CFG = dict(A1.PLAST_CFG)
SEEDS = tuple(range(6, 18))
MODES = A1.MODES
PROTO_MAP = dict(A1.PROTO_MAP)
SMOKE_MAP = dict(A1.SMOKE_MAP)
PROTO_CONFIRM = dict(A1.PROTO_APP1) | {"push_seed_base": 20000, "ret_seed_base": 30000}
SMOKE_CONFIRM = dict(A1.SMOKE_APP1) | {"push_seed_base": 20000, "ret_seed_base": 30000}
RULE = dict(
    twin="Frozen Digital Twin v2.0 (b2_a6_mid + rev_mir_05, wells=4, zero retuning) across n=12 brand-new chips "
         "(seeds 6-17 = 48 organoids, counterbalanced 6 even / 6 odd, completely untouched during tuning or pilot runs)",
    registration="Specified in advance via local git commit before GPU launch (no git push / no external timestamp)",
    task="Confirmatory 12-chip replication of App #1 (Route 1 oracle-free fall-contingent wrong-wire suppression on "
         "live Asimov 1 in MuJoCo, knees_0.45 <-> payload_20kg unannounced reversal, collision-free push_seed_base=20000 "
         "and ret_seed_base=30000; reuses the exact 12 maps from V-app2-confirm)",
    controls="coached vs frozen (plasticity OFF, identical fall-triggered pulses) vs random (plasticity ON, fall-yoked "
             "random wire {0,1}) vs none (plasticity ON, 0 coaching pulses), plus uncorrected teacher on identical push seeds",
    unusable_rule="Per chip (4 organoids), average over all usable organoids with a separated quad (valid_w); any "
                  "chip with 0/4 usable organoids is excluded from paired tests and logged in excluded_zero_quad_chips "
                  "(never silently replaced with another seed)",
    gates="confirm_pass (secondary study): 0 runaways, none calm (0.35 <= none_acc <= 0.65), and coached live Asimov 1 "
          "full-20s standing survival (full_late, pooled B0+B1) beats ALL THREE controls (frozen, random, none) with "
          "diff > 0 and two-sided paired t-test p < 0.05 on seeds 6-17",
    outcomes="1A_confirmed: coached beats frozen, random & none two-sided (biological mechanism, not beating classical "
             "code); 1B_partial_or_random_miss: beats none/frozen or acc only but fails random two-sided (error-specificity "
             "unproven); 1C_null_or_unstable: no separation from frozen/none or unstable",
    cap_h=BUDGET_H,
)


def score_app1c(rows_by_mode: dict, uncorr_row: dict | None, seeds: tuple[int, ...]) -> dict:
    if any(rows_by_mode[m].get(sd) is None for m in MODES for sd in seeds):
        return {"tested": False, "confirm_pass": False, "outcome": "incomplete"}
    valid_seeds = tuple(sd for sd in seeds if len(rows_by_mode["coached"][sd].get("valid_wells") or []) > 0)
    excluded = [sd for sd in seeds if sd not in valid_seeds]
    use_seeds = valid_seeds if valid_seeds else seeds

    def chip_metrics(r: dict) -> dict:
        b0, b1 = r["blocks"][0], r["blocks"][1]
        s0 = 1.0 if b0["target"] == 0 else -1.0
        s1 = -s0
        return {
            "full_late": 0.5 * (b0["full_late"] + b1["full_late"]),
            "b0_full": b0["full_late"], "b1_full": b1["full_late"],
            "mean_s_late": 0.5 * (b0["mean_s_late"] + b1["mean_s_late"]),
            "acc_late": 0.5 * (b0["acc_late"] + b1["acc_late"]),
            "b0_acc": b0["acc_late"], "b1_acc": b1["acc_late"],
            "maj_acc_late": 0.5 * (b0["maj_acc_late"] + b1["maj_acc_late"]),
            "org_acc_late": 0.5 * (b0["org_acc_late_mean"] + b1["org_acc_late_mean"]),
            "z_shift": 0.5 * (s0 * b0["chip_z_late"] + s1 * b1["chip_z_late"]),
            "ret_full": 0.5 * (b0["ret_full"] + b1["ret_full"]),
            "ret_b0_full": b0["ret_full"], "ret_b1_full": b1["ret_full"],
            "ret_mean_s": 0.5 * (b0["ret_mean_s"] + b1["ret_mean_s"]),
            "ret_acc": 0.5 * (b0["ret_acc"] + b1["ret_acc"]),
            "ret_z_shift": 0.5 * (s0 * b0["ret_chip_z"] + s1 * b1["ret_chip_z"]),
            "falls": b0["falls"] + b1["falls"], "fb_pairings": b0["fb_pairings"] + b1["fb_pairings"],
        }

    by_m = {m: [chip_metrics(rows_by_mode[m][sd]) for sd in use_seeds] for m in MODES}
    agg = {}
    for m in MODES:
        ms = by_m[m]
        ws = [rows_by_mode[m][sd]["weights"] for sd in use_seeds]
        agg[m] = {
            "full_late": round(float(np.mean([x["full_late"] for x in ms])), 4),
            "b0_full": round(float(np.mean([x["b0_full"] for x in ms])), 4),
            "b1_full": round(float(np.mean([x["b1_full"] for x in ms])), 4),
            "mean_s_late": round(float(np.mean([x["mean_s_late"] for x in ms])), 2),
            "acc_late": round(float(np.mean([x["acc_late"] for x in ms])), 4),
            "b0_acc": round(float(np.mean([x["b0_acc"] for x in ms])), 4),
            "b1_acc": round(float(np.mean([x["b1_acc"] for x in ms])), 4),
            "maj_acc_late": round(float(np.mean([x["maj_acc_late"] for x in ms])), 4),
            "org_acc_late": round(float(np.mean([x["org_acc_late"] for x in ms])), 4),
            "z_shift": round(float(np.mean([x["z_shift"] for x in ms])), 4),
            "ret_full": round(float(np.mean([x["ret_full"] for x in ms])), 4),
            "ret_b0_full": round(float(np.mean([x["ret_b0_full"] for x in ms])), 4),
            "ret_b1_full": round(float(np.mean([x["ret_b1_full"] for x in ms])), 4),
            "ret_mean_s": round(float(np.mean([x["ret_mean_s"] for x in ms])), 2),
            "ret_acc": round(float(np.mean([x["ret_acc"] for x in ms])), 4),
            "ret_z_shift": round(float(np.mean([x["ret_z_shift"] for x in ms])), 4),
            "mean_falls": round(float(np.mean([x["falls"] for x in ms])), 1),
            "mean_fb_pairings": round(float(np.mean([x["fb_pairings"] for x in ms])), 1),
            "per_chip_full": [round(x["full_late"], 4) for x in ms],
            "per_chip_acc": [round(x["acc_late"], 4) for x in ms],
            "per_chip_ret_full": [round(x["ret_full"], 4) for x in ms],
            "per_chip_ret_z": [round(x["ret_z_shift"], 4) for x in ms],
            "weights": {"ee_gt10": round(float(np.mean([w["ee_gt10"] for w in ws])), 4),
                        "ee_ratio": round(float(np.mean([w["ee_ratio"] for w in ws])), 4),
                        "ie_ratio": round(float(np.mean([w["ie_ratio"] for w in ws])), 4),
                        "ie_p99": round(float(max(w["ie_p99"] for w in ws)), 2)},
        }

    def cmp(metric: str, ctrl: str) -> dict:
        a_v = np.asarray([x[metric] for x in by_m["coached"]], float)
        b_v = np.asarray([x[metric] for x in by_m[ctrl]], float)
        return A2C.paired_ttest_2s(a_v - b_v)

    ctrls = ("frozen", "random", "none")
    runaways = sum(int(bool(rows_by_mode[m][sd].get("runaway"))) for m in MODES for sd in seeds)
    vs_full = {c_: cmp("full_late", c_) for c_ in ctrls}
    vs_s = {c_: cmp("mean_s_late", c_) for c_ in ctrls}
    vs_acc = {c_: cmp("acc_late", c_) for c_ in ctrls}
    vs_ret_full = {c_: cmp("ret_full", c_) for c_ in ctrls}
    vs_ret_z = {c_: cmp("ret_z_shift", c_) for c_ in ctrls}
    none_calm = bool(0.35 <= agg["none"]["acc_late"] <= 0.65)
    c_ag = agg["coached"]
    confirm_ok = bool(
        runaways == 0 and none_calm and len(valid_seeds) >= 2
        and all(vs_full[c_]["diff"] > 0 and vs_full[c_]["p_2s"] < 0.05 for c_ in ctrls)
    )
    legacy_ok = bool(confirm_ok and c_ag["full_late"] >= 0.65 and c_ag["b0_full"] > 0.55 and c_ag["b1_full"] > 0.55)
    partial_ok = bool(
        runaways == 0 and none_calm and len(valid_seeds) >= 2 and (
            (vs_full["none"]["diff"] > 0 and vs_full["none"]["p_2s"] < 0.05)
            or (vs_full["frozen"]["diff"] > 0 and vs_full["frozen"]["p_2s"] < 0.05)
            or all(vs_acc[c_]["diff"] > 0 and vs_acc[c_]["p_2s"] < 0.05 for c_ in ctrls)
        )
    )
    outcome = "1A_confirmed" if confirm_ok else ("1B_partial_or_random_miss" if partial_ok else "1C_null_or_unstable")
    uncorr_out = None
    if uncorr_row:
        uf = [0.5 * (uncorr_row["by_seed"][str(sd)][0]["full_late"] + uncorr_row["by_seed"][str(sd)][1]["full_late"])
              for sd in use_seeds if str(sd) in uncorr_row["by_seed"]]
        us = [0.5 * (uncorr_row["by_seed"][str(sd)][0]["mean_s_late"] + uncorr_row["by_seed"][str(sd)][1]["mean_s_late"])
              for sd in use_seeds if str(sd) in uncorr_row["by_seed"]]
        if uf:
            uncorr_out = {"full_late": round(float(np.mean(uf)), 4), "mean_s_late": round(float(np.mean(us)), 2)}
    return {
        "tested": True, "outcome": outcome, "confirm_pass": confirm_ok, "legacy_bar_065": legacy_ok,
        "runaways": runaways, "none_calm": none_calm, "n_chips_used": len(valid_seeds),
        "valid_seeds": list(valid_seeds), "excluded_zero_quad_chips": excluded,
        "uncorrected": uncorr_out, "by_mode": agg,
        "coached_vs_ctrl_full": vs_full, "coached_vs_ctrl_s": vs_s, "coached_vs_ctrl_acc": vs_acc,
        "coached_vs_ctrl_ret_full": vs_ret_full, "coached_vs_ctrl_ret_z": vs_ret_z,
        "ensemble_boost_over_single_org": round(c_ag["acc_late"] - c_ag["org_acc_late"], 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/app1_confirm_v2")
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
    pz_map = dict(SMOKE_MAP) if a.smoke else dict(PROTO_MAP)
    pz = dict(SMOKE_CONFIRM) if a.smoke else dict(PROTO_CONFIRM)
    seeds = (6,) if a.smoke else SEEDS
    b_init = out / "budget.json"
    used_h = float(json.loads(b_init.read_text()).get("gpu_s", 0.0)) / 3600.0 if (not a.smoke and b_init.exists()) else 0.0

    def run_and_budget(fn, jobs):
        nonlocal used_h
        if a.score_only or not jobs:
            return []
        res = S1.run_pool(fn, jobs, a.workers)
        used_h = S1.add_budget(out, res)
        return res

    def load_json(stem: str):
        p = out / "jobs" / f"{stem}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def seed_map_cached(sd: int) -> bool:
        if a.smoke or a.score_only:
            return False
        st = S2B.map_stem_p(ARM_NAME, ARM_PARAMS, sd, pz_map, model)
        dst = out / "jobs"
        exts = (".json", ".rest_raw.npy")
        if all((dst / f"{st}{e}").exists() for e in exts):
            return True
        for src in (Path("outputs/app2_confirm_v2/jobs"), Path("outputs/app1_asimov_adapt_v2/jobs")):
            if all((src / f"{st}{e}").exists() for e in exts):
                dst.mkdir(parents=True, exist_ok=True)
                for e in exts:
                    shutil.copy2(src / f"{st}{e}", dst / f"{st}{e}")
                return True
        return False

    def save_now():
        all_rows, quads_out = [], {}
        for sd in seeds:
            mr = load_json(S2B.map_stem_p(ARM_NAME, ARM_PARAMS, sd, pz_map, model))
            if mr:
                all_rows.append(mr)
                quads_out[str(sd)] = sum(q is not None for q in mr.get("quads", []))
        uncorr_r = load_json(A1.stem_uncorr(seeds, pz))
        if uncorr_r:
            all_rows.append(uncorr_r)
        rows_m = {m: {} for m in MODES}
        for m in MODES:
            for sd in seeds:
                r = load_json(A1.stem_app1(m, sd, pz, model))
                rows_m[m][sd] = r
                if r:
                    all_rows.append(r)
        res = score_app1c(rows_m, uncorr_r, seeds)
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        summary = {
            "rule": RULE, "arm": ARM_NAME, "params": ARM_PARAMS, "plast": PLAST_CFG,
            "seeds": list(seeds), "proto": {"map": pz_map, "app1": pz},
            "gpu_h": gpu_h, "used_h": uh, "quads": quads_out, "usable_organoids": sum(quads_out.values()),
            "total_organoids": 4 * len(seeds), "result": res,
            "confirm_pass": bool(res.get("confirm_pass")), "outcome": res.get("outcome"),
        }
        clv.write_json(out / "app1_confirm.json", summary)
        return summary

    if not a.score_only:
        map_jobs = [(ARM_NAME, ARM_PARAMS, sd, pz_map, model, str(out)) for sd in seeds if not seed_map_cached(sd)]
        run_and_budget(S2B._safe_map_p, map_jobs)
        ur = A1.eval_uncorr_baseline(seeds, pz, out)
        used_h = S1.add_budget(out, [ur])
        save_now()
        for sd in seeds:
            for m in MODES:
                if not a.smoke and used_h >= BUDGET_H:
                    break
                run_and_budget(A1._safe_app1, [(m, sd, pz, pz_map, model, str(out))])
                save_now()

    summary = save_now()
    bm = (summary["result"].get("by_mode") or {})
    print(json.dumps({
        "outcome": summary["outcome"], "confirm_pass": summary["confirm_pass"],
        "gpu_h": summary["gpu_h"], "used_h": summary["used_h"],
        "usable_organoids": f"{summary['usable_organoids']}/{summary['total_organoids']}",
        "full_late": {m: (bm.get(m) or {}).get("full_late") for m in MODES},
        "uncorrected_full": (summary["result"].get("uncorrected") or {}).get("full_late"),
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()
