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
import closed_loop_vestibular as clv
import drift_organoid as D
import stage1_v2 as S1
import v3_common as V3

from biocompute.runguard import Guard, job_key

BUDGET_H = 10.0
RUN_KINDS = ("odd_rand", "odd_pred", "many_std", "odd_rand_frozen", "many_std_frozen")
SESOI_DEC = 0.25
SESOI_ALL7 = 0.35
PROTO = dict(
    warm_s=30.0,
    cal_n=20,
    cal_isi_ms=2000.0,
    n_events=300,
    ratio=5,
    isi_ms=1000.0,
    pulse_gap_ms=10.0,
    charge_pc=400.0,
    chunk_ms=1000.0,
    cross_thr=0.15,
)
SMOKE = dict(
    warm_s=1.0,
    cal_n=4,
    cal_isi_ms=600.0,
    n_events=30,
    ratio=5,
    isi_ms=500.0,
    pulse_gap_ms=10.0,
    charge_pc=400.0,
    chunk_ms=500.0,
    cross_thr=0.15,
)
RULE = dict(
    twin="Frozen Digital Twin v2.0 (b2_a6_mid + rev_mir_05, zero retuning) on n=12 fresh chips (seeds 18-29)",
    registration="Specified in advance via local git commit before GPU launch (no git push / no external timestamp)",
    task="Genuine deviance detection vs frequency-dependent SSA (Zhang et al., 2025 adapted to 8-electrode wells at "
         "ratio=5, p(B)=0.20, 300 events @ 1 Hz, counterbalanced target_b in {0,1}): odd_rand (plastic), odd_pred "
         "(plastic, periodic every 5th), many_std (plastic, B on exact odd_rand indices + 4 companions ranked by "
         "abs(G[e, dec[B]]) with balanced non-B counts), plus frozen odd_rand_frozen & many_std_frozen controls",
    primary="Single primary outcome: late-window (events 151-300) plasticity-dependent deviance interaction on the same "
            "physical B stimulus and dec[B] electrode: Delta_DD = (odd_rand(B) - many_std(B))_plastic - "
            "(odd_rand(B) - many_std(B))_frozen. Three pre-specified outcomes with TOST SESOI=0.25 spikes (Lakens 2017): "
            "(1) positive_deviance_detection (Delta_DD > 0, p_2s < 0.05); (2) pure_ssa_equivalent_to_zero (TOST 90% CI "
            "inside [-0.25, +0.25], p_tost < 0.05 AND SSA > 0, p_2s < 0.05); (3) inconclusive.",
    secondary="Component contrasts DD_plastic, DD_frozen, SSA, MMR, all7 readout (SESOI=0.35), history-matched "
              "regularity sensitivity (odd_rand gap==5 vs odd_pred), and low-overlap well sensitivity (|G|<=0.15).",
    cap_h=BUDGET_H,
)


def select_companions_abs(G: np.ndarray, q: dict, target_b: int, n_comp: int = 4) -> dict:
    enc_b = int(q["enc"][target_b])
    dec_b = int(q["dec"][target_b])
    cands = [e for e in range(8) if e not in (enc_b, dec_b)]
    ranked = sorted(cands, key=lambda e: (abs(float(G[e, dec_b])), e))
    picked = ranked[:n_comp]
    signed = [round(float(G[e, dec_b]), 4) for e in picked]
    abs_g = [round(abs(float(G[e, dec_b])), 4) for e in picked]
    return {
        "enc_b": enc_b,
        "dec_b": dec_b,
        "companions": picked,
        "signed_cross": signed,
        "abs_cross": abs_g,
        "max_abs_cross": max(abs_g) if abs_g else 0.0,
        "all_le_015": bool(all(x <= 0.15 for x in abs_g)),
    }


def make_exp4_sequences(n_events: int, ratio: int, seed: int, target_b: int) -> dict:
    n_b = n_events // ratio
    rng = np.random.default_rng(91000 + 100 * seed + target_b)
    b_idx = []
    for blk in range(n_b):
        lo = blk * ratio
        hi = lo + ratio
        choices = [i for i in range(lo, hi) if (not b_idx or i - b_idx[-1] >= 2)]
        b_idx.append(int(rng.choice(choices)))
    b_set = set(b_idx)
    odd_rand = [0 if i in b_set else 1 for i in range(n_events)]
    odd_pred = [0 if (i % ratio == ratio - 1) else 1 for i in range(n_events)]

    non_b_slots = [i for i in range(n_events) if i not in b_set]
    pool = []
    per_comp = len(non_b_slots) // (ratio - 1)
    for c_id in range(1, ratio):
        pool.extend([c_id] * per_comp)
    rem = len(non_b_slots) - len(pool)
    for r_i in range(rem):
        pool.append(1 + (r_i % (ratio - 1)))
    rng.shuffle(pool)
    for idx in range(1, len(pool)):
        if pool[idx] == pool[idx - 1]:
            for j in range(idx + 1, len(pool)):
                if pool[j] != pool[idx - 1]:
                    pool[idx], pool[j] = pool[j], pool[idx]
                    break
    many_std = [0] * n_events
    for slot, cid in zip(non_b_slots, pool):
        many_std[slot] = cid

    def gaps_of(seq: list[int]) -> list[int]:
        last = None
        out = []
        for i, s in enumerate(seq):
            if s == 0:
                out.append(-1 if last is None else i - last)
                last = i
            else:
                out.append(0)
        return out

    return {
        "odd_rand": odd_rand,
        "odd_pred": odd_pred,
        "many_std": many_std,
        "gaps_odd_rand": gaps_of(odd_rand),
        "gaps_odd_pred": gaps_of(odd_pred),
        "gaps_many_std": gaps_of(many_std),
    }


def stem_exp4(kind: str, target_b: int, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"v3_exp4_{kind}_b{target_b}_s{seed}", {
        "params": V3.ARM_PARAMS,
        "plast": {"rule": "off"} if kind.endswith("_frozen") else V3.PLAST_BASE,
        "kind": kind,
        "target_b": target_b,
        "seed": seed,
        "proto": pz,
        "model": model,
    })


def eval_exp4_job(job: tuple) -> dict:
    kind, target_b, seed, pz, pz_map, model, out, map_dir = job
    st = stem_exp4(kind, target_b, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    prov = V3.runtime_provenance()
    if path.exists():
        ex = json.loads(path.read_text())
        V3.assert_provenance_match(ex, prov, path)
        return ex
    mp, targets = V3.load_map_v3(Path(map_dir), seed, pz_map, model)
    quads, rest_hz, maps_g = mp["quads"], mp["rest_hz_per_organoid"], mp["maps"]
    valid_w = [w for w, q in enumerate(quads) if q is not None]
    comp_info = {}
    for w in valid_w:
        comp_info[str(w)] = select_companions_abs(np.asarray(maps_g[w], float), quads[w], target_b, pz["ratio"] - 1)
    seqs = make_exp4_sequences(pz["n_events"], pz["ratio"], seed, target_b)
    base_kind = kind.replace("_frozen", "")
    seq = seqs[base_kind]
    gaps = seqs[f"gaps_{base_kind}"]
    is_ms = base_kind == "many_std"
    is_frozen = kind.endswith("_frozen")

    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"exp4:{kind}:b{target_b}:s{seed}", Path(out) / "heartbeat")
    dev, masks = V3.build_dev_v3(V3.ARM_PARAMS, seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    amp = pz["charge_pc"] / S1.F.MAX_PC
    dropped0 = dev.pulses_dropped

    prev_T, prev_CH = V3.step_quiet_keep_tail(dev, 0.2, min(200.0, pz["chunk_ms"]), g, st, "pre_cal")
    run_ev, _ = V3.make_probe_runner(dev, quads, amp, pz["pulse_gap_ms"], prev_T, prev_CH)

    for i in range(pz["cal_n"]):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} cal {i}/{pz['cal_n']}")
        run_ev(i % 2, pz["cal_isi_ms"])

    c.plasticity = None if is_frozen else V3.make_v3_rules(V3.PLAST_BASE, c, targets.to(c.device))
    events = []
    recent = []
    rest_mean = max(float(np.mean(rest_hz)), 0.1)
    runaway = False

    for i, stim_id in enumerate(seq):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} ev {i}/{len(seq)}")
        if is_ms:
            if stim_id == 0:
                chans = [8 * w + quads[w]["enc"][target_b] for w in valid_w]
                rk = target_b
            else:
                chans = [8 * w + comp_info[str(w)]["companions"][stim_id - 1] for w in valid_w]
                rk = target_b
        else:
            k_wire = target_b if stim_id == 0 else (1 - target_b)
            chans = [8 * w + quads[w]["enc"][k_wire] for w in valid_w]
            rk = k_wire
        dv, cv, av, n_sp = run_ev(rk, pz["isi_ms"], chans_override=chans, read_k=rk)
        events.append({
            "i": i,
            "stim_id": int(stim_id),
            "is_b": int(stim_id == 0),
            "gap_b": int(gaps[i]),
            "read_wire": int(rk),
            "raw_dec": [round(float(x), 3) for x in dv],
            "raw_cross": [round(float(x), 3) for x in cv],
            "raw_all7": [round(float(x), 3) for x in av],
        })
        recent.append(n_sp)
        if (i + 1) % 30 == 0 or (i + 1) == len(seq):
            w_n = min(30, len(recent))
            hz = sum(recent[-w_n:]) / (dev.n_channels * w_n * pz["isi_ms"] / 1000.0)
            if hz > D.RUNAWAY * rest_mean:
                runaway = True
                break
        if g.due():
            g.check(bool(torch.isfinite(c.v).all() and torch.isfinite(c.w).all()), "culture state has NaN/Inf")
            g.check(bool((c.w >= 0).all()), "negative weights")
            g.beat(i, len(seq), phase=kind)

    g.check(dev.pulses_dropped == dropped0, f"{dev.pulses_dropped - dropped0} pulses dropped")
    weights = V3.weight_snapshot_full(c, masks)
    res = {
        "kind": "v3_exp4_deviance",
        "run_kind": kind,
        "target_b": target_b,
        "seed": seed,
        "stem": st,
        "provenance": prov,
        "valid_wells": valid_w,
        "companions": comp_info,
        "runaway": runaway,
        "weights": weights,
        "events": events,
        "wall_s": round(time.time() - t0, 1),
    }
    clv.write_json(path, res)
    g.beat(1, 1, force=True, wall_s=res["wall_s"])
    on_gpu = c.device.type == "cuda"
    del dev, c
    if on_gpu:
        torch.cuda.empty_cache()
    return res


def _safe_exp4(job):
    try:
        return eval_exp4_job(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def score_exp4(rows: dict, seeds: tuple[int, ...], ratio: int) -> dict:
    if any(rows.get((k, b, sd)) is None for k in RUN_KINDS for b in (0, 1) for sd in seeds):
        return {"tested": False, "outcome": "incomplete"}
    valid_seeds = tuple(sd for sd in seeds if len(rows[("odd_rand", 0, sd)].get("valid_wells") or []) > 0)
    excluded = [sd for sd in seeds if sd not in valid_seeds]
    use_seeds = valid_seeds if valid_seeds else seeds
    runaways = sum(int(bool(rows[(k, b, sd)].get("runaway"))) for k in RUN_KINDS for b in (0, 1) for sd in seeds)

    def eval_window(late_only: bool, low_overlap_only: bool) -> dict:
        out_by_ch = {}
        for field_name, sesoi in (("raw_dec", SESOI_DEC), ("raw_all7", SESOI_ALL7)):
            chip_vals = {m: [] for m in (
                "b_dev_pl", "b_std_pl", "b_ms_pl", "b_pred_pl", "b_dev_gap5_pl",
                "b_dev_fr", "b_ms_fr", "dd_pl", "dd_fr", "dd_interaction", "ssa", "mmr", "reg_all", "reg_gap5",
            )}
            n_wire_used = 0
            for sd in use_seeds:
                per_b = {m: [] for m in chip_vals}
                for b in (0, 1):
                    r_or = rows[("odd_rand", b, sd)]
                    r_or_opp = rows[("odd_rand", 1 - b, sd)]
                    r_op = rows[("odd_pred", b, sd)]
                    r_ms = rows[("many_std", b, sd)]
                    r_orf = rows[("odd_rand_frozen", b, sd)]
                    r_msf = rows[("many_std_frozen", b, sd)]
                    vw = r_or["valid_wells"]
                    if low_overlap_only:
                        vw = [w for w in vw if r_ms["companions"][str(w)]["all_le_015"]]
                    if not vw:
                        continue
                    n_wire_used += len(vw)

                    def mean_resp(r_obj: dict, pred_fn) -> float:
                        evs = r_obj["events"]
                        sub = evs[len(evs) // 2 :] if late_only else evs
                        vals = [float(np.mean([e[field_name][w] for w in vw])) for e in sub if pred_fn(e)]
                        return float(np.mean(vals)) if vals else float("nan")

                    b_dev_pl = mean_resp(r_or, lambda e: e["is_b"] == 1)
                    b_std_pl = mean_resp(r_or_opp, lambda e: e["is_b"] == 0)
                    b_ms_pl = mean_resp(r_ms, lambda e: e["is_b"] == 1)
                    b_pred_pl = mean_resp(r_op, lambda e: e["is_b"] == 1)
                    b_dev_g5 = mean_resp(r_or, lambda e: e["is_b"] == 1 and e["gap_b"] == ratio)
                    b_dev_fr = mean_resp(r_orf, lambda e: e["is_b"] == 1)
                    b_ms_fr = mean_resp(r_msf, lambda e: e["is_b"] == 1)
                    dd_pl = b_dev_pl - b_ms_pl
                    dd_fr = b_dev_fr - b_ms_fr
                    per_b["b_dev_pl"].append(b_dev_pl)
                    per_b["b_std_pl"].append(b_std_pl)
                    per_b["b_ms_pl"].append(b_ms_pl)
                    per_b["b_pred_pl"].append(b_pred_pl)
                    per_b["b_dev_gap5_pl"].append(b_dev_g5)
                    per_b["b_dev_fr"].append(b_dev_fr)
                    per_b["b_ms_fr"].append(b_ms_fr)
                    per_b["dd_pl"].append(dd_pl)
                    per_b["dd_fr"].append(dd_fr)
                    per_b["dd_interaction"].append(dd_pl - dd_fr)
                    per_b["ssa"].append(b_ms_pl - b_std_pl)
                    per_b["mmr"].append(b_dev_pl - b_std_pl)
                    per_b["reg_all"].append(b_dev_pl - b_pred_pl)
                    per_b["reg_gap5"].append(b_dev_g5 - b_pred_pl)
                for m in chip_vals:
                    if per_b[m]:
                        chip_vals[m].append(float(np.nanmean(per_b[m])))
            means = {m: round(float(np.nanmean(chip_vals[m])), 4) if chip_vals[m] else 0.0 for m in chip_vals}
            dd_int_st = V3.paired_stats_2s(np.asarray(chip_vals["dd_interaction"], float))
            dd_tost = V3.tost_equivalence(np.asarray(chip_vals["dd_interaction"], float), sesoi)
            ssa_st = V3.paired_stats_2s(np.asarray(chip_vals["ssa"], float))
            mmr_st = V3.paired_stats_2s(np.asarray(chip_vals["mmr"], float))
            dd_pl_st = V3.paired_stats_2s(np.asarray(chip_vals["dd_pl"], float))
            dd_fr_st = V3.paired_stats_2s(np.asarray(chip_vals["dd_fr"], float))
            reg_all_st = V3.paired_stats_2s(np.asarray(chip_vals["reg_all"], float))
            reg_g5_st = V3.paired_stats_2s(np.asarray(chip_vals["reg_gap5"], float))
            if dd_int_st["diff"] > 0 and dd_int_st["p_2s"] < 0.05:
                outcome = "positive_deviance_detection"
            elif dd_tost["equivalent"] and ssa_st["diff"] > 0 and ssa_st["p_2s"] < 0.05:
                outcome = "pure_ssa_equivalent_to_zero"
            else:
                outcome = "inconclusive"
            out_by_ch[field_name] = {
                "outcome": outcome,
                "wire_roles_used": n_wire_used,
                "means": means,
                "dd_interaction": dd_int_st,
                "dd_interaction_tost": dd_tost,
                "dd_plastic": dd_pl_st,
                "dd_frozen": dd_fr_st,
                "ssa": ssa_st,
                "mmr": mmr_st,
                "reg_all": reg_all_st,
                "reg_gap5_matched": reg_g5_st,
                "per_chip_dd_interaction": [round(float(x), 4) for x in chip_vals["dd_interaction"]],
            }
        return out_by_ch

    all_rows = [rows[(k, b, sd)] for k in RUN_KINDS for b in (0, 1) for sd in seeds]
    all_max_cross = [
        rows[("many_std", b, sd)]["companions"][str(w)]["max_abs_cross"]
        for b in (0, 1) for sd in use_seeds for w in rows[("many_std", b, sd)]["valid_wells"]
    ]
    n_le_015 = sum(
        int(rows[("many_std", b, sd)]["companions"][str(w)]["all_le_015"])
        for b in (0, 1) for sd in use_seeds for w in rows[("many_std", b, sd)]["valid_wells"]
    )
    late_all = eval_window(late_only=True, low_overlap_only=False)
    late_low = eval_window(late_only=True, low_overlap_only=True)
    full_all = eval_window(late_only=False, low_overlap_only=False)
    return {
        "tested": True,
        "primary_outcome": late_all["raw_dec"]["outcome"],
        "runaways": runaways,
        "n_chips_used": len(use_seeds),
        "valid_seeds": list(use_seeds),
        "excluded_zero_quad_chips": excluded,
        "companion_overlap": {
            "n_wire_roles": len(all_max_cross),
            "n_all_le_015": n_le_015,
            "median_max_abs_cross": round(float(np.median(all_max_cross)), 4) if all_max_cross else 0.0,
            "p90_max_abs_cross": round(float(np.quantile(all_max_cross, 0.9)), 4) if all_max_cross else 0.0,
        },
        "provenance_check": V3.check_provenance(all_rows),
        "late_all_wells": late_all,
        "late_low_overlap_le_015": late_low,
        "full_all_wells": full_all,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/v3_suite/exp4_deviance")
    ap.add_argument("--map-dir", default="outputs/v3_suite/maps")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    import faulthandler

    faulthandler.register(signal.SIGUSR1)
    torch.set_num_threads(4)
    out = Path(a.out) / "smoke" if a.smoke else Path(a.out)
    map_dir = (out / "maps") if a.smoke else Path(a.map_dir)
    if a.smoke and not a.score_only:
        shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    map_dir.mkdir(parents=True, exist_ok=True)
    model = dict(S1.SMOKE_MODEL) if a.smoke else {}
    pz_map = dict(V3.SMOKE_MAP) if a.smoke else dict(V3.PROTO_MAP)
    pz = dict(SMOKE) if a.smoke else dict(PROTO)
    seeds = (V3.DEV_SEED,) if a.smoke else V3.SEEDS_12
    b_init = out / "budget.json"
    used_h = float(json.loads(b_init.read_text()).get("gpu_s", 0.0)) / 3600.0 if (not a.smoke and b_init.exists()) else 0.0

    def run_and_budget(fn, jobs):
        nonlocal used_h
        if a.score_only or not jobs:
            return []
        res = S1.run_pool(fn, jobs, a.workers)
        used_h = S1.add_budget(out, res)
        return res

    def load_row(k: str, b: int, sd: int):
        p = out / "jobs" / f"{stem_exp4(k, b, sd, pz, model)}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def save_now():
        rows = {(k, b, sd): load_row(k, b, sd) for k in RUN_KINDS for b in (0, 1) for sd in seeds}
        all_rows = [r for r in rows.values() if r is not None]
        res = score_exp4(rows, seeds, pz["ratio"])
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        summary = {
            "rule": RULE,
            "arm": V3.ARM_NAME,
            "params": V3.ARM_PARAMS,
            "plast": V3.PLAST_BASE,
            "seeds": list(seeds),
            "proto": {"map": pz_map, "exp4": pz},
            "gpu_h": gpu_h,
            "used_h": uh,
            "result": res,
            "primary_outcome": res.get("primary_outcome"),
        }
        clv.write_json(out / "exp4_deviance.json", summary)
        return summary

    if not a.score_only:
        mjobs = [(sd, pz_map, model, str(map_dir)) for sd in seeds if not V3.map_ready_v3(map_dir, sd, pz_map, model)]
        run_and_budget(V3.safe_map_v3, mjobs)
        todo = [
            (k, b, sd, pz, pz_map, model, str(out), str(map_dir))
            for sd in seeds for k in RUN_KINDS for b in (0, 1)
            if load_row(k, b, sd) is None
        ]
        if a.workers > 1 and len(todo) > 1:
            for i in range(0, len(todo), a.workers):
                if not a.smoke and used_h >= BUDGET_H:
                    break
                run_and_budget(_safe_exp4, todo[i : i + a.workers])
                save_now()
        else:
            for j in todo:
                if not a.smoke and used_h >= BUDGET_H:
                    break
                run_and_budget(_safe_exp4, [j])
                save_now()

    summary = save_now()
    r = summary["result"]
    ld = (r.get("late_all_wells") or {}).get("raw_dec") or {}
    print(json.dumps({
        "primary_outcome": summary["primary_outcome"],
        "gpu_h": summary["gpu_h"],
        "dd_interaction_dec": ld.get("dd_interaction"),
        "dd_tost_dec": ld.get("dd_interaction_tost"),
        "ssa_dec": ld.get("ssa"),
        "reg_gap5_dec": ld.get("reg_gap5_matched"),
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()
