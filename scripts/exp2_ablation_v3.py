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
import exp1_transplant_v3 as E1
import stage1_v2 as S1
import tier2_v2 as T2
import v3_common as V3

from biocompute.runguard import Guard, job_key

BUDGET_H = 14.0
ARMS = ("frozen", "scaling_only", "stdp_only", "full", "ee_only", "ei_only", "conv_stdp")
PLAST_ARMS = {
    "frozen": {"rule": "off"},
    "scaling_only": dict(V3.PLAST_BASE) | {"stdp_scale": 0.0, "exc_target": "all"},
    "stdp_only": dict(V3.PLAST_BASE) | {"inh_scaling_eta": 0.0, "exc_target": "all"},
    "full": dict(V3.PLAST_BASE),
    "ee_only": dict(V3.PLAST_BASE) | {"exc_target": "ee"},
    "ei_only": dict(V3.PLAST_BASE) | {"exc_target": "ei"},
    "conv_stdp": dict(V3.PLAST_BASE) | {"a_plus": 0.010, "a_minus": 0.012, "reversed": False, "exc_target": "all"},
}
PROTO = dict(
    warm_s=30.0,
    cal_n=20,
    cal_isi_ms=2000.0,
    n_oddball=300,
    ratio=6,
    isi_ms=1000.0,
    wash_s=30.0,
    post_n=40,
    post_isi_ms=2000.0,
    pulse_gap_ms=10.0,
    charge_pc=400.0,
    chunk_ms=1000.0,
    clip_z=3.0,
    sd_floor=0.5,
)
SMOKE = dict(
    warm_s=1.0,
    cal_n=4,
    cal_isi_ms=600.0,
    n_oddball=24,
    ratio=6,
    isi_ms=500.0,
    wash_s=2.0,
    post_n=8,
    post_isi_ms=600.0,
    pulse_gap_ms=10.0,
    charge_pc=400.0,
    chunk_ms=500.0,
    clip_z=3.0,
    sd_floor=0.5,
)
RULE = dict(
    twin="Frozen Digital Twin v2.0 (b2_a6_mid, zero retuning) on n=12 fresh chips (seeds 18-29)",
    registration="Specified in advance via local git commit before GPU launch (no git push / no external timestamp)",
    arms="7 arms: frozen, scaling_only (stdp_scale=0, matched tau_forget=2700 s), stdp_only (inh_scaling_eta=0), "
         "full (rev_mir_05, reused from Exp 1 online + Condition A 30 s with identical branch RNG), ee_only "
         "(exc_target='ee' + scaling), ei_only (exc_target='ei' + scaling), conv_stdp (time-reflected window "
         "a_plus=0.010, a_minus=0.012, reversed=False matching -0.002 signed area + scaling). Plasticity disabled "
         "immediately before 30 s rest in all arms.",
    primary="Single primary outcome: late-window (events 151-300) online chip ROC-AUC (on_auc_a7). Confirmatory family "
            "(Holm-Bonferroni adjusted across 4 contrasts, two-sided paired t-test): STDP main effect, Scaling main "
            "effect, 2x2 interaction (full - scaling) - (stdp_only - frozen), and polarity reflection (full - conv_stdp).",
    secondary="Holm-adjusted synaptic-class contrasts (ee_only vs scaling_only, ei_only vs scaling_only, ee_only vs "
              "ei_only, full vs ee_only), full-stream 1-300 AUC, post-30 s frozen delta_raw_all7 & AUC, firing-rate "
              "stability, runaways, pathway separation, and per-class (E->E, E->I, I->E) weight remodeling.",
    cap_h=BUDGET_H,
)


def stem_exp2(arm: str, std_k: int, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"v3_exp2_{arm}_std{std_k}_s{seed}", {
        "params": V3.ARM_PARAMS,
        "arm": arm,
        "plast": PLAST_ARMS[arm],
        "std_k": std_k,
        "seed": seed,
        "proto": pz,
        "model": model,
    })


def _full_from_exp1(exp1_dir: Path, seed: int, std_k: int, pz: dict, model: dict) -> dict | None:
    e1_pz = dict(E1.SMOKE) if model else dict(E1.PROTO)
    p = exp1_dir / "jobs" / f"{E1.stem_exp1(seed, e1_pz, model)}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    d_key = str(int(round(pz["wash_s"])))
    sk = str(std_k)
    pevs = ((r.get("branches") or {}).get("A") or {}).get(sk, {}).get(d_key)
    if pevs is None:
        return None
    return {
        "kind": "v3_exp2_ablation",
        "arm": "full",
        "std_k": std_k,
        "seed": seed,
        "stem": f"reused_from_{r['stem']}",
        "provenance": r.get("provenance"),
        "valid_wells": r["valid_wells"],
        "runaway": bool((r.get("runaways_by_pol") or {}).get(sk, False)),
        "rate_ratio_end": (r.get("rate_ratios_end") or {}).get(sk, 1.0),
        "rate_ratio_max": (r.get("rate_ratios_max") or {}).get(sk, 1.0),
        "immutability_ok": True,
        "weights": r["weights_train"][sk],
        "online_events": r["online_events"][sk],
        "post_events": pevs,
        "wall_s": 0.0,
    }


def eval_exp2_job(job: tuple) -> dict:
    arm, std_k, seed, pz, pz_map, model, out, map_dir, exp1_dir = job
    if arm == "full" and exp1_dir:
        reused = _full_from_exp1(Path(exp1_dir), seed, std_k, pz, model)
        if reused is not None:
            return reused
    st = stem_exp2(arm, std_k, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    prov = V3.runtime_provenance()
    if path.exists():
        ex = json.loads(path.read_text())
        V3.assert_provenance_match(ex, prov, path)
        return ex
    mp, targets = V3.load_map_v3(Path(map_dir), seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    valid_w = [w for w, q in enumerate(quads) if q is not None]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"exp2:{arm}:std{std_k}:s{seed}", Path(out) / "heartbeat")
    dev, masks = V3.build_dev_v3(V3.ARM_PARAMS, seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    ee_m, ei_m, ie_m, ii_m, w_ee0, w_ei0, w_ie0, w_ii0, *_ = masks
    amp = pz["charge_pc"] / S1.F.MAX_PC
    dropped0 = dev.pulses_dropped

    prev_T, prev_CH = V3.step_quiet_keep_tail(dev, 0.2, min(200.0, pz["chunk_ms"]), g, st, "pre_cal")
    run_ev, ev_state = V3.make_probe_runner(dev, quads, amp, pz["pulse_gap_ms"], prev_T, prev_CH)

    cal_dec, cal_a7 = {0: [], 1: []}, {0: [], 1: []}
    for i in range(pz["cal_n"]):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} in cal {i}/{pz['cal_n']}")
        k = i % 2
        dv, _, av, _ = run_ev(k, pz["cal_isi_ms"])
        cal_dec[k].append(dv)
        cal_a7[k].append(av)
    mu_d = {k: np.mean(cal_dec[k], axis=0) for k in (0, 1)}
    sd_d = {k: np.maximum(np.std(cal_dec[k], axis=0), float(pz["sd_floor"])) for k in (0, 1)}
    mu_7 = {k: np.mean(cal_a7[k], axis=0) for k in (0, 1)}
    sd_7 = {k: np.maximum(np.std(cal_a7[k], axis=0), float(pz["sd_floor"])) for k in (0, 1)}
    clip_z = float(pz["clip_z"])

    def score_ev(dv: np.ndarray, av: np.ndarray, k: int) -> tuple[float, float, list[float], list[float]]:
        zd = np.clip((dv - mu_d[k]) / sd_d[k], -clip_z, clip_z)
        z7 = np.clip((av - mu_7[k]) / sd_7[k], -clip_z, clip_z)
        cd = float(np.mean([zd[w] for w in valid_w])) if valid_w else 0.0
        c7 = float(np.mean([z7[w] for w in valid_w])) if valid_w else 0.0
        return round(cd, 4), round(c7, 4), [round(float(x), 4) for x in zd], [round(float(x), 4) for x in z7]

    pcfg = PLAST_ARMS[arm]
    c.plasticity = V3.make_v3_rules(pcfg, c, targets.to(c.device))
    seq = T2.oddball_seq(pz["n_oddball"], pz["ratio"], std_k, seed)
    on_events, recent, rr_list = [], [], []
    rest_mean = max(float(np.mean(rest_hz)), 0.1)
    runaway = False
    for i, k in enumerate(seq):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} oddball {i}/{len(seq)}")
        k_i = int(k)
        dv, cv, av, n_sp = run_ev(k_i, pz["isi_ms"])
        cd, c7, zd, z7 = score_ev(dv, av, k_i)
        on_events.append({
            "i": i,
            "k": k_i,
            "is_dev": int(k_i != std_k),
            "chip_z_dec": cd,
            "chip_z_all7": c7,
            "org_z_dec": zd,
            "org_z_all7": z7,
            "raw_dec": [round(float(x), 3) for x in dv],
            "raw_cross": [round(float(x), 3) for x in cv],
            "raw_all7": [round(float(x), 3) for x in av],
        })
        recent.append(n_sp)
        if (i + 1) % 30 == 0 or (i + 1) == len(seq):
            w_n = min(30, len(recent))
            hz = sum(recent[-w_n:]) / (dev.n_channels * w_n * pz["isi_ms"] / 1000.0)
            rr_list.append(hz / rest_mean)
            if hz > D.RUNAWAY * rest_mean:
                runaway = True
                break
        if g.due():
            g.check(bool(torch.isfinite(c.v).all() and torch.isfinite(c.w).all()), "culture state has NaN/Inf")
            g.check(bool((c.w >= 0).all()), "negative weights")
            g.beat(i, len(seq), phase="oddball")

    c.plasticity = None
    if arm == "frozen":
        imm_ok = bool(torch.equal(c.w, c.w0))
    elif arm == "scaling_only":
        imm_ok = bool(torch.equal(c.w[c.syn_exc], c.w0[c.syn_exc]))
    elif arm == "stdp_only":
        imm_ok = bool(torch.equal(c.w[ie_m], w_ie0) and torch.equal(c.w[ii_m], w_ii0))
    elif arm == "ee_only":
        imm_ok = bool(torch.equal(c.w[ei_m], w_ei0))
    elif arm == "ei_only":
        imm_ok = bool(torch.equal(c.w[ee_m], w_ee0))
    else:
        imm_ok = True
    g.check(imm_ok, f"immutability violation in arm {arm}")
    weights = V3.weight_snapshot_full(c, masks)

    post_events = []
    if not runaway:
        branch_seed = 80000 + 100 * seed + 10 * std_k
        V3.reset_branch_rng(dev, branch_seed)
        t_tail, ch_tail = V3.step_quiet_keep_tail(dev, pz["wash_s"], pz["chunk_ms"], g, st, "rest_frozen")
        ev_state["T"], ev_state["CH"] = t_tail.copy(), ch_tail.copy()
        for pi in range(pz["post_n"]):
            if clv.stop_requested():
                raise clv.Stopped(f"{st} post {pi}/{pz['post_n']}")
            k_i = pi % 2
            dv, cv, av, _ = run_ev(k_i, pz["post_isi_ms"])
            cd, c7, zd, z7 = score_ev(dv, av, k_i)
            post_events.append({
                "i": pi,
                "k": k_i,
                "is_dev": int(k_i != std_k),
                "chip_z_dec": cd,
                "chip_z_all7": c7,
                "org_z_dec": zd,
                "org_z_all7": z7,
                "raw_dec": [round(float(x), 3) for x in dv],
                "raw_cross": [round(float(x), 3) for x in cv],
                "raw_all7": [round(float(x), 3) for x in av],
            })
    g.check(dev.pulses_dropped == dropped0, f"{dev.pulses_dropped - dropped0} pulses dropped")

    res = {
        "kind": "v3_exp2_ablation",
        "arm": arm,
        "std_k": std_k,
        "seed": seed,
        "stem": st,
        "provenance": prov,
        "valid_wells": valid_w,
        "runaway": runaway,
        "rate_ratio_end": round(rr_list[-1], 4) if rr_list else 1.0,
        "rate_ratio_max": round(max(rr_list), 4) if rr_list else 1.0,
        "immutability_ok": imm_ok,
        "weights": weights,
        "online_events": on_events,
        "post_events": post_events,
        "wall_s": round(time.time() - t0, 1),
    }
    clv.write_json(path, res)
    g.beat(1, 1, force=True, wall_s=res["wall_s"])
    on_gpu = c.device.type == "cuda"
    del dev, c
    if on_gpu:
        torch.cuda.empty_cache()
    return res


def _safe_exp2(job):
    try:
        return eval_exp2_job(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def _arm_chip_stats(r0: dict, r1: dict) -> dict:
    out = {k: [] for k in (
        "on_auc_a7", "on_auc_dec", "full_auc_a7", "po_auc_a7", "po_auc_dec",
        "on_delta_raw_all7", "po_delta_raw_all7", "po_delta_raw_dec",
        "po_own_dec", "po_cross_dec", "rate_ratio_end", "rate_ratio_max",
    )}
    for r in (r0, r1):
        vw = r.get("valid_wells") or []
        oe_all = r["online_events"]
        oe_late = oe_all[len(oe_all) // 2 :]
        pe = r["post_events"]
        out["rate_ratio_end"].append(float(r.get("rate_ratio_end", 1.0)))
        out["rate_ratio_max"].append(float(r.get("rate_ratio_max", 1.0)))
        if oe_late:
            y = np.array([e["is_dev"] for e in oe_late], float)
            out["on_auc_a7"].append(V3.safe_auc(np.array([e["chip_z_all7"] for e in oe_late], float), y))
            out["on_auc_dec"].append(V3.safe_auc(np.array([e["chip_z_dec"] for e in oe_late], float), y))
            r7 = np.array([np.mean([e["raw_all7"][w] for w in vw]) for e in oe_late], float) if vw else np.zeros(len(oe_late))
            out["on_delta_raw_all7"].append(float(r7[y > 0.5].mean() - r7[y <= 0.5].mean()) if (y > 0.5).any() and (y <= 0.5).any() else 0.0)
        if oe_all:
            ya = np.array([e["is_dev"] for e in oe_all], float)
            out["full_auc_a7"].append(V3.safe_auc(np.array([e["chip_z_all7"] for e in oe_all], float), ya))
        pm = E1._probe_metrics(pe, vw)
        out["po_auc_a7"].append(pm["auc_all7"])
        out["po_auc_dec"].append(pm["auc_dec"])
        out["po_delta_raw_all7"].append(pm["delta_raw_all7"])
        out["po_delta_raw_dec"].append(pm["delta_raw_dec"])
        out["po_own_dec"].append(pm["own_dec"])
        out["po_cross_dec"].append(pm["cross_dec"])
    return {k: (float(np.mean(v)) if v else 0.0) for k, v in out.items()}


def score_exp2(rows: dict, seeds: tuple[int, ...]) -> dict:
    if any(rows.get((arm, sk, sd)) is None for arm in ARMS for sk in (0, 1) for sd in seeds):
        return {"tested": False}
    valid_seeds = tuple(sd for sd in seeds if len(rows[("full", 0, sd)].get("valid_wells") or []) > 0)
    excluded = [sd for sd in seeds if sd not in valid_seeds]
    use_seeds = valid_seeds if valid_seeds else seeds

    by_arm_chip = {arm: [_arm_chip_stats(rows[(arm, 0, sd)], rows[(arm, 1, sd)]) for sd in use_seeds] for arm in ARMS}
    agg = {}
    for arm in ARMS:
        ms = by_arm_chip[arm]
        ws = [rows[(arm, sk, sd)]["weights"] for sk in (0, 1) for sd in use_seeds]
        rws = sum(int(bool(rows[(arm, sk, sd)].get("runaway"))) for sk in (0, 1) for sd in seeds)
        imm = all(bool(rows[(arm, sk, sd)].get("immutability_ok")) for sk in (0, 1) for sd in seeds)
        agg[arm] = {
            k: round(float(np.mean([x[k] for x in ms])), 4)
            for k in ms[0].keys()
        } | {
            "runaways": rws,
            "immutability_all_ok": imm,
            "per_chip_on_auc_a7": [round(x["on_auc_a7"], 4) for x in ms],
            "per_chip_po_delta_raw_all7": [round(x["po_delta_raw_all7"], 4) for x in ms],
            "weights": {
                k: round(float(np.mean([w[k] for w in ws])), 4)
                for k in ("ee_ratio", "ee_gt10", "ei_ratio", "ei_gt10", "ie_ratio", "ie_gt10", "ie_cap", "ii_gt10")
            } | {"ie_p99_max": round(float(max(w["ie_p99"] for w in ws)), 2)},
        }

    def vec(arm: str, metric: str) -> np.ndarray:
        return np.array([x[metric] for x in by_arm_chip[arm]], float)

    def make_families(metric: str) -> dict:
        conf_raw = {
            "stdp_main": V3.paired_stats_2s(0.5 * (vec("full", metric) + vec("stdp_only", metric))
                                            - 0.5 * (vec("scaling_only", metric) + vec("frozen", metric))),
            "scaling_main": V3.paired_stats_2s(0.5 * (vec("full", metric) + vec("scaling_only", metric))
                                               - 0.5 * (vec("stdp_only", metric) + vec("frozen", metric))),
            "interaction_2x2": V3.paired_stats_2s((vec("full", metric) - vec("scaling_only", metric))
                                                  - (vec("stdp_only", metric) - vec("frozen", metric))),
            "full_vs_conv_stdp": V3.paired_stats_2s(vec("full", metric) - vec("conv_stdp", metric)),
        }
        conf_holm = V3.holm_adjust({k: v["p_2s"] for k, v in conf_raw.items()})
        for k in conf_raw:
            conf_raw[k]["p_holm"] = conf_holm[k]

        syn_raw = {
            "ee_only_vs_scaling": V3.paired_stats_2s(vec("ee_only", metric) - vec("scaling_only", metric)),
            "ei_only_vs_scaling": V3.paired_stats_2s(vec("ei_only", metric) - vec("scaling_only", metric)),
            "ee_only_vs_ei_only": V3.paired_stats_2s(vec("ee_only", metric) - vec("ei_only", metric)),
            "full_vs_ee_only": V3.paired_stats_2s(vec("full", metric) - vec("ee_only", metric)),
        }
        syn_holm = V3.holm_adjust({k: v["p_2s"] for k, v in syn_raw.items()})
        for k in syn_raw:
            syn_raw[k]["p_holm"] = syn_holm[k]

        simple_raw = {
            "stdp_only_vs_frozen": V3.paired_stats_2s(vec("stdp_only", metric) - vec("frozen", metric)),
            "scaling_only_vs_frozen": V3.paired_stats_2s(vec("scaling_only", metric) - vec("frozen", metric)),
        }
        simple_holm = V3.holm_adjust({k: v["p_2s"] for k, v in simple_raw.items()})
        for k in simple_raw:
            simple_raw[k]["p_holm"] = simple_holm[k]
        return {"confirmatory_4": conf_raw, "synaptic_class": syn_raw, "simple_effects_2x2": simple_raw}

    all_rows = [rows[(arm, sk, sd)] for arm in ARMS for sk in (0, 1) for sd in seeds]
    return {
        "tested": True,
        "primary_metric": "on_auc_a7",
        "n_chips_used": len(use_seeds),
        "valid_seeds": list(use_seeds),
        "excluded_zero_quad_chips": excluded,
        "all_immutability_ok": all(agg[arm]["immutability_all_ok"] for arm in ARMS),
        "provenance_check": V3.check_provenance(all_rows),
        "by_arm": agg,
        "contrasts": {
            "on_auc_a7": make_families("on_auc_a7"),
            "full_auc_a7": make_families("full_auc_a7"),
            "po_delta_raw_all7": make_families("po_delta_raw_all7"),
            "po_auc_a7": make_families("po_auc_a7"),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/v3_suite/exp2_ablation")
    ap.add_argument("--map-dir", default="outputs/v3_suite/maps")
    ap.add_argument("--exp1-dir", default="outputs/v3_suite/exp1_transplant")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    import faulthandler

    faulthandler.register(signal.SIGUSR1)
    torch.set_num_threads(4)
    out = Path(a.out) / "smoke" if a.smoke else Path(a.out)
    map_dir = (out / "maps") if a.smoke else Path(a.map_dir)
    exp1_dir = (Path(a.exp1_dir) / "smoke") if a.smoke else Path(a.exp1_dir)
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

    def load_row(arm: str, sk: int, sd: int):
        if arm == "full" and exp1_dir.exists():
            reused = _full_from_exp1(exp1_dir, sd, sk, pz, model)
            if reused is not None:
                return reused
        p = out / "jobs" / f"{stem_exp2(arm, sk, sd, pz, model)}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def save_now():
        rows = {(arm, sk, sd): load_row(arm, sk, sd) for arm in ARMS for sk in (0, 1) for sd in seeds}
        all_rows = [r for r in rows.values() if r is not None]
        res = score_exp2(rows, seeds)
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        summary = {
            "rule": RULE,
            "arm": V3.ARM_NAME,
            "params": V3.ARM_PARAMS,
            "plast_arms": PLAST_ARMS,
            "seeds": list(seeds),
            "proto": {"map": pz_map, "exp2": pz},
            "gpu_h": gpu_h,
            "used_h": uh,
            "result": res,
        }
        clv.write_json(out / "exp2_ablation.json", summary)
        return summary

    if not a.score_only:
        mjobs = [(sd, pz_map, model, str(map_dir)) for sd in seeds if not V3.map_ready_v3(map_dir, sd, pz_map, model)]
        run_and_budget(V3.safe_map_v3, mjobs)
        todo = [
            (arm, sk, sd, pz, pz_map, model, str(out), str(map_dir), str(exp1_dir))
            for sd in seeds for arm in ARMS for sk in (0, 1)
            if load_row(arm, sk, sd) is None
        ]
        if a.workers > 1 and len(todo) > 1:
            for i in range(0, len(todo), a.workers):
                if not a.smoke and used_h >= BUDGET_H:
                    break
                run_and_budget(_safe_exp2, todo[i : i + a.workers])
                save_now()
        else:
            for j in todo:
                if not a.smoke and used_h >= BUDGET_H:
                    break
                run_and_budget(_safe_exp2, [j])
                save_now()

    summary = save_now()
    ba = (summary["result"].get("by_arm") or {})
    print(json.dumps({
        "tested": summary["result"].get("tested"),
        "all_immutability_ok": summary["result"].get("all_immutability_ok"),
        "gpu_h": summary["gpu_h"],
        "on_auc_a7": {k: (ba.get(k) or {}).get("on_auc_a7") for k in ARMS},
        "po_delta_raw_all7": {k: (ba.get(k) or {}).get("po_delta_raw_all7") for k in ARMS},
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()
