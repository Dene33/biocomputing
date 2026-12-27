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
import tier2_v2 as T2
import v3_common as V3

from biocompute.runguard import Guard, job_key

BUDGET_H = 14.0
CONDITIONS = ("A", "A_active", "B", "C", "D", "E")
PROTO = dict(
    warm_s=30.0,
    cal_n=20,
    cal_isi_ms=2000.0,
    n_oddball=300,
    ratio=6,
    isi_ms=1000.0,
    delays_s=(30, 60, 300),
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
    delays_s=(2, 4, 8),
    post_n=8,
    post_isi_ms=600.0,
    pulse_gap_ms=10.0,
    charge_pc=400.0,
    chunk_ms=500.0,
    clip_z=3.0,
    sd_floor=0.5,
)
RULE = dict(
    twin="Frozen Digital Twin v2.0 (b2_a6_mid + rev_mir_05, zero retuning) on n=12 fresh chips (seeds 18-29)",
    registration="Specified in advance via local git commit before GPU launch (no git push / no external timestamp)",
    task="Causal synaptic memory transplantation: train 300-event 5:1 oddball (both polarities), disable plasticity "
         "immediately before rest (except A_active which retains natural active plasticity during rest and freezes at "
         "probe onset), and evaluate 6 conditions (A, A_active, B, C, D, E) across independent 30/60/300 s checkpoint "
         "branches with 40 balanced frozen probes and matched initial branch RNG seeds",
    primary="Single primary outcome & time point: chip-averaged baseline-subtracted rare-minus-frequent spike count "
            "across 7 non-stimulated electrodes (delta_raw_all7) at 60 s. Joint intersection-union causal memory claim "
            "requires 0 runaways AND all of: (1) sufficiency B-D > 0, (2) necessity A-C > 0, (3) opposite-polarity "
            "reversal E-C < 0 and E < 0 (all two-sided paired t-test p < 0.05; Wilcoxon & exact sign-flip reported)",
    secondary="Natural active-rest retention (A_active vs D and A_active-A), transplant fidelity (B-A), dynamical decay "
              "(C-D), plus 30 s and 300 s time points, ROC-AUC (all7 & dec), and decoder-electrode delta_raw_dec",
    cap_h=BUDGET_H,
)


def stem_exp1(seed: int, pz: dict, model: dict) -> str:
    return job_key(f"v3_exp1_s{seed}", {
        "params": V3.ARM_PARAMS,
        "plast": V3.PLAST_BASE,
        "seed": seed,
        "proto": pz,
        "model": model,
    })


def eval_exp1_chip(job: tuple) -> dict:
    seed, pz, pz_map, model, out, map_dir = job
    st = stem_exp1(seed, pz, model)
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
    g = Guard(f"exp1:s{seed}", Path(out) / "heartbeat")
    dev, masks = V3.build_dev_v3(V3.ARM_PARAMS, seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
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

    s_pre = V3.save_full_checkpoint(dev)
    tail_pre = (ev_state["T"].copy(), ev_state["CH"].copy())
    w_pre = c.w.cpu().clone()

    s_post_active, s_post_frozen, w_post, tail_post = {}, {}, {}, {}
    online_events, weights_train, runaways = {}, {}, {}
    rate_ratios_end, rate_ratios_max = {}, {}
    rest_mean = max(float(np.mean(rest_hz)), 0.1)

    for std_k in (0, 1):
        c.plasticity = None
        V3.load_full_checkpoint(dev, s_pre)
        ev_state["T"], ev_state["CH"] = tail_pre[0].copy(), tail_pre[1].copy()
        c.plasticity = V3.make_v3_rules(V3.PLAST_BASE, c, targets.to(c.device))
        seq = T2.oddball_seq(pz["n_oddball"], pz["ratio"], std_k, seed)
        evs, recent, rr_list = [], [], []
        rw = False
        for i, k in enumerate(seq):
            if clv.stop_requested():
                raise clv.Stopped(f"{st} oddball std{std_k} {i}/{len(seq)}")
            k_i = int(k)
            dv, cv, av, n_sp = run_ev(k_i, pz["isi_ms"])
            cd, c7, zd, z7 = score_ev(dv, av, k_i)
            evs.append({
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
                    rw = True
                    break
            if g.due():
                g.check(bool(torch.isfinite(c.v).all() and torch.isfinite(c.w).all()), "culture state has NaN/Inf")
                g.check(bool((c.w >= 0).all()), "negative weights")
                g.beat(i, len(seq), phase=f"train_std{std_k}")
        online_events[str(std_k)] = evs
        weights_train[str(std_k)] = V3.weight_snapshot_full(c, masks)
        runaways[str(std_k)] = rw
        rate_ratios_end[str(std_k)] = round(rr_list[-1], 4) if rr_list else 1.0
        rate_ratios_max[str(std_k)] = round(max(rr_list), 4) if rr_list else 1.0
        s_post_active[std_k] = V3.save_full_checkpoint(dev)
        w_post[std_k] = c.w.cpu().clone()
        tail_post[std_k] = (ev_state["T"].copy(), ev_state["CH"].copy())
        c.plasticity = None
        s_post_frozen[std_k] = V3.save_full_checkpoint(dev)

    delays = tuple(int(d) for d in pz["delays_s"])
    branches = {cond: {} for cond in CONDITIONS}
    active_rest_weights = {}

    if not any(runaways.values()):
        for std_k in (0, 1):
            branch_seed = 80000 + 100 * seed + 10 * std_k
            for cond in CONDITIONS:
                c.plasticity = None
                if cond == "A":
                    V3.load_full_checkpoint(dev, s_post_frozen[std_k])
                    plast_obj = None
                elif cond == "A_active":
                    plast_obj = V3.make_v3_rules(V3.PLAST_BASE, c, targets.to(c.device))
                    V3.load_full_checkpoint(dev, s_post_active[std_k], plast_obj=plast_obj)
                elif cond == "B":
                    V3.load_full_checkpoint(dev, s_pre)
                    c.w.copy_(w_post[std_k].to(c.device))
                    plast_obj = None
                elif cond == "C":
                    V3.load_full_checkpoint(dev, s_post_frozen[std_k])
                    c.w.copy_(w_pre.to(c.device))
                    plast_obj = None
                elif cond == "D":
                    V3.load_full_checkpoint(dev, s_pre)
                    plast_obj = None
                else:
                    V3.load_full_checkpoint(dev, s_post_frozen[std_k])
                    c.w.copy_(w_post[1 - std_k].to(c.device))
                    plast_obj = None
                V3.reset_branch_rng(dev, branch_seed)
                branches[cond][str(std_k)] = {}
                if cond == "A_active":
                    active_rest_weights[str(std_k)] = {}
                elapsed = 0
                for idx_d, d_s in enumerate(delays):
                    step_s = d_s - elapsed
                    t_tail, ch_tail = V3.step_quiet_keep_tail(
                        dev, float(step_s), pz["chunk_ms"], g, st, f"{cond}_std{std_k}_r{d_s}"
                    )
                    elapsed = d_s
                    has_more = idx_d + 1 < len(delays)
                    ckpt_d = V3.save_full_checkpoint(dev) if has_more else None
                    if cond == "A_active":
                        active_rest_weights[str(std_k)][str(d_s)] = V3.weight_snapshot_full(c, masks)
                    c.plasticity = None
                    ev_state["T"], ev_state["CH"] = t_tail.copy(), ch_tail.copy()
                    pevs = []
                    for pi in range(pz["post_n"]):
                        if clv.stop_requested():
                            raise clv.Stopped(f"{st} {cond} std{std_k} d{d_s} p{pi}")
                        k_i = pi % 2
                        dv, cv, av, _ = run_ev(k_i, pz["post_isi_ms"])
                        cd, c7, zd, z7 = score_ev(dv, av, k_i)
                        pevs.append({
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
                    branches[cond][str(std_k)][str(d_s)] = pevs
                    if has_more:
                        V3.load_full_checkpoint(dev, ckpt_d, plast_obj=plast_obj)

    g.check(dev.pulses_dropped == dropped0, f"{dev.pulses_dropped - dropped0} pulses dropped")
    res = {
        "kind": "v3_exp1_transplant",
        "seed": seed,
        "stem": st,
        "provenance": prov,
        "valid_wells": valid_w,
        "runaway": bool(any(runaways.values())),
        "runaways_by_pol": runaways,
        "rate_ratios_end": rate_ratios_end,
        "rate_ratios_max": rate_ratios_max,
        "weights_train": weights_train,
        "active_rest_weights": active_rest_weights,
        "online_events": online_events,
        "branches": branches,
        "wall_s": round(time.time() - t0, 1),
    }
    clv.write_json(path, res)
    g.beat(1, 1, force=True, wall_s=res["wall_s"])
    on_gpu = c.device.type == "cuda"
    del dev, c
    if on_gpu:
        torch.cuda.empty_cache()
    return res


def _safe_exp1(job):
    try:
        return eval_exp1_chip(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def _probe_metrics(evs: list[dict], valid_w: list[int]) -> dict:
    if not evs or not valid_w:
        return {"delta_raw_all7": 0.0, "delta_raw_dec": 0.0, "freq_all7": 0.0, "rare_all7": 0.0,
                "auc_all7": 0.5, "auc_dec": 0.5, "own_dec": 0.0, "cross_dec": 0.0}
    y = np.array([e["is_dev"] for e in evs], float)
    sc7 = np.array([e["chip_z_all7"] for e in evs], float)
    scd = np.array([e["chip_z_dec"] for e in evs], float)
    r7 = np.array([np.mean([e["raw_all7"][w] for w in valid_w]) for e in evs], float)
    rd = np.array([np.mean([e["raw_dec"][w] for w in valid_w]) for e in evs], float)
    rc = np.array([np.mean([e["raw_cross"][w] for w in valid_w]) for e in evs], float)
    m_r, m_f = y > 0.5, y <= 0.5
    freq7 = float(r7[m_f].mean()) if m_f.any() else 0.0
    rare7 = float(r7[m_r].mean()) if m_r.any() else 0.0
    freqd = float(rd[m_f].mean()) if m_f.any() else 0.0
    rared = float(rd[m_r].mean()) if m_r.any() else 0.0
    return {
        "delta_raw_all7": rare7 - freq7,
        "delta_raw_dec": rared - freqd,
        "freq_all7": freq7,
        "rare_all7": rare7,
        "auc_all7": V3.safe_auc(sc7, y),
        "auc_dec": V3.safe_auc(scd, y),
        "own_dec": float(rd.mean()),
        "cross_dec": float(rc.mean()),
    }


def score_exp1(rows: dict, seeds: tuple[int, ...], delays: tuple[int, ...]) -> dict:
    if any(rows.get(sd) is None for sd in seeds):
        return {"tested": False, "causal_memory_pass": False}
    valid_seeds = tuple(sd for sd in seeds if len(rows[sd].get("valid_wells") or []) > 0)
    excluded = [sd for sd in seeds if sd not in valid_seeds]
    runaways = sum(int(bool(rows[sd].get("runaway"))) for sd in seeds)
    use_seeds = valid_seeds if valid_seeds else seeds

    per_chip = {str(d): {cond: {} for cond in CONDITIONS} for d in delays}
    for d in delays:
        dk = str(d)
        for cond in CONDITIONS:
            for sd in use_seeds:
                r = rows[sd]
                vw = r["valid_wells"]
                m0 = _probe_metrics(r["branches"][cond]["0"][dk], vw)
                m1 = _probe_metrics(r["branches"][cond]["1"][dk], vw)
                per_chip[dk][cond][sd] = {k: 0.5 * (m0[k] + m1[k]) for k in m0}

    metrics = ("delta_raw_all7", "delta_raw_dec", "auc_all7", "auc_dec", "freq_all7", "rare_all7", "own_dec", "cross_dec")
    by_delay = {}
    for d in delays:
        dk = str(d)
        summary_c = {}
        for cond in CONDITIONS:
            summary_c[cond] = {
                m: round(float(np.mean([per_chip[dk][cond][sd][m] for sd in use_seeds])), 4) for m in metrics
            } | {
                "per_chip_delta_raw_all7": [round(per_chip[dk][cond][sd]["delta_raw_all7"], 4) for sd in use_seeds],
                "per_chip_auc_all7": [round(per_chip[dk][cond][sd]["auc_all7"], 4) for sd in use_seeds],
            }

        def vec(cond: str, m: str) -> np.ndarray:
            return np.array([per_chip[dk][cond][sd][m] for sd in use_seeds], float)

        contrasts = {}
        for m in ("delta_raw_all7", "delta_raw_dec", "auc_all7", "auc_dec"):
            contrasts[m] = {
                "B_vs_D_sufficiency": V3.paired_stats_2s(vec("B", m) - vec("D", m)),
                "A_vs_C_necessity": V3.paired_stats_2s(vec("A", m) - vec("C", m)),
                "E_vs_C_reversal": V3.paired_stats_2s(vec("E", m) - vec("C", m)),
                "E_vs_zero": V3.paired_stats_2s(vec("E", m) - (0.5 if "auc" in m else 0.0)),
                "E_vs_D": V3.paired_stats_2s(vec("E", m) - vec("D", m)),
                "B_vs_A_fidelity": V3.paired_stats_2s(vec("B", m) - vec("A", m)),
                "C_vs_D_dynamics": V3.paired_stats_2s(vec("C", m) - vec("D", m)),
                "A_active_vs_D_natural": V3.paired_stats_2s(vec("A_active", m) - vec("D", m)),
                "A_active_vs_A_forgetting": V3.paired_stats_2s(vec("A_active", m) - vec("A", m)),
            }
        by_delay[dk] = {"by_cond": summary_c, "contrasts": contrasts}

    p_d = str(delays[1]) if len(delays) >= 2 else str(delays[0])
    pc = by_delay[p_d]["contrasts"]["delta_raw_all7"]
    suff_ok = bool(pc["B_vs_D_sufficiency"]["diff"] > 0 and pc["B_vs_D_sufficiency"]["p_2s"] < 0.05)
    nec_ok = bool(pc["A_vs_C_necessity"]["diff"] > 0 and pc["A_vs_C_necessity"]["p_2s"] < 0.05)
    rev_ok = bool(
        pc["E_vs_C_reversal"]["diff"] < 0 and pc["E_vs_C_reversal"]["p_2s"] < 0.05
        and pc["E_vs_zero"]["diff"] < 0 and pc["E_vs_zero"]["p_2s"] < 0.05
    )
    natural_ok = bool(pc["A_active_vs_D_natural"]["diff"] > 0 and pc["A_active_vs_D_natural"]["p_2s"] < 0.05)
    causal_pass = bool(runaways == 0 and len(use_seeds) >= 2 and suff_ok and nec_ok and rev_ok)
    return {
        "tested": True,
        "primary_delay_s": int(p_d),
        "primary_metric": "delta_raw_all7",
        "causal_memory_pass": causal_pass,
        "components": {
            "zero_runaways": runaways == 0,
            "sufficiency_B_gt_D": suff_ok,
            "necessity_A_gt_C": nec_ok,
            "reversal_E_lt_C_and_0": rev_ok,
            "natural_active_rest_gt_D": natural_ok,
        },
        "runaways": runaways,
        "n_chips_used": len(use_seeds),
        "valid_seeds": list(use_seeds),
        "excluded_zero_quad_chips": excluded,
        "provenance_check": V3.check_provenance([rows[sd] for sd in seeds]),
        "by_delay": by_delay,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/v3_suite/exp1_transplant")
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

    def load_row(sd: int):
        p = out / "jobs" / f"{stem_exp1(sd, pz, model)}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def save_now():
        rows = {sd: load_row(sd) for sd in seeds}
        all_rows = [r for r in rows.values() if r is not None]
        res = score_exp1(rows, seeds, tuple(pz["delays_s"]))
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        summary = {
            "rule": RULE,
            "arm": V3.ARM_NAME,
            "params": V3.ARM_PARAMS,
            "plast": V3.PLAST_BASE,
            "seeds": list(seeds),
            "proto": {"map": pz_map, "exp1": pz},
            "gpu_h": gpu_h,
            "used_h": uh,
            "result": res,
            "causal_memory_pass": bool(res.get("causal_memory_pass")),
        }
        clv.write_json(out / "exp1_transplant.json", summary)
        return summary

    if not a.score_only:
        mjobs = [(sd, pz_map, model, str(map_dir)) for sd in seeds if not V3.map_ready_v3(map_dir, sd, pz_map, model)]
        run_and_budget(V3.safe_map_v3, mjobs)
        todo = [(sd, pz, pz_map, model, str(out), str(map_dir)) for sd in seeds if load_row(sd) is None]
        if a.workers > 1 and len(todo) > 1:
            for i in range(0, len(todo), a.workers):
                if not a.smoke and used_h >= BUDGET_H:
                    break
                run_and_budget(_safe_exp1, todo[i : i + a.workers])
                save_now()
        else:
            for j in todo:
                if not a.smoke and used_h >= BUDGET_H:
                    break
                run_and_budget(_safe_exp1, [j])
                save_now()

    summary = save_now()
    r = summary["result"]
    pd_s = str(r.get("primary_delay_s", pz["delays_s"][1]))
    bd = ((r.get("by_delay") or {}).get(pd_s) or {}).get("by_cond") or {}
    print(json.dumps({
        "causal_memory_pass": summary["causal_memory_pass"],
        "components": r.get("components"),
        "gpu_h": summary["gpu_h"],
        "primary_60s_delta_raw_all7": {k: (bd.get(k) or {}).get("delta_raw_all7") for k in CONDITIONS},
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()
