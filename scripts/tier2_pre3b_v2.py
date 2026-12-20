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
import stage1_v2 as S1  # noqa: E402
import stage2b_polish_v2 as S2B  # noqa: E402
import stage2c_holdout_v2 as S2C  # noqa: E402
import tier1_v2 as T1  # noqa: E402
import tier2_v2 as T2  # noqa: E402
import tier2_opt1_v2 as TO1  # noqa: E402

from biocompute.runguard import Guard, job_key  # noqa: E402

BUDGET_H = 3.6
ARM_NAME = "b2_a6_mid"
ARM_PARAMS = dict(S2B.B2_BASE)
SEEDS = (0, 1)
PLAST_PRE3B = {
    "off": {"rule": "off"},
    "rev_mir_05": dict(TO1.PLAST_OPT1["rev_mir_is3"]),
    "rev_mir_08": dict(TO1.PLAST_OPT1["rev_mir_is3"]) | {"stdp_scale": 0.08},
}
PROTO_MAP = dict(T2.PROTO_MAP)
SMOKE_MAP = dict(T2.SMOKE_MAP)
PROTO_STAB = dict(S2C.PROTO_DOUBLET_025HZ)
SMOKE_STAB = dict(S2C.SMOKE_DOUBLET_025HZ)
PROTO_2C = dict(TO1.PROTO_2C_OPT1)
SMOKE_2C = dict(TO1.SMOKE_2C_OPT1)
RULE = dict(
    model="b2_a6_mid (frozen Stage 2C hold-out PASS winner, zero retuning) across seeds 0 and 1 (8 organoids)",
    purpose="Pre-Tier-1 fail-fast gate before spending 4.5 GPU-h on 60-min Step 3B: "
            "(1) measure 10-min doublet_025hz (2x400 pC @ 0.25 Hz) stability AND minute-by-minute wire-strength trajectory "
            "on BOTH rev_mir_05 (stdp_scale=0.05) and rev_mir_08 (stdp_scale=0.08) to verify reversed-STDP causal depression "
            "does not over-depress wires toward <0.50x off over 60 min; "
            "(2) test rev_mir_08 on identical 2C closed-loop reversal (PROTO_2C_OPT1: wrong-wire 2 Hz coaching, probe_reps=1, "
            "warm=60 s, cal=30, wash=60 s) to check whether lifting ee_gt10 (5.9% -> ~9-10%) clears strict 60 s retention >=58% "
            "(rev_cl_pass=True) and selects the unified Step 3B champion",
    gates="stab_pass: 0 runaways, 100% of off_sep-eligible organoids pass rate_vs_off in [0.667,1.50], sep_ok, keep_ok>=0.50x, "
          "no_hot_wire<=2.0x, ee_gt10 in [0.05,0.35], ie_ratio in [0.95,1.35], ie_p99<=2.55, late 3-min |die|<=0.04; "
          "tier1_wire_safe: min(own/off_own)>=0.70 at minute 10 (comfortable 60-min headroom); "
          "cl_pass: unchanged strict 2C reversal gate (online>=0.58 & 60 s retention>=0.58 beating frozen/random/none p<0.05, "
          "B0>0.50 & B1>0.50 online and on retention, none calm, 0 runaways)",
    cap_h=BUDGET_H,
)


def stab_stem_pre3b(p_name: str, p_cfg: dict, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"p3b_d025_{p_name}_s{seed}",
                   {"params": ARM_PARAMS, "plast_name": p_name, "plast": p_cfg, "seed": seed, "proto": pz, "model": model})


def eval_stab_pre3b(job: tuple) -> dict:
    p_name, p_cfg, seed, pz, pz_map, model, out = job
    st = stab_stem_pre3b(p_name, p_cfg, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = S2B.load_map_p(Path(out), ARM_NAME, ARM_PARAMS, seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"p3b_st:{p_name}:s{seed}", Path(out) / "heartbeat")
    dev, wpack = S2B.build_dev_params(ARM_PARAMS, seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    c.plasticity = TO1.make_opt1_rules(p_cfg, c, targets.to(c.device))
    n_slots = int(round(pz["task_s"] * 1000.0 / pz["slot_ms"]))
    slots_per_min = max(1, int(round(pz["minute_s"] * 1000.0 / pz["slot_ms"])))
    amp = pz["charge_pc"] / S1.F.MAX_PC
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
            m_own = [[None if np.isnan(mg[mi, 0, 0]) else round(float(mg[mi, 0, 0]), 3),
                      None if np.isnan(mg[mi, 1, 1]) else round(float(mg[mi, 1, 1]), 3)] for mi in range(mins)]
            rec |= {"own": [round(float(tail[0, 0]), 3), round(float(tail[1, 1]), 3)],
                    "cross": [round(float(abs(tail[0, 1])), 3), round(float(abs(tail[1, 0])), 3)],
                    "minute_own": m_own}
        wells.append(rec)
    res = {"kind": "stab_p3b", "name": ARM_NAME, "plast": p_name, "seed": seed, "stem": st, "runaway": runaway,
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


def _safe_stab_pre3b(job):
    try:
        return eval_stab_pre3b(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def score_stab_pre3b(rows_by_p: dict, active_names: tuple[str, ...], seeds: tuple[int, ...]) -> dict:
    base = S2C.score_stab_rel(rows_by_p, active_names, seeds)
    if not base.get("tested", True) and "off_sep_eligible" not in base:
        return base
    off_rows = [rows_by_p["off"].get(s_) for s_ in seeds]
    for pn in active_names:
        r_out = base.get(pn)
        if not r_out or not r_out.get("tested"):
            continue
        arows = [rows_by_p[pn].get(s_) for s_ in seeds]
        wg = r_out.get("wire_gain_range") or [0.0, 0.0]
        r_out["min_wire_gain"] = wg[0]
        r_out["max_wire_gain"] = wg[1]
        r_out["tier1_wire_safe_070"] = bool(r_out.get("pass") and wg[0] >= 0.70)
        lens = [len(w["minute_own"]) for r in arows for w in r["wells"] if w.get("minute_own")]
        mins = min(lens) if lens else 0
        elig_set = {(x["seed"], x["well"]) for x in r_out.get("wells", []) if x.get("off_sep")}
        m_med, m_min = [], []
        for mi in range(mins):
            rats = []
            for orow, arow in zip(off_rows, arows):
                for ow, aw in zip(orow["wells"], arow["wells"]):
                    if (arow["seed"], aw["well"]) not in elig_set:
                        continue
                    if ow.get("minute_own") and aw.get("minute_own"):
                        for k in (0, 1):
                            ovals = [ow["minute_own"][m][k] for m in range(mins) if ow["minute_own"][m][k] is not None]
                            obase = float(np.mean(ovals)) if ovals else 0.0
                            a_v = aw["minute_own"][mi][k]
                            if a_v is not None and obase > 0.2:
                                rats.append(float(a_v) / obase)
            m_med.append(round(float(np.median(rats)), 3) if rats else None)
            m_min.append(round(float(min(rats)), 3) if rats else None)
        r_out["minute_wire_ratio_median"] = m_med
        r_out["minute_wire_ratio_min"] = m_min
        r_out["ee_traces"] = {f"seed{s_}": [x["ee_ratio"] for x in rows_by_p[pn][s_].get("minute_trace", [])] for s_ in seeds}
        r_out["ee_gt10_traces"] = {f"seed{s_}": [x["ee_gt10"] for x in rows_by_p[pn][s_].get("minute_trace", [])] for s_ in seeds}
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/tier2_pre3b_v2")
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
    pz_stab = dict(SMOKE_STAB) if a.smoke else dict(PROTO_STAB)
    pz_2c = dict(SMOKE_2C) if a.smoke else dict(PROTO_2C)
    seeds = (0,) if a.smoke else SEEDS
    used_h = 0.0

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

    def save_now():
        all_rows = []
        quads_out = {}
        for sd in seeds:
            mr = load_json(S2B.map_stem_p(ARM_NAME, ARM_PARAMS, sd, pz_map, model))
            if mr:
                all_rows.append(mr)
                quads_out[str(sd)] = sum(q is not None for q in mr.get("quads", []))
        rows_stab = {pn: {} for pn in ("off", "rev_mir_05", "rev_mir_08")}
        for pn in ("off", "rev_mir_05", "rev_mir_08"):
            for sd in seeds:
                sr = load_json(stab_stem_pre3b(pn, PLAST_PRE3B[pn], sd, pz_stab, model))
                rows_stab[pn][sd] = sr
                if sr:
                    all_rows.append(sr)
        stab_out = score_stab_pre3b(rows_stab, ("rev_mir_05", "rev_mir_08"), seeds)
        rows_2c = {}
        for pn, mode in (("off", "frozen_coached"), ("rev_mir_08", "coached"),
                         ("rev_mir_08", "random_coached"), ("rev_mir_08", "none")):
            for sd in seeds:
                r = load_json(TO1.stem_2c(pn, PLAST_PRE3B[pn], mode, sd, pz_2c, model))
                rows_2c[(pn, mode, sd)] = r
                if r:
                    all_rows.append(r)
        s2c_08 = TO1.score_2c(rows_2c, "rev_mir_08", seeds)
        s05_ok = bool((stab_out.get("rev_mir_05") or {}).get("pass"))
        s08_ok = bool((stab_out.get("rev_mir_08") or {}).get("pass"))
        w05_safe = bool((stab_out.get("rev_mir_05") or {}).get("tier1_wire_safe_070"))
        w08_safe = bool((stab_out.get("rev_mir_08") or {}).get("tier1_wire_safe_070"))
        cl08_ok = bool(s2c_08.get("pass"))
        champ = ("rev_mir_08" if (cl08_ok and s08_ok and w08_safe) else
                 ("rev_mir_05" if (s05_ok and w05_safe) else ("rev_mir_08" if s08_ok else ("rev_mir_05" if s05_ok else None))))
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        verdict = {
            "arm": ARM_NAME,
            "stab_05_pass": s05_ok, "stab_08_pass": s08_ok,
            "wire_safe_05": w05_safe, "wire_safe_08": w08_safe,
            "cl_08_pass": cl08_ok, "recommended_step3b_champion": champ,
        }
        summary = {
            "rule": RULE, "arm": ARM_NAME, "params": ARM_PARAMS, "plast": PLAST_PRE3B, "seeds": list(seeds),
            "proto": {"map": pz_map, "stab_d025": pz_stab, "2c": pz_2c},
            "gpu_h": gpu_h, "used_h": uh, "quads": quads_out,
            "stability_d025": stab_out, "test_2c_rev08": s2c_08,
            "verdict": verdict,
        }
        (out / "tier2_pre3b.json").write_text(json.dumps(summary, indent=1))
        return summary

    def seed_from_opt1(stem: str, exts: tuple[str, ...]) -> bool:
        if a.smoke or a.score_only:
            return False
        src_dir = Path("outputs/tier2_opt1_v2/jobs")
        dst_dir = out / "jobs"
        if all((dst_dir / f"{stem}{e}").exists() for e in exts):
            return True
        if all((src_dir / f"{stem}{e}").exists() for e in exts):
            dst_dir.mkdir(parents=True, exist_ok=True)
            for e in exts:
                shutil.copy2(src_dir / f"{stem}{e}", dst_dir / f"{stem}{e}")
            return True
        return False

    if not a.score_only:
        map_jobs = []
        for sd in seeds:
            ms = S2B.map_stem_p(ARM_NAME, ARM_PARAMS, sd, pz_map, model)
            if not seed_from_opt1(ms, (".json", ".rest_raw.npy")):
                map_jobs.append((ARM_NAME, ARM_PARAMS, sd, pz_map, model, str(out)))
        run_and_budget(S2B._safe_map_p, map_jobs)
        save_now()
        for pn in ("off", "rev_mir_05", "rev_mir_08"):
            if not a.smoke and used_h >= BUDGET_H:
                break
            run_and_budget(_safe_stab_pre3b, [(pn, PLAST_PRE3B[pn], sd, pz_stab, pz_map, model, str(out)) for sd in seeds])
            save_now()
        jobs_2c = [(pn, PLAST_PRE3B[pn], mode, sd, pz_2c, pz_map, model, str(out))
                   for pn, mode in (("off", "frozen_coached"), ("rev_mir_08", "coached"),
                                    ("rev_mir_08", "random_coached"), ("rev_mir_08", "none"))
                   for sd in seeds]
        for j in jobs_2c:
            if not a.smoke and used_h >= BUDGET_H:
                break
            pn, p_cfg, mode, sd = j[0], j[1], j[2], j[3]
            if pn == "off" and seed_from_opt1(TO1.stem_2c(pn, p_cfg, mode, sd, pz_2c, model), (".json",)):
                save_now()
                continue
            run_and_budget(TO1._safe_2c, [j])
            save_now()

    summary = save_now()
    print(json.dumps({"gpu_h": summary["gpu_h"], "verdict": summary["verdict"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
