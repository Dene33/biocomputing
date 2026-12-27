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

BUDGET_H = 48.0
MODES = ("coached", "yoked_replay", "yoked_frozen", "yoked_random", "uncoached")
PROTO = dict(
    warm_s=60.0,
    cal_n=30,
    cal_isi_ms=2000.0,
    n_blocks=3,
    block_trials=30,
    eval_last=15,
    probe_reps=1,
    probe_isi_ms=200.0,
    trial_s=24.0,
    fb_reps=15,
    fb_isi_ms=500.0,
    wash_s=60.0,
    ret_n=20,
    ret_isi_ms=2000.0,
    pulse_gap_ms=10.0,
    charge_pc=400.0,
    chunk_ms=1000.0,
    clip_z=3.0,
    scale_floor=1.0,
)
SMOKE = dict(
    warm_s=1.0,
    cal_n=4,
    cal_isi_ms=600.0,
    n_blocks=3,
    block_trials=6,
    eval_last=4,
    probe_reps=1,
    probe_isi_ms=200.0,
    trial_s=2.4,
    fb_reps=2,
    fb_isi_ms=500.0,
    wash_s=2.0,
    ret_n=4,
    ret_isi_ms=600.0,
    pulse_gap_ms=10.0,
    charge_pc=400.0,
    chunk_ms=500.0,
    clip_z=3.0,
    scale_floor=1.0,
)
RULE = dict(
    twin="Frozen Digital Twin v2.0 (b2_a6_mid + rev_mir_05, zero retuning) on n=12 fresh chips (seeds 18-29)",
    registration="Specified in advance via local git commit before GPU launch (no git push / no external timestamp)",
    task="Robot-independent 2-choice multi-reversal learning (3 blocks x 30 trials: even 0->1->0, odd 1->0->1; fixed "
         "24.0 s duration on every trial; 5 arms: coached, yoked_replay [plasticity ON, donor exact feedback times & "
         "wires with independent noise RNG], yoked_frozen [plasticity OFF, donor exact times & wires], yoked_random "
         "[plasticity ON, donor exact times on random wire], uncoached [plasticity ON, 0 feedback]). Full device + "
         "plasticity + choice RNG state saved before each block's strictly frozen 60 s rest + 20 retention probes.",
    primary="Single primary outcome: late-block binary choice accuracy pooled across the two reversal blocks "
            "(Blocks 1 + 2, last 15 trials each). Holm-adjusted confirmatory contrasts for feedback-driven reversal "
            "(coached vs yoked_frozen, yoked_random, uncoached), plus explicit closed-loop contingency test "
            "(coached vs yoked_replay).",
    secondary="Block 0 acquisition, Block 1 & Block 2 separate accuracy & early-to-late directional recovery, 60 s "
              "frozen retention accuracy & continuous neural z_shift, and exact feedback-count equality.",
    cap_h=BUDGET_H,
)


def block_targets(seed: int, n_blocks: int) -> tuple[int, ...]:
    start = 0 if (seed % 2 == 0) else 1
    return tuple((start + b) % 2 for b in range(n_blocks))


def stem_exp5(mode: str, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"v3_exp5_{mode}_s{seed}", {
        "params": V3.ARM_PARAMS,
        "plast": {"rule": "off"} if mode == "yoked_frozen" else V3.PLAST_BASE,
        "mode": mode,
        "seed": seed,
        "proto": pz,
        "model": model,
    })


def _deliver_fb_train(dev, quads: list, wire_k: int, reps: int, isi_ms: float, gap_ms: float, amp: float) -> None:
    chs = [8 * w + q["enc"][wire_k] for w, q in enumerate(quads) if q is not None]
    dec = [8 * w + q["dec"][wire_k] for w, q in enumerate(quads) if q is not None]
    for _ in range(reps):
        if chs:
            T2.deliver_pulses(dev, chs + dec, [0.0] * len(chs) + [gap_ms] * len(dec), [amp] * (len(chs) + len(dec)))
        dev.step(isi_ms)


def eval_exp5_job(job: tuple) -> dict:
    mode, seed, pz, pz_map, model, out, map_dir, donor_path = job
    st = stem_exp5(mode, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    prov = V3.runtime_provenance()
    if path.exists():
        ex = json.loads(path.read_text())
        V3.assert_provenance_match(ex, prov, path)
        return ex
    donor = json.loads(Path(donor_path).read_text()) if donor_path else None
    mp, targets = V3.load_map_v3(Path(map_dir), seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    valid_w = [w for w, q in enumerate(quads) if q is not None]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"exp5:{mode}:s{seed}", Path(out) / "heartbeat")
    dev, masks = V3.build_dev_v3(V3.ARM_PARAMS, seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    if mode == "yoked_replay":
        V3.reset_branch_rng(dev, 50000 + seed)
    rng_choice = np.random.default_rng((59000 if mode == "yoked_replay" else 9000) + seed)
    rng_yoke = np.random.default_rng(79000 + seed)
    amp = pz["charge_pc"] / S1.F.MAX_PC
    dropped0 = dev.pulses_dropped

    cal_diffs = np.zeros((pz["cal_n"], 4), float)
    probe_dur = pz["probe_reps"] * pz["probe_isi_ms"]
    cal_gap = max(100.0, pz["cal_isi_ms"] - probe_dur)
    for i in range(pz["cal_n"]):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} cal {i}/{pz['cal_n']}")
        a_v, b_v = T2.dual_probe_trial(dev, quads, pz["probe_reps"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp)
        cal_diffs[i] = a_v - b_v
        dev.step(cal_gap)
    bias = np.median(cal_diffs, axis=0)
    mad = np.median(np.abs(cal_diffs - bias), axis=0)
    scale = np.maximum(1.4826 * mad, float(pz["scale_floor"]))
    clip_z = float(pz["clip_z"])

    def decide(a_v: np.ndarray, b_v: np.ndarray) -> tuple[int, float, list[int], list[float]]:
        raw = (a_v - b_v) - bias
        z = np.clip(raw / scale, -clip_z, clip_z)
        org_ch = [0 if raw[w] > 0 else (1 if raw[w] < 0 else int(rng_choice.integers(2))) for w in range(4)]
        cz = float(np.mean([z[w] for w in valid_w])) if valid_w else 0.0
        ch = 0 if cz > 0 else (1 if cz < 0 else int(rng_choice.integers(2)))
        return ch, cz, org_ch, [round(float(x), 3) for x in z]

    plast_obj = None if mode == "yoked_frozen" else V3.make_v3_rules(V3.PLAST_BASE, c, targets.to(c.device))
    c.plasticity = plast_obj
    sched = block_targets(seed, pz["n_blocks"])
    rest_mean = max(float(np.mean(rest_hz)), 0.1)
    runaway = False
    blocks_out = []
    fb_schedule_out = []
    total_fb_trains = 0
    fb_dur_ms = pz["fb_reps"] * pz["fb_isi_ms"]
    trial_ms = pz["trial_s"] * 1000.0
    rem_after_fb_s = max(0.2, (trial_ms - probe_dur - fb_dur_ms) / 1000.0)
    rem_no_fb_s = max(0.2, (trial_ms - probe_dur) / 1000.0)

    for bi, target in enumerate(sched):
        if runaway:
            break
        donor_blk = donor["fb_schedule"][bi] if donor is not None else None
        trials = []
        blk_fb = []
        for ti in range(pz["block_trials"]):
            if clv.stop_requested():
                raise clv.Stopped(f"{st} b{bi} t{ti}/{pz['block_trials']}")
            a_v, b_v = T2.dual_probe_trial(dev, quads, pz["probe_reps"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp)
            ch, cz, org_ch, org_z = decide(a_v, b_v)
            correct = int(ch == target)
            fb_wire = None
            if mode == "coached":
                if not correct:
                    fb_wire = ch
            elif mode in ("yoked_replay", "yoked_frozen"):
                d_w = donor_blk[ti]
                if d_w is not None:
                    fb_wire = int(d_w)
            elif mode == "yoked_random":
                d_w = donor_blk[ti]
                if d_w is not None:
                    fb_wire = int(rng_yoke.integers(2))
            blk_fb.append(fb_wire)
            if fb_wire is not None:
                total_fb_trains += 1
                _deliver_fb_train(dev, quads, fb_wire, pz["fb_reps"], pz["fb_isi_ms"], pz["pulse_gap_ms"], amp)
                rem_s = rem_after_fb_s
            else:
                rem_s = rem_no_fb_s
            if rem_s > 1.0:
                V3.step_quiet_keep_tail(dev, rem_s - 1.0, pz["chunk_ms"], g, st, f"b{bi}_t{ti}_wait")
                b_chk = dev.step(1000.0)
                hz = len(b_chk.channels) / (dev.n_channels * 1.0)
            else:
                b_chk = dev.step(rem_s * 1000.0)
                hz = len(b_chk.channels) / (dev.n_channels * max(rem_s, 1e-3))
            if (ti + 1) % 10 == 0 or (ti + 1) == pz["block_trials"]:
                if hz > D.RUNAWAY * rest_mean:
                    runaway = True
            trials.append({
                "t": ti,
                "target": int(target),
                "choice": int(ch),
                "correct": correct,
                "chip_z": round(cz, 4),
                "signed_z": round(cz if target == 0 else -cz, 4),
                "fb_wire": fb_wire,
                "org_ch": org_ch,
                "org_z": org_z,
            })
            if runaway:
                break
        fb_schedule_out.append(blk_fb)

        ret_trials = []
        if not runaway:
            ckpt = V3.save_full_checkpoint(dev, rng=rng_choice)
            c.plasticity = None
            V3.step_quiet_keep_tail(dev, pz["wash_s"], pz["chunk_ms"], g, st, f"b{bi}_wash_frozen")
            ret_gap = max(100.0, pz["ret_isi_ms"] - probe_dur)
            for ri in range(pz["ret_n"]):
                if clv.stop_requested():
                    raise clv.Stopped(f"{st} b{bi} ret {ri}/{pz['ret_n']}")
                a_v, b_v = T2.dual_probe_trial(dev, quads, pz["probe_reps"], pz["probe_isi_ms"], pz["pulse_gap_ms"], amp)
                ch, cz, org_ch, org_z = decide(a_v, b_v)
                ret_trials.append({
                    "r": ri,
                    "target": int(target),
                    "choice": int(ch),
                    "correct": int(ch == target),
                    "chip_z": round(cz, 4),
                    "signed_z": round(cz if target == 0 else -cz, 4),
                })
                dev.step(ret_gap)
            if bi + 1 < pz["n_blocks"]:
                V3.load_full_checkpoint(dev, ckpt, rng=rng_choice, plast_obj=plast_obj)

        blocks_out.append({
            "block": bi,
            "target": int(target),
            "trials": trials,
            "ret_trials": ret_trials,
            "weights_end": V3.weight_snapshot_full(c, masks),
        })

    g.check(dev.pulses_dropped == dropped0, f"{dev.pulses_dropped - dropped0} pulses dropped")
    res = {
        "kind": "v3_exp5_reversal",
        "mode": mode,
        "seed": seed,
        "stem": st,
        "provenance": prov,
        "valid_wells": valid_w,
        "schedule": list(sched),
        "runaway": runaway,
        "total_fb_trains": total_fb_trains,
        "fb_schedule": fb_schedule_out,
        "blocks": blocks_out,
        "weights_final": V3.weight_snapshot_full(c, masks),
        "wall_s": round(time.time() - t0, 1),
    }
    clv.write_json(path, res)
    g.beat(1, 1, force=True, wall_s=res["wall_s"])
    on_gpu = c.device.type == "cuda"
    del dev, c
    if on_gpu:
        torch.cuda.empty_cache()
    return res


def _safe_exp5(job):
    try:
        return eval_exp5_job(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def score_exp5(rows: dict, seeds: tuple[int, ...], eval_last: int) -> dict:
    if any(rows.get((m, sd)) is None for m in MODES for sd in seeds):
        return {"tested": False}
    valid_seeds = tuple(sd for sd in seeds if len(rows[("coached", sd)].get("valid_wells") or []) > 0)
    excluded = [sd for sd in seeds if sd not in valid_seeds]
    use_seeds = valid_seeds if valid_seeds else seeds
    runaways = sum(int(bool(rows[(m, sd)].get("runaway"))) for m in MODES for sd in seeds)

    yoke_equal = all(
        rows[("coached", sd)]["total_fb_trains"] == rows[(m, sd)]["total_fb_trains"]
        for sd in use_seeds for m in ("yoked_replay", "yoked_frozen", "yoked_random")
    )

    def chip_metrics(r: dict) -> dict:
        b_late_acc, b_early_acc, b_late_z, b_ret_acc, b_ret_z = [], [], [], [], []
        for blk in r["blocks"]:
            trs = blk["trials"]
            rtrs = blk["ret_trials"]
            k_ev = min(eval_last, len(trs))
            k_ea = max(1, len(trs) - k_ev)
            b_early_acc.append(float(np.mean([t["correct"] for t in trs[:k_ea]])) if trs else 0.5)
            b_late_acc.append(float(np.mean([t["correct"] for t in trs[-k_ev:]])) if trs else 0.5)
            b_late_z.append(float(np.mean([t["signed_z"] for t in trs[-k_ev:]])) if trs else 0.0)
            b_ret_acc.append(float(np.mean([t["correct"] for t in rtrs])) if rtrs else 0.5)
            b_ret_z.append(float(np.mean([t["signed_z"] for t in rtrs])) if rtrs else 0.0)
        return {
            "rev_late_acc": float(np.mean(b_late_acc[1:])) if len(b_late_acc) > 1 else b_late_acc[0],
            "rev_late_z": float(np.mean(b_late_z[1:])) if len(b_late_z) > 1 else b_late_z[0],
            "rev_ret_acc": float(np.mean(b_ret_acc[1:])) if len(b_ret_acc) > 1 else b_ret_acc[0],
            "rev_ret_z": float(np.mean(b_ret_z[1:])) if len(b_ret_z) > 1 else b_ret_z[0],
            "rev_recovery": float(np.mean([b_late_acc[i] - b_early_acc[i] for i in range(1, len(b_late_acc))])) if len(b_late_acc) > 1 else 0.0,
            "all_late_acc": float(np.mean(b_late_acc)),
            "all_ret_acc": float(np.mean(b_ret_acc)),
            "all_ret_z": float(np.mean(b_ret_z)),
            "b0_late_acc": b_late_acc[0],
            "b1_late_acc": b_late_acc[1] if len(b_late_acc) > 1 else 0.5,
            "b2_late_acc": b_late_acc[2] if len(b_late_acc) > 2 else 0.5,
            "b0_ret_acc": b_ret_acc[0],
            "b1_ret_acc": b_ret_acc[1] if len(b_ret_acc) > 1 else 0.5,
            "b2_ret_acc": b_ret_acc[2] if len(b_ret_acc) > 2 else 0.5,
            "b0_ret_z": b_ret_z[0],
            "b1_ret_z": b_ret_z[1] if len(b_ret_z) > 1 else 0.0,
            "b2_ret_z": b_ret_z[2] if len(b_ret_z) > 2 else 0.0,
            "total_fb_trains": float(r["total_fb_trains"]),
        }

    by_mode_chip = {m: [chip_metrics(rows[(m, sd)]) for sd in use_seeds] for m in MODES}
    agg = {}
    for m in MODES:
        ms = by_mode_chip[m]
        agg[m] = {
            k: round(float(np.mean([x[k] for x in ms])), 4) for k in ms[0].keys()
        } | {
            "total_fb_trains_sum": int(sum(rows[(m, sd)]["total_fb_trains"] for sd in use_seeds)),
            "per_chip_rev_late_acc": [round(x["rev_late_acc"], 4) for x in ms],
            "per_chip_rev_ret_z": [round(x["rev_ret_z"], 4) for x in ms],
        }

    def vec(m: str, key: str) -> np.ndarray:
        return np.array([x[key] for x in by_mode_chip[m]], float)

    def make_contrasts(key: str) -> dict:
        fb_raw = {
            "vs_yoked_frozen": V3.paired_stats_2s(vec("coached", key) - vec("yoked_frozen", key)),
            "vs_yoked_random": V3.paired_stats_2s(vec("coached", key) - vec("yoked_random", key)),
            "vs_uncoached": V3.paired_stats_2s(vec("coached", key) - vec("uncoached", key)),
        }
        fb_holm = V3.holm_adjust({k: v["p_2s"] for k, v in fb_raw.items()})
        for k in fb_raw:
            fb_raw[k]["p_holm"] = fb_holm[k]
        contingency = V3.paired_stats_2s(vec("coached", key) - vec("yoked_replay", key))
        replay_vs_frozen = V3.paired_stats_2s(vec("yoked_replay", key) - vec("yoked_frozen", key))
        return {
            "feedback_reversal_3": fb_raw,
            "closed_loop_contingency_vs_replay": contingency,
            "open_loop_replay_vs_frozen": replay_vs_frozen,
        }

    c_prim = make_contrasts("rev_late_acc")
    fb_pass = bool(
        runaways == 0 and yoke_equal and len(use_seeds) >= 2
        and all(v["diff"] > 0 and v["p_holm"] < 0.05 for v in c_prim["feedback_reversal_3"].values())
    )
    cl_pass = bool(
        fb_pass
        and c_prim["closed_loop_contingency_vs_replay"]["diff"] > 0
        and c_prim["closed_loop_contingency_vs_replay"]["p_2s"] < 0.05
    )
    all_rows = [rows[(m, sd)] for m in MODES for sd in seeds]
    return {
        "tested": True,
        "primary_metric": "rev_late_acc",
        "feedback_reversal_pass": fb_pass,
        "closed_loop_contingency_pass": cl_pass,
        "yoke_counts_exact_equal": yoke_equal,
        "runaways": runaways,
        "n_chips_used": len(use_seeds),
        "valid_seeds": list(use_seeds),
        "excluded_zero_quad_chips": excluded,
        "provenance_check": V3.check_provenance(all_rows),
        "by_mode": agg,
        "contrasts": {
            "rev_late_acc": c_prim,
            "rev_ret_acc": make_contrasts("rev_ret_acc"),
            "rev_ret_z": make_contrasts("rev_ret_z"),
            "rev_recovery": make_contrasts("rev_recovery"),
            "b0_late_acc": make_contrasts("b0_late_acc"),
            "b1_late_acc": make_contrasts("b1_late_acc"),
            "b2_late_acc": make_contrasts("b2_late_acc"),
            "all_late_acc": make_contrasts("all_late_acc"),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/v3_suite/exp5_reversal")
    ap.add_argument("--map-dir", default="")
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
        t0 = time.time()
        res = S1.run_pool(fn, jobs, a.workers)
        used_h = V3.add_wall_budget(out, res, time.time() - t0)
        return res

    def job_path(mode: str, sd: int) -> Path:
        return out / "jobs" / f"{stem_exp5(mode, sd, pz, model)}.json"

    def load_row(mode: str, sd: int):
        p = job_path(mode, sd)
        return json.loads(p.read_text()) if p.exists() else None

    def save_now():
        rows = {(m, sd): load_row(m, sd) for m in MODES for sd in seeds}
        all_rows = [r for r in rows.values() if r is not None]
        res = score_exp5(rows, seeds, pz["eval_last"])
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        summary = {
            "rule": RULE,
            "arm": V3.ARM_NAME,
            "params": V3.ARM_PARAMS,
            "plast": V3.PLAST_BASE,
            "seeds": list(seeds),
            "proto": {"map": pz_map, "exp5": pz},
            "gpu_h": gpu_h,
            "used_h": uh,
            "result": res,
            "feedback_reversal_pass": bool(res.get("feedback_reversal_pass")),
            "closed_loop_contingency_pass": bool(res.get("closed_loop_contingency_pass")),
        }
        clv.write_json(out / "exp5_reversal.json", summary)
        return summary

    if not a.score_only:
        mjobs = [(sd, pz_map, model, str(map_dir)) for sd in seeds if not V3.map_ready_v3(map_dir, sd, pz_map, model)]
        run_and_budget(V3.safe_map_v3, mjobs)
        coached_todo = [
            ("coached", sd, pz, pz_map, model, str(out), str(map_dir), "")
            for sd in seeds if load_row("coached", sd) is None
        ]
        if a.workers > 1 and len(coached_todo) > 1:
            for i in range(0, len(coached_todo), a.workers):
                if not a.smoke and used_h >= BUDGET_H:
                    break
                run_and_budget(_safe_exp5, coached_todo[i : i + a.workers])
                save_now()
        else:
            for j in coached_todo:
                if not a.smoke and used_h >= BUDGET_H:
                    break
                run_and_budget(_safe_exp5, [j])
                save_now()

        yoked_todo = [
            (m, sd, pz, pz_map, model, str(out), str(map_dir), str(job_path("coached", sd)))
            for sd in seeds for m in MODES[1:]
            if load_row("coached", sd) is not None and load_row(m, sd) is None
        ]
        if a.workers > 1 and len(yoked_todo) > 1:
            for i in range(0, len(yoked_todo), a.workers):
                if not a.smoke and used_h >= BUDGET_H:
                    break
                run_and_budget(_safe_exp5, yoked_todo[i : i + a.workers])
                save_now()
        else:
            for j in yoked_todo:
                if not a.smoke and used_h >= BUDGET_H:
                    break
                run_and_budget(_safe_exp5, [j])
                save_now()

    summary = save_now()
    bm = (summary["result"].get("by_mode") or {})
    print(json.dumps({
        "feedback_reversal_pass": summary["feedback_reversal_pass"],
        "closed_loop_contingency_pass": summary["closed_loop_contingency_pass"],
        "yoke_counts_exact_equal": summary["result"].get("yoke_counts_exact_equal"),
        "gpu_h": summary["gpu_h"],
        "rev_late_acc": {m: (bm.get(m) or {}).get("rev_late_acc") for m in MODES},
        "rev_ret_z": {m: (bm.get(m) or {}).get("rev_ret_z") for m in MODES},
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()
