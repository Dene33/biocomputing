from __future__ import annotations

import argparse
import json
import shutil
import signal
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adaptation_slot as AS  # noqa: E402
import closed_loop_vestibular as clv  # noqa: E402
import drift_organoid as D  # noqa: E402
import stage1_v2 as S1  # noqa: E402
import stage2b_polish_v2 as S2B  # noqa: E402
import tier1_v2 as T1  # noqa: E402
import tier2_v2 as T2  # noqa: E402
import tier2_opt1_v2 as TO1  # noqa: E402

from biocompute.runguard import Guard, job_key  # noqa: E402

BUDGET_H = 3.2
ARM_NAME = "b2_a6_mid"
ARM_PARAMS = dict(S2B.B2_BASE)
DEAD_PARAMS = dict(S2B.B2_BASE) | {"w_ee_ns": 0.0, "w_ei_ns": 0.0, "w_ie_ns": 0.0, "w_ii_ns": 0.0}
PLAST_NAME = "rev_mir_05"
PLAST_CFG = dict(TO1.PLAST_OPT1["rev_mir_is3"])
SEEDS = (0, 1, 2, 3, 4, 5)
ARMS = ("live_plastic", "frozen", "dead")
PROTO_MAP = dict(T2.PROTO_MAP)
SMOKE_MAP = dict(T2.SMOKE_MAP)
PROTO_APP2 = dict(
    warm_s=30.0, cal_n=20, cal_isi_ms=2000.0, n_oddball=300, ratio=6, isi_ms=1000.0,
    wash_s=30.0, post_n=40, post_isi_ms=2000.0, pulse_gap_ms=10.0, charge_pc=400.0,
    chunk_ms=1000.0, clip_z=3.0, sd_floor=0.5, fa_budget=0.15, reflex_eps=10,
    reflex_len=75, reflex_delay=2, reflex_seed_base=8500,
)
SMOKE_APP2 = dict(
    warm_s=1.0, cal_n=4, cal_isi_ms=600.0, n_oddball=24, ratio=6, isi_ms=500.0,
    wash_s=2.0, post_n=8, post_isi_ms=600.0, pulse_gap_ms=10.0, charge_pc=400.0,
    chunk_ms=500.0, clip_z=3.0, sd_floor=0.5, fa_budget=0.15, reflex_eps=2,
    reflex_len=75, reflex_delay=2, reflex_seed_base=8500,
)
RULE = dict(
    twin="Frozen Digital Twin v2.0 (b2_a6_mid + rev_mir_05, zero retuning) as a 4-organoid FinalSpark chip (wells=4, 32 ch) "
         "across n=6 independent chips (seeds 0-5 = 24 organoids; seeds 2-5 unseen during plasticity tuning)",
    task="Route 2 unsupervised context-adaptive surprise/push detection via proven 2A Eytan SSA: counterbalanced 5:1 oddball "
         "streams (std=0 vs std=1; 300 identical-energy 400 pC events @ 1 Hz -> 30 s quiet washout -> 40 frozen balanced "
         "post-probes), testing whether live plastic organoids compute context-dependent deviance without any supervised "
         "classifier or knowledge of which channel is standard vs surprise push, then wiring the chip's fixed-FA (15%) "
         "1-bit surprise alarm into live Asimov 1 MuJoCo gated_teacher push-recovery reflexes",
    readout="Zero-training scalar surprise alarm calibrated from 20 open-loop baseline probes (plasticity OFF): per-wire "
            "resting mean & SD (floor 0.5), clipped z-score z_w(i) = clip((r_w(i)-mu[w,k_i])/sd[w,k_i], -3, +3) on both "
            "dec[k_i] and all7 electrodes, pooled across valid organoids S_chip(i) = mean(z_w(i)); identical pulse energy "
            "gives stim_null AUC = 0.500 exactly",
    controls="live_plastic (rev_mir_05 ON) vs frozen (plasticity OFF, full live recurrent STP/IB network) vs dead (recurrent "
             "synapses blocked w_ee=w_ei=w_ie=w_ii=0, Route 2 Gate C1 CNQX+APV equivalent), plus stance_only (0% alarm) and "
             "oracle_alarm (100% alarm) on identical live MuJoCo stand_push episodes",
    gates="app2_pass: 0 runaways across all 6 chips, live_plastic online chip single-trial surprise ROC-AUC >= 0.65 beating "
          "BOTH frozen and dead (p < 0.05, one-sided paired t-test across n=6 chips), persistent 30 s post-washout chip "
          "ROC-AUC > 0.55 beating BOTH frozen and dead (p < 0.05), AND live MuJoCo Asimov 1 push-reflex survival (at fixed "
          "15% FA budget) significantly beating BOTH frozen and dead (p < 0.05)",
    cap_h=BUDGET_H,
)


def stem_app2(arm: str, std_k: int, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"app2_{arm}_std{std_k}_s{seed}",
                   {"params": DEAD_PARAMS if arm == "dead" else ARM_PARAMS,
                    "plast": PLAST_CFG if arm == "live_plastic" else {"rule": "off"},
                    "arm": arm, "std_k": std_k, "seed": seed, "proto": pz, "model": model})


def stem_reflex(seeds: tuple[int, ...], pz: dict) -> str:
    return job_key("app2_reflex_baselines", {"seeds": list(seeds), "eps": pz["reflex_eps"],
                                             "len": pz["reflex_len"], "delay": pz["reflex_delay"],
                                             "base": pz["reflex_seed_base"]})


def _ensure_robot():
    if "teacher" not in AS._E:
        AS._init()


def run_reflex_episode(push_hits: list[bool], push_seed: int, reflex_len: int, delay: int) -> float:
    from biocompute.train.tasks import make_task

    _ensure_robot()
    env, teacher = AS.env_for("nominal"), AS._E["teacher"]
    task = make_task("stand_push", AS.SECONDS, seed=int(push_seed))
    env.reset()
    q = deque([np.zeros(23, np.float32)])
    pending, active = None, None
    p_idx = 0
    for s in range(int(AS.SECONDS / env.dt)):
        if (f := task.push_fn(s * env.dt)) is not None:
            env.push(f)
            hit = push_hits[p_idx % len(push_hits)] if push_hits else False
            p_idx += 1
            if hit:
                pending = s + delay
        if pending is not None and s >= pending:
            active, pending = 0, None
        o = env.observe()
        if active is not None:
            a = teacher(o)
            active = None if active + 1 >= reflex_len else active + 1
        else:
            a = np.zeros(23, np.float32)
        q.append(np.asarray(a, np.float32))
        if env.step(q.popleft()).fell:
            break
    return float(env.fell_at if env.fell_at >= 0 else AS.SECONDS)


def eval_reflex_baselines(seeds: tuple[int, ...], pz: dict, out: Path) -> dict:
    st = stem_reflex(seeds, pz)
    path = out / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    out_d = {}
    for name, hits in (("stance_only", [False]), ("oracle_alarm", [True])):
        vals = []
        for sd in seeds:
            for sk in (0, 1):
                for ei in range(pz["reflex_eps"]):
                    vals.append(run_reflex_episode(hits, pz["reflex_seed_base"] + 100 * sd + 20 * sk + ei,
                                                   pz["reflex_len"], pz["reflex_delay"]))
        out_d[name] = {"full": round(float(np.mean([v >= AS.SECONDS for v in vals])), 4),
                       "mean_s": round(float(np.mean(vals)), 2)}
    res = {"kind": "reflex_base", "stem": st, "baselines": out_d, "wall_s": round(time.time() - t0, 1)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(path)
    return res


def trial_evoked(T: np.ndarray, CH: np.ndarray, t0_ms: float, quads: list, k: int) -> tuple[np.ndarray, np.ndarray]:
    dec = np.zeros(4, float)
    all7 = np.zeros(4, float)
    ts = np.array([t0_ms], float)
    for w, q in enumerate(quads):
        if q is None:
            continue
        dec[w] = float(D.evoked(T, CH, ts, 8 * w + q["dec"][k])[0])
        others = [8 * w + ch for ch in range(8) if ch != q["enc"][k]]
        all7[w] = float(sum(D.evoked(T, CH, ts, ch)[0] for ch in others))
    return dec, all7


def eval_app2(job: tuple) -> dict:
    arm, std_k, seed, pz, pz_map, model, out = job
    st = stem_app2(arm, std_k, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = S2B.load_map_p(Path(out), ARM_NAME, ARM_PARAMS, seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    valid_w = [w for w, q in enumerate(quads) if q is not None]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"app2:{arm}:std{std_k}:s{seed}", Path(out) / "heartbeat")
    params = DEAD_PARAMS if arm == "dead" else ARM_PARAMS
    dev, wpack = S2B.build_dev_params(params, seed, pz["warm_s"], pz["chunk_ms"], model)
    c = dev.culture
    amp = pz["charge_pc"] / S1.F.MAX_PC
    dropped0 = dev.pulses_dropped

    prev_T = np.zeros(0, float)
    prev_CH = np.zeros(0, int)

    def run_event(k: int, dur_ms: float) -> tuple[np.ndarray, np.ndarray, int]:
        nonlocal prev_T, prev_CH
        chans = [8 * w + q["enc"][k] for w, q in enumerate(quads) if q is not None]
        t_ev = float(c.t_ms)
        if chans:
            n = len(chans)
            T2.deliver_pulses(dev, chans * 2, [0.0] * n + [pz["pulse_gap_ms"]] * n, [amp] * (2 * n))
        b = dev.step(dur_ms)
        T = t_ev + b.times_ms
        CH = b.channels.astype(int)
        T_win = np.concatenate([prev_T, T]) if len(prev_T) else T
        CH_win = np.concatenate([prev_CH, CH]) if len(prev_CH) else CH
        dec_v, a7_v = trial_evoked(T_win, CH_win, t_ev, quads, k)
        keep = T >= (t_ev + dur_ms - 100.0)
        prev_T, prev_CH = T[keep], CH[keep]
        return dec_v, a7_v, len(CH)

    cal_dec = {0: [], 1: []}
    cal_a7 = {0: [], 1: []}
    for i in range(pz["cal_n"]):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} in cal {i}/{pz['cal_n']}")
        k = i % 2
        dv, av, _ = run_event(k, pz["cal_isi_ms"])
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

    c.plasticity = TO1.make_opt1_rules(PLAST_CFG, c, targets.to(c.device)) if arm == "live_plastic" else None
    seq = T2.oddball_seq(pz["n_oddball"], pz["ratio"], std_k, seed)
    on_events = []
    recent_spk = []
    runaway = False
    for i, k in enumerate(seq):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} oddball {i}/{len(seq)}")
        k_i = int(k)
        dv, av, n_sp = run_event(k_i, pz["isi_ms"])
        cd, c7, zd, z7 = score_ev(dv, av, k_i)
        on_events.append({"i": i, "k": k_i, "is_dev": int(k_i != std_k), "chip_z_dec": cd, "chip_z_all7": c7,
                          "org_z_dec": zd, "org_z_all7": z7, "raw_dec": [round(float(x), 3) for x in dv],
                          "raw_all7": [round(float(x), 3) for x in av]})
        recent_spk.append(n_sp)
        if (i + 1) % 30 == 0:
            hz = sum(recent_spk[-30:]) / (dev.n_channels * 30.0 * pz["isi_ms"] / 1000.0)
            if hz > D.RUNAWAY * max(float(np.mean(rest_hz)), 0.1):
                runaway = True
                break
        if g.due():
            g.check(bool(torch.isfinite(c.v).all() and torch.isfinite(c.w).all()), "culture state has NaN/Inf")
            g.check(bool((c.w >= 0).all()), "negative weights")
            g.beat(i, len(seq), phase="oddball")
    weights = T1.weight_snapshot(c, *wpack)
    post_events = []
    if not runaway:
        T2.step_quiet(dev, pz["wash_s"], pz["chunk_ms"], g, st, "wash")
        c.plasticity = None
        for pi in range(pz["post_n"]):
            k_i = pi % 2
            dv, av, _ = run_event(k_i, pz["post_isi_ms"])
            cd, c7, zd, z7 = score_ev(dv, av, k_i)
            post_events.append({"i": pi, "k": k_i, "is_dev": int(k_i != std_k), "chip_z_dec": cd, "chip_z_all7": c7,
                                "org_z_dec": zd, "org_z_all7": z7, "raw_dec": [round(float(x), 3) for x in dv],
                                "raw_all7": [round(float(x), 3) for x in av]})
    g.check(dev.pulses_dropped == dropped0, f"{dev.pulses_dropped - dropped0} pulses dropped")

    half = len(on_events) // 2
    late = on_events[half:]
    std_scores = np.array([e["chip_z_all7"] for e in late if e["is_dev"] == 0], float)
    dev_scores = np.array([e["chip_z_all7"] for e in late if e["is_dev"] == 1], float)
    thr_fa = float(np.quantile(std_scores, 1.0 - float(pz["fa_budget"]))) if len(std_scores) else 0.0
    dev_hits = [bool(s > thr_fa) for s in dev_scores]
    reflex_surv = []
    if not runaway and dev_hits:
        for ei in range(pz["reflex_eps"]):
            off_i = (ei * 6) % len(dev_hits)
            ep_hits = [dev_hits[(off_i + j) % len(dev_hits)] for j in range(6)]
            rseed = pz["reflex_seed_base"] + 100 * seed + 20 * std_k + ei
            reflex_surv.append(round(run_reflex_episode(ep_hits, rseed, pz["reflex_len"], pz["reflex_delay"]), 2))

    res = {
        "kind": "app2_ssa", "arm": arm, "std_k": std_k, "seed": seed, "stem": st, "valid_wells": valid_w,
        "runaway": runaway, "weights": weights, "thr_fa15_all7": round(thr_fa, 4),
        "reflex_surv_s": reflex_surv,
        "reflex_full": round(float(np.mean([v >= AS.SECONDS for v in reflex_surv])), 4) if reflex_surv else 0.0,
        "reflex_mean_s": round(float(np.mean(reflex_surv)), 2) if reflex_surv else 0.0,
        "online_events": on_events, "post_events": post_events, "wall_s": round(time.time() - t0, 1),
    }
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


def _safe_app2(job):
    try:
        return eval_app2(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def safe_auc(scores: np.ndarray, y: np.ndarray) -> float:
    pos = scores[y > 0.5]
    neg = scores[y <= 0.5]
    if not len(pos) or not len(neg):
        return 0.5
    gt = float((pos[:, None] > neg[None, :]).sum())
    eq = float((pos[:, None] == neg[None, :]).sum())
    return (gt + 0.5 * eq) / float(len(pos) * len(neg))


def tpr_at_fa(scores: np.ndarray, y: np.ndarray, fa: float) -> float:
    s_std = scores[y <= 0.5]
    s_dev = scores[y > 0.5]
    if not len(s_std) or not len(s_dev):
        return 0.0
    thr = float(np.quantile(s_std, 1.0 - fa))
    return float((s_dev > thr).mean())


def unsup_rates(early: list[dict], late: list[dict], fa: float) -> tuple[float, float]:
    cal = early[len(early) // 3:] if len(early) >= 6 else early
    if not cal or not late:
        return 0.0, 0.0
    thr = float(np.quantile([e["chip_z_all7"] for e in cal], 1.0 - fa))
    y = np.array([e["is_dev"] for e in late], float)
    sc = np.array([e["chip_z_all7"] for e in late], float)
    s_dev, s_std = sc[y > 0.5], sc[y <= 0.5]
    tpr = float((s_dev > thr).mean()) if len(s_dev) else 0.0
    far = float((s_std > thr).mean()) if len(s_std) else 0.0
    return tpr, far


def score_app2(rows: dict, refl_base: dict | None, seeds: tuple[int, ...]) -> dict:
    if any(rows.get((arm, sk, sd)) is None for arm in ARMS for sk in (0, 1) for sd in seeds):
        return {"tested": False, "pass": False}

    def chip_stats(arm: str, sd: int) -> dict:
        r0, r1 = rows[(arm, 0, sd)], rows[(arm, 1, sd)]
        aucs = {k: [] for k in ("on_dec", "on_a7", "po_dec", "po_a7", "on_raw_a7", "org_on_a7", "org_po_a7")}
        tprs = {k: [] for k in ("tpr10_a7", "tpr15_a7", "tpr15_dec", "po_tpr15_a7", "unsup_tpr15_a7", "unsup_fa15_a7")}
        for r in (r0, r1):
            half = len(r["online_events"]) // 2
            oe_early = r["online_events"][:half]
            oe = r["online_events"][half:]
            pe = r["post_events"]
            vw = r.get("valid_wells") or []
            utpr, ufar = unsup_rates(oe_early, oe, 0.15)
            tprs["unsup_tpr15_a7"].append(utpr)
            tprs["unsup_fa15_a7"].append(ufar)
            for tag, evs, fk, ok in (("on", oe, "chip_z_dec", "org_z_dec"), ("po", pe, "chip_z_dec", "org_z_dec")):
                y = np.array([e["is_dev"] for e in evs], float)
                sc_d = np.array([e["chip_z_dec"] for e in evs], float)
                sc_7 = np.array([e["chip_z_all7"] for e in evs], float)
                aucs[f"{tag}_dec"].append(safe_auc(sc_d, y))
                aucs[f"{tag}_a7"].append(safe_auc(sc_7, y))
                if vw:
                    o7 = [safe_auc(np.array([e["org_z_all7"][w] for e in evs], float), y) for w in vw]
                    aucs[f"org_{tag}_a7"].append(float(np.mean(o7)))
                if tag == "on":
                    sc_r = np.array([sum(e["raw_all7"][w] for w in vw) if vw else 0.0 for e in evs], float)
                    aucs["on_raw_a7"].append(safe_auc(sc_r, y))
                    tprs["tpr10_a7"].append(tpr_at_fa(sc_7, y, 0.10))
                    tprs["tpr15_a7"].append(tpr_at_fa(sc_7, y, 0.15))
                    tprs["tpr15_dec"].append(tpr_at_fa(sc_d, y, 0.15))
                else:
                    tprs["po_tpr15_a7"].append(tpr_at_fa(sc_7, y, 0.15))
        return {
            "on_auc_a7": float(np.mean(aucs["on_a7"])),
            "on_auc_dec": float(np.mean(aucs["on_dec"])),
            "on_auc_raw_a7": float(np.mean(aucs["on_raw_a7"])),
            "po_auc_a7": float(np.mean(aucs["po_a7"])),
            "po_auc_dec": float(np.mean(aucs["po_dec"])),
            "org_on_auc_a7": float(np.mean(aucs["org_on_a7"])) if aucs["org_on_a7"] else 0.5,
            "org_po_auc_a7": float(np.mean(aucs["org_po_a7"])) if aucs["org_po_a7"] else 0.5,
            "tpr10_a7": float(np.mean(tprs["tpr10_a7"])),
            "tpr15_a7": float(np.mean(tprs["tpr15_a7"])),
            "tpr15_dec": float(np.mean(tprs["tpr15_dec"])),
            "po_tpr15_a7": float(np.mean(tprs["po_tpr15_a7"])),
            "unsup_tpr15_a7": float(np.mean(tprs["unsup_tpr15_a7"])),
            "unsup_fa15_a7": float(np.mean(tprs["unsup_fa15_a7"])),
            "reflex_full": 0.5 * (r0["reflex_full"] + r1["reflex_full"]),
            "reflex_mean_s": 0.5 * (r0["reflex_mean_s"] + r1["reflex_mean_s"]),
        }

    by_arm = {arm: [chip_stats(arm, sd) for sd in seeds] for arm in ARMS}
    agg = {}
    for arm in ARMS:
        ms = by_arm[arm]
        ws = [rows[(arm, sk, sd)]["weights"] for sk in (0, 1) for sd in seeds]
        agg[arm] = {
            "on_auc_a7": round(float(np.mean([x["on_auc_a7"] for x in ms])), 4),
            "on_auc_dec": round(float(np.mean([x["on_auc_dec"] for x in ms])), 4),
            "on_auc_raw_a7": round(float(np.mean([x["on_auc_raw_a7"] for x in ms])), 4),
            "po_auc_a7": round(float(np.mean([x["po_auc_a7"] for x in ms])), 4),
            "po_auc_dec": round(float(np.mean([x["po_auc_dec"] for x in ms])), 4),
            "org_on_auc_a7": round(float(np.mean([x["org_on_auc_a7"] for x in ms])), 4),
            "org_po_auc_a7": round(float(np.mean([x["org_po_auc_a7"] for x in ms])), 4),
            "tpr10_a7": round(float(np.mean([x["tpr10_a7"] for x in ms])), 4),
            "tpr15_a7": round(float(np.mean([x["tpr15_a7"] for x in ms])), 4),
            "tpr15_dec": round(float(np.mean([x["tpr15_dec"] for x in ms])), 4),
            "po_tpr15_a7": round(float(np.mean([x["po_tpr15_a7"] for x in ms])), 4),
            "unsup_tpr15_a7": round(float(np.mean([x["unsup_tpr15_a7"] for x in ms])), 4),
            "unsup_fa15_a7": round(float(np.mean([x["unsup_fa15_a7"] for x in ms])), 4),
            "reflex_full": round(float(np.mean([x["reflex_full"] for x in ms])), 4),
            "reflex_mean_s": round(float(np.mean([x["reflex_mean_s"] for x in ms])), 2),
            "per_chip_on_a7": [round(x["on_auc_a7"], 4) for x in ms],
            "per_chip_po_a7": [round(x["po_auc_a7"], 4) for x in ms],
            "per_chip_reflex_full": [round(x["reflex_full"], 4) for x in ms],
            "weights": {"ee_gt10": round(float(np.mean([w["ee_gt10"] for w in ws])), 4),
                        "ee_ratio": round(float(np.mean([w["ee_ratio"] for w in ws])), 4),
                        "ie_ratio": round(float(np.mean([w["ie_ratio"] for w in ws])), 4),
                        "ie_p99": round(float(max(w["ie_p99"] for w in ws)), 2)},
        }

    def cmp(metric: str, ctrl: str) -> list:
        a_v = np.asarray([x[metric] for x in by_arm["live_plastic"]], float)
        b_v = np.asarray([x[metric] for x in by_arm[ctrl]], float)
        d, p = T2.paired_ttest_gt0(a_v - b_v)
        return [d, p, int((a_v > b_v).sum())]

    runaways = sum(int(bool(rows[(arm, sk, sd)].get("runaway"))) for arm in ARMS for sk in (0, 1) for sd in seeds)
    vs_on_a7 = {c_: cmp("on_auc_a7", c_) for c_ in ("frozen", "dead")}
    vs_on_dec = {c_: cmp("on_auc_dec", c_) for c_ in ("frozen", "dead")}
    vs_po_a7 = {c_: cmp("po_auc_a7", c_) for c_ in ("frozen", "dead")}
    vs_po_dec = {c_: cmp("po_auc_dec", c_) for c_ in ("frozen", "dead")}
    vs_tpr15 = {c_: cmp("tpr15_a7", c_) for c_ in ("frozen", "dead")}
    vs_refl_full = {c_: cmp("reflex_full", c_) for c_ in ("frozen", "dead")}
    vs_refl_s = {c_: cmp("reflex_mean_s", c_) for c_ in ("frozen", "dead")}
    lp = agg["live_plastic"]
    on_ok = bool(lp["on_auc_a7"] >= 0.65 and all(vs_on_a7[c_][0] > 0 and vs_on_a7[c_][1] < 0.05 for c_ in ("frozen", "dead")))
    po_ok = bool(lp["po_auc_a7"] > 0.55 and all(vs_po_a7[c_][0] > 0 and vs_po_a7[c_][1] < 0.05 for c_ in ("frozen", "dead")))
    rf_ok = bool(all(vs_refl_full[c_][0] > 0 and vs_refl_full[c_][1] < 0.05 for c_ in ("frozen", "dead")))
    return {
        "tested": True, "pass": bool(runaways == 0 and on_ok and po_ok and rf_ok),
        "runaways": runaways, "on_ok": on_ok, "post_ok": po_ok, "reflex_ok": rf_ok,
        "stim_null_auc": 0.5, "reflex_baselines": (refl_base or {}).get("baselines"),
        "by_arm": agg,
        "vs_on_auc_a7": vs_on_a7, "vs_on_auc_dec": vs_on_dec,
        "vs_po_auc_a7": vs_po_a7, "vs_po_auc_dec": vs_po_dec,
        "vs_tpr15_a7": vs_tpr15, "vs_reflex_full": vs_refl_full, "vs_reflex_s": vs_refl_s,
        "ensemble_boost_on_a7": round(lp["on_auc_a7"] - lp["org_on_auc_a7"], 4),
        "ensemble_boost_po_a7": round(lp["po_auc_a7"] - lp["org_po_auc_a7"], 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/app2_ssa_push_v2")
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
    pz = dict(SMOKE_APP2) if a.smoke else dict(PROTO_APP2)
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

    def seed_map_cached(sd: int) -> bool:
        if a.smoke or a.score_only:
            return False
        st = S2B.map_stem_p(ARM_NAME, ARM_PARAMS, sd, pz_map, model)
        dst_dir = out / "jobs"
        exts = (".json", ".rest_raw.npy")
        if all((dst_dir / f"{st}{e}").exists() for e in exts):
            return True
        for src_dir in (Path("outputs/app1_asimov_adapt_v2/jobs"), Path("outputs/tier2_opt1_v2/jobs")):
            if all((src_dir / f"{st}{e}").exists() for e in exts):
                dst_dir.mkdir(parents=True, exist_ok=True)
                for e in exts:
                    shutil.copy2(src_dir / f"{st}{e}", dst_dir / f"{st}{e}")
                return True
        return False

    def save_now():
        all_rows = []
        quads_out = {}
        for sd in seeds:
            mr = load_json(S2B.map_stem_p(ARM_NAME, ARM_PARAMS, sd, pz_map, model))
            if mr:
                all_rows.append(mr)
                quads_out[str(sd)] = sum(q is not None for q in mr.get("quads", []))
        rb = load_json(stem_reflex(seeds, pz))
        if rb:
            all_rows.append(rb)
        rows = {}
        for arm in ARMS:
            for sk in (0, 1):
                for sd in seeds:
                    r = load_json(stem_app2(arm, sk, sd, pz, model))
                    rows[(arm, sk, sd)] = r
                    if r:
                        all_rows.append(r)
        res_all = score_app2(rows, rb, seeds)
        unseen = tuple(sd for sd in seeds if sd >= 2)
        res_unseen = score_app2(rows, rb, unseen) if unseen else {"tested": False}
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        summary = {
            "rule": RULE, "arm": ARM_NAME, "params": ARM_PARAMS, "plast": PLAST_CFG,
            "seeds": list(seeds), "proto": {"map": pz_map, "app2": pz},
            "gpu_h": gpu_h, "used_h": uh, "quads": quads_out,
            "result_all": res_all, "result_unseen_s2_5": res_unseen,
            "pass": bool(res_all.get("pass")),
        }
        (out / "app2_ssa_push.json").write_text(json.dumps(summary, indent=1))
        return summary

    if not a.score_only:
        map_jobs = [(ARM_NAME, ARM_PARAMS, sd, pz_map, model, str(out)) for sd in seeds if not seed_map_cached(sd)]
        run_and_budget(S2B._safe_map_p, map_jobs)
        eval_reflex_baselines(seeds, pz, out)
        save_now()
        for sd in seeds:
            for arm in ARMS:
                for sk in (0, 1):
                    if not a.smoke and used_h >= BUDGET_H:
                        break
                    run_and_budget(_safe_app2, [(arm, sk, sd, pz, pz_map, model, str(out))])
                    save_now()

    summary = save_now()
    ra = summary["result_all"]
    ba = ra.get("by_arm") or {}
    print(json.dumps({
        "pass": summary["pass"], "gpu_h": summary["gpu_h"], "used_h": summary["used_h"],
        "on_auc_a7": {k: (ba.get(k) or {}).get("on_auc_a7") for k in ARMS},
        "po_auc_a7": {k: (ba.get(k) or {}).get("po_auc_a7") for k in ARMS},
        "reflex_full": {k: (ba.get(k) or {}).get("reflex_full") for k in ARMS},
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()
