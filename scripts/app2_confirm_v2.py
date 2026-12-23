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
import adaptation_slot as AS  # noqa: E402
import app2_ssa_push_v2 as A2  # noqa: E402
import closed_loop_vestibular as clv  # noqa: E402
import drift_organoid as D  # noqa: E402
import stage1_v2 as S1  # noqa: E402
import stage2b_polish_v2 as S2B  # noqa: E402
import tier1_v2 as T1  # noqa: E402
import tier2_v2 as T2  # noqa: E402
import tier2_opt1_v2 as TO1  # noqa: E402

from biocompute.runguard import Guard, job_key  # noqa: E402

BUDGET_H = 8.0
ARM_NAME = A2.ARM_NAME
ARM_PARAMS = dict(A2.ARM_PARAMS)
DEAD_PARAMS = dict(A2.DEAD_PARAMS)
PLAST_CFG = dict(A2.PLAST_CFG)
PLAST_STDP_OFF = dict(A2.PLAST_CFG) | {"stdp_scale": 0.0}
SEEDS = tuple(range(6, 18))
ARMS = ("live_plastic", "stdp_off", "frozen", "dead")
PROTO_MAP = dict(A2.PROTO_MAP)
SMOKE_MAP = dict(A2.SMOKE_MAP)
PROTO_CONFIRM = dict(A2.PROTO_APP2) | {"reflex_seed_base": 40000}
SMOKE_CONFIRM = dict(A2.SMOKE_APP2) | {"reflex_seed_base": 40000}
RULE = dict(
    twin="Frozen Digital Twin v2.0 (b2_a6_mid + rev_mir_05, wells=4, zero retuning) across n=12 brand-new chips "
         "(seeds 6-17 = 48 organoids, completely untouched during tuning or pilot runs)",
    registration="Specified in advance via local git commit before GPU launch (no git push / no external timestamp)",
    task="Confirmatory 12-chip replication of App #2 (Route 2 unsupervised 5:1 oddball novelty detection + live "
         "MuJoCo Asimov 1 push reflexes at fixed 15% FA budget, collision-free reflex_seed_base=40000)",
    controls="live_plastic (rev_mir_05, stdp_scale=0.05) vs stdp_off (identical Chain(STDP, Heterosynaptic, "
             "InhibitoryScaling) code path with stdp_scale=0.0, asserted bit-exact zero excitatory weight change) "
             "vs frozen (plasticity OFF, live recurrent network) vs dead (CNQX+APV w_ee=w_ei=w_ie=w_ii=0)",
    unusable_rule="Per chip (4 organoids), average over all usable organoids with a separated quad (valid_w); any "
                  "chip with 0/4 usable organoids is excluded from paired tests and logged in excluded_zero_quad_chips "
                  "(never silently replaced with another seed)",
    primary="ONE primary endpoint on seeds 6-17 only: 0 runaways AND live_plastic online chip single-trial novelty "
            "ROC-AUC (on_auc_a7) beats BOTH frozen AND dead with diff > 0 and two-sided paired t-test p < 0.05",
    mechanism="stdp_mechanism_pass: 100% bit-exact excitatory immutability on stdp_off AND live_plastic on_auc_a7 "
              "beats stdp_off (diff > 0, two-sided p < 0.05)",
    outcomes="2A_primary_and_stdp: novelty replicates and is driven by E->E STDP; 2B_primary_non_stdp: novelty "
             "replicates but inhibitory scaling accounts for part/all of it; 2C_primary_miss: lead claim does not "
             "replicate (no post-hoc endpoint swap)",
    cap_h=BUDGET_H,
)


def paired_ttest_2s(xs: np.ndarray) -> dict:
    from scipy import stats

    x = np.asarray(xs, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return {"diff": 0.0, "t": 0.0, "p_2s": 1.0, "ci95": [0.0, 0.0], "wilcoxon_p_2s": 1.0, "n_pos": 0, "n": n}
    m = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    if sd < 1e-12:
        p = 0.0 if abs(m) > 1e-12 else 1.0
        return {"diff": round(m, 4), "t": 0.0, "p_2s": p, "ci95": [round(m, 4), round(m, 4)],
                "wilcoxon_p_2s": p, "n_pos": int((x > 0).sum()), "n": n}
    t_stat, p_two = stats.ttest_1samp(x, 0.0)
    se = sd / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    nz = x[np.abs(x) > 1e-12]
    wp = float(stats.wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) >= 1 else 1.0
    return {
        "diff": round(m, 4), "t": round(float(t_stat), 3), "p_2s": round(float(p_two), 6),
        "ci95": [round(m - t_crit * se, 4), round(m + t_crit * se, 4)],
        "wilcoxon_p_2s": round(wp, 6), "n_pos": int((x > 0).sum()), "n": n,
    }


def plast_of(arm: str) -> dict:
    if arm == "live_plastic":
        return PLAST_CFG
    if arm == "stdp_off":
        return PLAST_STDP_OFF
    return {"rule": "off"}


def stem_app2c(arm: str, std_k: int, seed: int, pz: dict, model: dict) -> str:
    return job_key(f"app2c_{arm}_std{std_k}_s{seed}", {
        "params": DEAD_PARAMS if arm == "dead" else ARM_PARAMS,
        "plast": plast_of(arm), "arm": arm, "std_k": std_k, "seed": seed, "proto": pz, "model": model,
    })


def eval_app2c(job: tuple) -> dict:
    arm, std_k, seed, pz, pz_map, model, out = job
    st = stem_app2c(arm, std_k, seed, pz, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    mp, targets = S2B.load_map_p(Path(out), ARM_NAME, ARM_PARAMS, seed, pz_map, model)
    quads, rest_hz = mp["quads"], mp["rest_hz_per_organoid"]
    valid_w = [w for w, q in enumerate(quads) if q is not None]
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"app2c:{arm}:std{std_k}:s{seed}", Path(out) / "heartbeat")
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
        dec_v, a7_v = A2.trial_evoked(T_win, CH_win, t_ev, quads, k)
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

    pcfg = plast_of(arm)
    c.plasticity = TO1.make_opt1_rules(pcfg, c, targets.to(c.device)) if pcfg["rule"] != "off" else None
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
    exc_unchanged_odd = bool(torch.equal(c.w[c.syn_exc], c.w0[c.syn_exc]))
    if arm == "stdp_off":
        g.check(exc_unchanged_odd, "excitatory weights changed with stdp_scale=0 during oddball")
    weights = T1.weight_snapshot(c, *wpack)
    post_events = []
    exc_unchanged_all = exc_unchanged_odd
    if not runaway:
        T2.step_quiet(dev, pz["wash_s"], pz["chunk_ms"], g, st, "wash")
        exc_unchanged_all = exc_unchanged_odd and bool(torch.equal(c.w[c.syn_exc], c.w0[c.syn_exc]))
        if arm == "stdp_off":
            g.check(exc_unchanged_all, "excitatory weights changed with stdp_scale=0 during washout")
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
            reflex_surv.append(round(A2.run_reflex_episode(ep_hits, rseed, pz["reflex_len"], pz["reflex_delay"]), 2))

    res = {
        "kind": "app2c_ssa", "arm": arm, "std_k": std_k, "seed": seed, "stem": st, "valid_wells": valid_w,
        "runaway": runaway, "exc_exact_unchanged": exc_unchanged_all, "weights": weights,
        "thr_fa15_all7": round(thr_fa, 4), "reflex_surv_s": reflex_surv,
        "reflex_full": round(float(np.mean([v >= AS.SECONDS for v in reflex_surv])), 4) if reflex_surv else 0.0,
        "reflex_mean_s": round(float(np.mean(reflex_surv)), 2) if reflex_surv else 0.0,
        "online_events": on_events, "post_events": post_events, "wall_s": round(time.time() - t0, 1),
    }
    clv.write_json(path, res)
    g.beat(1, 1, force=True, wall_s=res["wall_s"])
    on_gpu = c.device.type == "cuda"
    del dev, c
    if on_gpu:
        torch.cuda.empty_cache()
    return res


def _safe_app2c(job):
    try:
        return eval_app2c(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def score_app2c(rows: dict, refl_base: dict | None, seeds: tuple[int, ...]) -> dict:
    if any(rows.get((arm, sk, sd)) is None for arm in ARMS for sk in (0, 1) for sd in seeds):
        return {"tested": False, "primary_pass": False, "stdp_mechanism_pass": False, "outcome": "incomplete"}
    valid_seeds = tuple(sd for sd in seeds if len(rows[("live_plastic", 0, sd)].get("valid_wells") or []) > 0)
    excluded = [sd for sd in seeds if sd not in valid_seeds]
    use_seeds = valid_seeds if valid_seeds else seeds

    def chip_stats(arm: str, sd: int) -> dict:
        r0, r1 = rows[(arm, 0, sd)], rows[(arm, 1, sd)]
        aucs = {k: [] for k in ("on_dec", "on_a7", "po_dec", "po_a7", "on_raw_a7", "org_on_a7", "org_po_a7")}
        tprs = {k: [] for k in ("tpr10_a7", "tpr15_a7", "tpr15_dec", "po_tpr15_a7", "unsup_tpr15_a7", "unsup_fa15_a7")}
        for r in (r0, r1):
            half = len(r["online_events"]) // 2
            oe_early, oe, pe = r["online_events"][:half], r["online_events"][half:], r["post_events"]
            vw = r.get("valid_wells") or []
            utpr, ufar = A2.unsup_rates(oe_early, oe, 0.15)
            tprs["unsup_tpr15_a7"].append(utpr)
            tprs["unsup_fa15_a7"].append(ufar)
            for tag, evs in (("on", oe), ("po", pe)):
                y = np.array([e["is_dev"] for e in evs], float)
                sc_d = np.array([e["chip_z_dec"] for e in evs], float)
                sc_7 = np.array([e["chip_z_all7"] for e in evs], float)
                aucs[f"{tag}_dec"].append(A2.safe_auc(sc_d, y))
                aucs[f"{tag}_a7"].append(A2.safe_auc(sc_7, y))
                if vw:
                    o7 = [A2.safe_auc(np.array([e["org_z_all7"][w] for e in evs], float), y) for w in vw]
                    aucs[f"org_{tag}_a7"].append(float(np.mean(o7)))
                if tag == "on":
                    sc_r = np.array([sum(e["raw_all7"][w] for w in vw) if vw else 0.0 for e in evs], float)
                    aucs["on_raw_a7"].append(A2.safe_auc(sc_r, y))
                    tprs["tpr10_a7"].append(A2.tpr_at_fa(sc_7, y, 0.10))
                    tprs["tpr15_a7"].append(A2.tpr_at_fa(sc_7, y, 0.15))
                    tprs["tpr15_dec"].append(A2.tpr_at_fa(sc_d, y, 0.15))
                else:
                    tprs["po_tpr15_a7"].append(A2.tpr_at_fa(sc_7, y, 0.15))
        return {
            "on_auc_a7": float(np.mean(aucs["on_a7"])), "on_auc_dec": float(np.mean(aucs["on_dec"])),
            "on_auc_raw_a7": float(np.mean(aucs["on_raw_a7"])), "po_auc_a7": float(np.mean(aucs["po_a7"])),
            "po_auc_dec": float(np.mean(aucs["po_dec"])),
            "org_on_auc_a7": float(np.mean(aucs["org_on_a7"])) if aucs["org_on_a7"] else 0.5,
            "org_po_auc_a7": float(np.mean(aucs["org_po_a7"])) if aucs["org_po_a7"] else 0.5,
            "tpr10_a7": float(np.mean(tprs["tpr10_a7"])), "tpr15_a7": float(np.mean(tprs["tpr15_a7"])),
            "tpr15_dec": float(np.mean(tprs["tpr15_dec"])), "po_tpr15_a7": float(np.mean(tprs["po_tpr15_a7"])),
            "unsup_tpr15_a7": float(np.mean(tprs["unsup_tpr15_a7"])),
            "unsup_fa15_a7": float(np.mean(tprs["unsup_fa15_a7"])),
            "reflex_full": 0.5 * (r0["reflex_full"] + r1["reflex_full"]),
            "reflex_mean_s": 0.5 * (r0["reflex_mean_s"] + r1["reflex_mean_s"]),
        }

    by_arm = {arm: [chip_stats(arm, sd) for sd in use_seeds] for arm in ARMS}
    agg = {}
    for arm in ARMS:
        ms = by_arm[arm]
        ws = [rows[(arm, sk, sd)]["weights"] for sk in (0, 1) for sd in use_seeds]
        ex = [bool(rows[(arm, sk, sd)].get("exc_exact_unchanged")) for sk in (0, 1) for sd in seeds]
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
            "per_chip_reflex_s": [round(x["reflex_mean_s"], 2) for x in ms],
            "exc_exact_unchanged_all": bool(all(ex)),
            "weights": {"ee_gt10": round(float(np.mean([w["ee_gt10"] for w in ws])), 4),
                        "ee_ratio": round(float(np.mean([w["ee_ratio"] for w in ws])), 4),
                        "ie_ratio": round(float(np.mean([w["ie_ratio"] for w in ws])), 4),
                        "ie_p99": round(float(max(w["ie_p99"] for w in ws)), 2)},
        }

    def cmp(metric: str, a_name: str, b_name: str) -> dict:
        a_v = np.asarray([x[metric] for x in by_arm[a_name]], float)
        b_v = np.asarray([x[metric] for x in by_arm[b_name]], float)
        return paired_ttest_2s(a_v - b_v)

    ctrls = ("stdp_off", "frozen", "dead")
    runaways = sum(int(bool(rows[(arm, sk, sd)].get("runaway"))) for arm in ARMS for sk in (0, 1) for sd in seeds)
    vs_on_a7 = {c_: cmp("on_auc_a7", "live_plastic", c_) for c_ in ctrls}
    vs_on_dec = {c_: cmp("on_auc_dec", "live_plastic", c_) for c_ in ctrls}
    vs_po_a7 = {c_: cmp("po_auc_a7", "live_plastic", c_) for c_ in ctrls}
    vs_po_dec = {c_: cmp("po_auc_dec", "live_plastic", c_) for c_ in ctrls}
    vs_tpr15 = {c_: cmp("tpr15_a7", "live_plastic", c_) for c_ in ctrls}
    vs_refl_full = {c_: cmp("reflex_full", "live_plastic", c_) for c_ in ctrls}
    vs_refl_s = {c_: cmp("reflex_mean_s", "live_plastic", c_) for c_ in ctrls}
    stdp_off_vs_frozen = {
        "on_auc_a7": cmp("on_auc_a7", "stdp_off", "frozen"),
        "po_auc_a7": cmp("po_auc_a7", "stdp_off", "frozen"),
        "tpr15_a7": cmp("tpr15_a7", "stdp_off", "frozen"),
    }
    lp = agg["live_plastic"]
    primary_ok = bool(
        runaways == 0 and len(valid_seeds) >= 2
        and all(vs_on_a7[c_]["diff"] > 0 and vs_on_a7[c_]["p_2s"] < 0.05 for c_ in ("frozen", "dead"))
    )
    stdp_exc_ok = bool(agg["stdp_off"]["exc_exact_unchanged_all"])
    mech_ok = bool(primary_ok and stdp_exc_ok and vs_on_a7["stdp_off"]["diff"] > 0 and vs_on_a7["stdp_off"]["p_2s"] < 0.05)
    outcome = "2A_primary_and_stdp" if mech_ok else ("2B_primary_non_stdp" if primary_ok else "2C_primary_miss")
    return {
        "tested": True, "outcome": outcome, "primary_pass": primary_ok, "stdp_mechanism_pass": mech_ok,
        "stdp_off_exc_unchanged_all": stdp_exc_ok, "legacy_bar_065": bool(lp["on_auc_a7"] >= 0.65),
        "runaways": runaways, "n_chips_used": len(valid_seeds), "valid_seeds": list(valid_seeds),
        "excluded_zero_quad_chips": excluded, "stim_null_auc": 0.5,
        "reflex_baselines": (refl_base or {}).get("baselines"), "by_arm": agg,
        "vs_on_auc_a7": vs_on_a7, "vs_on_auc_dec": vs_on_dec,
        "vs_po_auc_a7": vs_po_a7, "vs_po_auc_dec": vs_po_dec,
        "vs_tpr15_a7": vs_tpr15, "vs_reflex_full": vs_refl_full, "vs_reflex_s": vs_refl_s,
        "stdp_off_vs_frozen": stdp_off_vs_frozen,
        "ensemble_boost_on_a7": round(lp["on_auc_a7"] - lp["org_on_auc_a7"], 4),
        "ensemble_boost_po_a7": round(lp["po_auc_a7"] - lp["org_po_auc_a7"], 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/app2_confirm_v2")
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

    def map_ready(sd: int) -> bool:
        st = S2B.map_stem_p(ARM_NAME, ARM_PARAMS, sd, pz_map, model)
        dst = out / "jobs"
        return all((dst / f"{st}{e}").exists() for e in (".json", ".rest_raw.npy"))

    def save_now():
        all_rows, quads_out = [], {}
        for sd in seeds:
            mr = load_json(S2B.map_stem_p(ARM_NAME, ARM_PARAMS, sd, pz_map, model))
            if mr:
                all_rows.append(mr)
                quads_out[str(sd)] = sum(q is not None for q in mr.get("quads", []))
        rb = load_json(A2.stem_reflex(seeds, pz))
        if rb:
            all_rows.append(rb)
        rows = {}
        for arm in ARMS:
            for sk in (0, 1):
                for sd in seeds:
                    r = load_json(stem_app2c(arm, sk, sd, pz, model))
                    rows[(arm, sk, sd)] = r
                    if r:
                        all_rows.append(r)
        res = score_app2c(rows, rb, seeds)
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        summary = {
            "rule": RULE, "arm": ARM_NAME, "params": ARM_PARAMS, "plast": PLAST_CFG,
            "plast_stdp_off": PLAST_STDP_OFF, "seeds": list(seeds), "proto": {"map": pz_map, "app2": pz},
            "gpu_h": gpu_h, "used_h": uh, "quads": quads_out, "usable_organoids": sum(quads_out.values()),
            "total_organoids": 4 * len(seeds), "result": res,
            "primary_pass": bool(res.get("primary_pass")),
            "stdp_mechanism_pass": bool(res.get("stdp_mechanism_pass")),
            "outcome": res.get("outcome"),
        }
        clv.write_json(out / "app2_confirm.json", summary)
        return summary

    if not a.score_only:
        map_jobs = [(ARM_NAME, ARM_PARAMS, sd, pz_map, model, str(out)) for sd in seeds if not map_ready(sd)]
        run_and_budget(S2B._safe_map_p, map_jobs)
        rb = A2.eval_reflex_baselines(seeds, pz, out)
        used_h = S1.add_budget(out, [rb])
        save_now()
        for sd in seeds:
            for arm in ARMS:
                for sk in (0, 1):
                    if not a.smoke and used_h >= BUDGET_H:
                        break
                    run_and_budget(_safe_app2c, [(arm, sk, sd, pz, pz_map, model, str(out))])
                    save_now()

    summary = save_now()
    ba = (summary["result"].get("by_arm") or {})
    print(json.dumps({
        "outcome": summary["outcome"], "primary_pass": summary["primary_pass"],
        "stdp_mechanism_pass": summary["stdp_mechanism_pass"], "gpu_h": summary["gpu_h"],
        "used_h": summary["used_h"], "usable_organoids": f"{summary['usable_organoids']}/{summary['total_organoids']}",
        "on_auc_a7": {k: (ba.get(k) or {}).get("on_auc_a7") for k in ARMS},
        "po_auc_a7": {k: (ba.get(k) or {}).get("po_auc_a7") for k in ARMS},
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()
