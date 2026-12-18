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
import public_data_targets as PDT  # noqa: E402
import refit_grouped as RG  # noqa: E402
import stage1_v2 as S1  # noqa: E402
import stage19_v2 as S19  # noqa: E402
import structure_organoid as S  # noqa: E402
import twin_card as TC  # noqa: E402

from biocompute.device import SimulatedBiocomputer  # noqa: E402
from biocompute.runguard import Guard, job_key  # noqa: E402

BUDGET_H = 4.0
M1_BASE = dict(S19.ARMS[1][1])
CONTRAST_OV = dict(
    tonic_exc=0.375,
    amp_d0_um=48.0,
    amp_uv=94.0,
    ib_plat_pa=540.0,
    nmda_ratio=0.28,
    conduction_um_per_ms=80.0,
)
STP_FLAT_OV = dict(
    w_ee_ns=1.95,
    stp_ee_u=0.28,
    stp_ee_rec_ms=220.0,
    w_ie_ns=4.4,
    stp_ie_u=0.28,
    stp_ie_rec_ms=260.0,
)
ARMS_2A = (
    ("a1_contrast", M1_BASE | CONTRAST_OV | dict(stim_mode="axon_p")),
    ("a2_window_axon", M1_BASE | CONTRAST_OV | dict(stim_mode="axon_p", inh_reach_scale=0.55, axon_reach_um=19.5, w_ei_ns=4.2)),
    ("a3_window_stp", M1_BASE | CONTRAST_OV | STP_FLAT_OV
     | dict(stim_mode="axon_p", inh_reach_scale=0.55, axon_reach_um=19.5, w_ei_ns=4.2)),
    ("a4_soma_mod", M1_BASE | CONTRAST_OV | dict(stim_mode="soma_p", inh_reach_scale=0.65, axon_reach_um=82.0, w_ei_ns=4.2)),
    ("a5_soma_stp", M1_BASE | CONTRAST_OV | STP_FLAT_OV
     | dict(stim_mode="soma_p", inh_reach_scale=0.65, axon_reach_um=86.0, w_ei_ns=4.2, w_ee_ns=2.00,
            stp_ee_rec_ms=200.0, tau_adapt_ms=260.0, adapt_exc_ns=1.05)),
    ("a6_axon_strong", M1_BASE | CONTRAST_OV | STP_FLAT_OV
     | dict(stim_mode="axon_p", tonic_exc=0.370, amp_d0_um=50.0, amp_uv=98.0, ib_plat_pa=560.0, nmda_ratio=0.30,
            conduction_um_per_ms=75.0, inh_reach_scale=0.55, axon_reach_um=21.0, w_ei_ns=4.2, w_ee_ns=2.05,
            stp_ee_rec_ms=200.0, w_ie_ns=4.3, tau_adapt_ms=280.0, adapt_exc_ns=1.05)),
)
PROTO_CAL = dict(warm_s=20.0, quiet_s=120.0, chunk_ms=1000.0, max_probes=4, bm_lo=1.0, bm_hi=3.0, rate_hi=3.5)
SMOKE_CAL = dict(warm_s=1.0, quiet_s=4.0, chunk_ms=500.0, max_probes=1, bm_lo=0.0, bm_hi=99.0, rate_hi=99.0)
RULE = dict(
    base="m1_r155 (Stage 1.9 winner: 14/19 s0, 12/19 s1, 13/19 pooled; same=0.203/0.382, single=0.131, burst_hz=28.5, "
         "rise_ms=12.5, within=0.355, bursts_min=4.05)",
    hypotheses="6 structured arms on seed=0 (calibrating only ib_gn_thr into 1.0-3.0 bursts/min, then freezing params for "
               "top-2 confirmation on seed=1 with ZERO retuning; seeds 2-3 & TU Munich untouched): "
               "1) burst/rest contrast (tonic_exc down + heard 12->28-33 + brighter/slower IB bursts); "
               "2) Pouille-Scanziani 14-50 ms feedforward window (inh_reach_scale=0.55-0.65, comparing axon_p vs soma_p); "
               "3) flat 200-1000 ms E/I STP (matching PV->E and E->E depression via stp_ee_u=0.28, stp_ie_u=0.28 at matched w*u)",
    go_gate="at least 1 top-2 arm clears on pooled seeds 0-1 (with core_ok=True and reply_ok=True on BOTH seed=0 and seed=1): "
            "same_fast>=0.85, same_slow>=1.00, other_fast<=0.161, other_slow<=0.129, rest_ratio<=3.088, wires>=0.50, "
            "burst_hz>=33.92, single<=0.115, local_share>=0.741, e014<0.25, and >=15/19 must rows inside",
    cap_h=BUDGET_H,
)


def cal_stem(name: str, params: dict, pcal: dict, model: dict) -> str:
    return job_key(f"s2a_cal_{name}", {"params": params, "cal": pcal, "model": model})


def card_stem(name: str, params: dict, seed: int, pz: dict, sweep: list, replay: list, model: dict) -> str:
    return job_key(f"s2a_card_{name}_s{seed}",
                   {"params": params, "seed": seed, "proto": pz, "sweep": sweep, "replay_n": len(replay), "model": model})


def quiet_probe_stats(params: dict, seed: int, pcal: dict, model: dict, g: Guard, stem: str, tag: str) -> dict:
    ccfg, mcfg = S19.configs_of(params, wells=4, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg)
    for _ in range(max(1, int(round(pcal["warm_s"] * 1000.0 / pcal["chunk_ms"])))):
        dev.step(pcal["chunk_ms"])
    tq, cq, counts, _ = S1.step_collect(dev, pcal["quiet_s"], pcal["chunk_ms"], g, stem, tag)
    bms, rts = [], []
    for w in range(4):
        m = (cq >= 8 * w) & (cq < 8 * w + 8)
        st = PDT.spike_stats(tq[m] / 1000.0, cq[m] - 8 * w, pcal["quiet_s"], 8)
        bms.append(float(st.get("burst_rate_per_min") or 0.0))
        rts.append(float(st.get("rate_hz_median") or 0.0))
    eq = dev.culture.firing_quantiles(counts, pcal["quiet_s"])["exc"]
    on_gpu = dev.culture.device.type == "cuda"
    del dev
    if on_gpu:
        torch.cuda.empty_cache()
    return {"ib_gn_thr": round(float(params["ib_gn_thr"]), 6), "bm_med": round(float(np.median(bms)), 3),
            "bm_wells": [round(x, 3) for x in bms], "rate_med": round(float(np.median(rts)), 3),
            "exc_med": eq["median"]}


def eval_cal(job: tuple) -> dict:
    name, base_params, pcal, model, out = job
    st = cal_stem(name, base_params, pcal, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"s2acal:{name}", Path(out) / "heartbeat")
    thr = float(base_params["ib_gn_thr"])
    lo_thr, hi_thr = None, None
    probes = []
    for k in range(pcal["max_probes"]):
        if clv.stop_requested():
            raise clv.Stopped(f"{st} at probe {k}")
        pr = quiet_probe_stats(dict(base_params) | {"ib_gn_thr": thr}, 0, pcal, model, g, st, f"cal{k}")
        probes.append(pr)
        bm, rt = pr["bm_med"], pr["rate_med"]
        if pcal["bm_lo"] <= bm <= pcal["bm_hi"] and rt <= pcal["rate_hi"]:
            break
        if bm < pcal["bm_lo"]:
            hi_thr = thr if hi_thr is None else min(hi_thr, thr)
            thr = 0.5 * (lo_thr + hi_thr) if lo_thr is not None else max(thr * 0.72, 0.005)
        else:
            lo_thr = thr if lo_thr is None else max(lo_thr, thr)
            thr = 0.5 * (lo_thr + hi_thr) if hi_thr is not None else thr * 1.32
    target_bm = 0.5 * (pcal["bm_lo"] + pcal["bm_hi"])
    best = min(probes, key=lambda x: (0 if (pcal["bm_lo"] <= x["bm_med"] <= pcal["bm_hi"] and x["rate_med"] <= pcal["rate_hi"]) else 1,
                                      abs(x["bm_med"] - target_bm) + max(0.0, x["rate_med"] - pcal["rate_hi"]) * 2.0))
    res = {"kind": "cal", "name": name, "stem": st, "ib_gn_thr": best["ib_gn_thr"], "best": best, "probes": probes,
           "params": dict(base_params) | {"ib_gn_thr": best["ib_gn_thr"]}, "wall_s": round(time.time() - t0, 1)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(path)
    g.beat(1, 1, force=True, wall_s=res["wall_s"])
    return res


def _safe_cal(job):
    try:
        return eval_cal(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def eval_card_2a(job: tuple) -> dict:
    name, params, seed, pz, sweep, replay, model, out = job
    st = card_stem(name, params, seed, pz, sweep, replay, model)
    path = Path(out) / "jobs" / f"{st}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"s2ac:{name}:s{seed}", Path(out) / "heartbeat")
    ccfg, mcfg = S19.configs_of(params, wells=4, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg, keep_raster=True)
    for _ in range(max(1, int(round(pz["warm_s"] * 1000.0 / pz["chunk_ms"])))):
        dev.step(pz["chunk_ms"])
    tq, cq, counts, _ = S1.step_collect(dev, pz["quiet_s"], pz["chunk_ms"], g, st, "quiet")
    quant = dev.culture.firing_quantiles(counts, pz["quiet_s"])
    sw_ev = [(list(range(8)), float(q)) for q in sweep]
    ts, cs, st_s, _, q_s, nb_s, _ = S1.deliver_v2(dev, sw_ev, pz["pause_s"], pz["gap_ms"], pz["pulse_gap_ms"],
                                                  pz["chunk_ms"], g, st, "sweep")
    sg_ev = [([k % 8], float(pz["single_pc"])) for k in range(pz["single_n"])]
    t1, c1, st_1, e_1, q_1, nb_1, _ = S1.deliver_v2(dev, sg_ev, pz["pause_s"], pz["gap_ms"], pz["pulse_gap_ms"],
                                                    pz["chunk_ms"], g, st, "single")
    rp_pz = {"replay": replay, "replay_pause_s": pz["replay_pause_s"], "replay_tail_ms": pz["replay_tail_ms"],
             "pulse_gap_ms": pz["pulse_gap_ms"]}
    tr, cr, st_r, e_r, q_r, _, _ = S.run_replay(dev, rp_pz, None, g, st)
    jobs_dir = Path(out) / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(jobs_dir / f"{st}.npz", quiet_t_ms=tq, quiet_ch=cq, sweep_t_ms=ts, sweep_ch=cs,
                        sweep_start_ms=float(st_s[0]) if len(st_s) else 0.0, stim_ms=st_s, charges=q_s)
    np.savez_compressed(jobs_dir / f"{st}.single.npz", single_t_ms=t1, single_ch=c1, single_stim_ms=st_1,
                        single_e=e_1, single_charges=q_1)
    np.savez_compressed(jobs_dir / f"{st}.replay.npz", replay_t_ms=tr, replay_ch=cr, replay_stim_ms=st_r,
                        replay_e=e_r, replay_q=q_r)
    nreply = {"all8": S1.summarize_nbins(nb_s, q_s), "single": S1.summarize_nbins(nb_1, q_1)}
    res = {"kind": "card", "name": name, "stem": st, "params": params, "seed": seed, "quantiles": quant,
           "neuron_reply": nreply, "wall_s": round(time.time() - t0, 1)}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(path)
    g.beat(1, 1, force=True, wall_s=res["wall_s"])
    on_gpu = dev.culture.device.type == "cuda"
    del dev
    if on_gpu:
        torch.cuda.empty_cache()
    return res


def _safe_card_2a(job):
    try:
        return eval_card_2a(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def card_val(card: dict, key: str, default: float = 0.0) -> float:
    cell = (card.get("score") or {}).get(key)
    return float(cell["value"]) if cell and cell.get("value") is not None else default


def rank_s0(card: dict) -> tuple:
    inv = card.get("invariants") or {}
    v = card.get("verdict") or {}
    sf = card_val(card, "same_fast", -1.0)
    ss = card_val(card, "same_slow", -1.0)
    sg = card_val(card, "single", 1.0)
    bhz = card_val(card, "burst_hz", 0.0)
    snr_ok = int(sf >= 0.85 and ss >= 1.0)
    return (int(bool(inv.get("core_ok")) and bool(card.get("reply_ok"))), snr_ok, int(v.get("inside", 0)),
            int(inv.get("passed", 0)), min(sf, 1.5) + min(ss, 1.5) - 2.0 * max(0.0, sg - 0.107) + 0.01 * min(bhz, 65.0))


def go_gate_check(c0: dict | None, c1: dict | None, cp: dict | None) -> dict:
    if not c0 or not c1 or not cp:
        return {"tested": False, "pass": False}
    inv0, inv1, invp = c0.get("invariants") or {}, c1.get("invariants") or {}, cp.get("invariants") or {}
    e014 = float((((cp.get("neuron_reply") or {}).get("all8") or {}).get("large") or {}).get("e_frac_0_14", 1.0))
    sf = card_val(cp, "same_fast", -1.0)
    ss = card_val(cp, "same_slow", -1.0)
    of = card_val(cp, "other_fast", 9.0)
    os_ = card_val(cp, "other_slow", 9.0)
    rr = card_val(cp, "rest_ratio", 99.0)
    wr = card_val(cp, "wires", 0.0)
    bhz = card_val(cp, "burst_hz", 0.0)
    sg = card_val(cp, "single", 1.0)
    lsh = card_val(cp, "local_share", 0.0)
    inside = int((cp.get("verdict") or {}).get("inside", 0))
    checks = {
        "core_both": bool(inv0.get("core_ok") and inv1.get("core_ok")),
        "reply_both": bool(c0.get("reply_ok") and c1.get("reply_ok")),
        "same_fast": sf >= 0.85,
        "same_slow": ss >= 1.00,
        "other": of <= 0.161 and os_ <= 0.129,
        "rest_ratio": 0.831 <= rr <= 3.088,
        "wires": wr >= 0.50,
        "burst_hz": bhz >= 33.92,
        "single": sg <= 0.115,
        "local_share": lsh >= 0.741,
        "e014": e014 < 0.25,
        "inside_15": inside >= 15,
    }
    return {"tested": True, "pass": all(checks.values()), "checks": checks,
            "pooled_key": {"inside": inside, "same_fast": sf, "same_slow": ss, "rest_ratio": rr, "wires": wr,
                           "burst_hz": bhz, "rise_ms": card_val(cp, "rise_ms", 0.0), "within": card_val(cp, "within", 0.0),
                           "single": sg, "small_all8": card_val(cp, "small_all8", 1.0),
                           "large_all8": card_val(cp, "large_all8", 0.0), "local_share": lsh, "e014": round(e014, 4),
                           "inv_pooled": int(invp.get("passed", 0))}}


def compact_card(card: dict) -> dict:
    sc = card.get("score") or {}
    v = card.get("verdict") or {}
    inv = card.get("invariants") or {}
    return {
        "inside": v.get("inside", 0), "of": v.get("of", 19), "missed": v.get("missed"), "unread": v.get("unread"),
        "core_ok": bool(inv.get("core_ok")), "inv_passed": inv.get("passed", 0), "inv_checks": inv.get("checks"),
        "reply_ok": bool(card.get("reply_ok")),
        "vals": {k: sc[k]["value"] for k in sc if sc[k].get("value") is not None},
        "in_band": {k: sc[k].get("in") for k in sc if "in" in sc[k]},
        "quantiles": card.get("quantiles"), "neuron_reply": card.get("neuron_reply"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/stage2a_scout_v2")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--top-k", type=int, default=2)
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
    pcal = dict(SMOKE_CAL) if a.smoke else dict(PROTO_CAL)
    pz = dict(S1.SMOKE_1B_CARD) if a.smoke else dict(S1.PROTO_1B_CARD)
    arms = ARMS_2A[:1] if a.smoke else ARMS_2A
    top_k = 1 if a.smoke else a.top_k
    sweep = [80, 160, 300, 450] if a.smoke else S.real_sweep(pz["per_charge"])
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
        p = out / "jobs" / f"{cal_stem(nm, base_p, pcal, model)}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def load_card(nm, params, sd):
        p = out / "jobs" / f"{card_stem(nm, params, sd, pz, sweep, replay, model)}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def save_now(top_names: list[str]):
        cals, cards_out, gates = {}, {}, {}
        all_rows = []
        for nm, base_p in arms:
            cr = load_cal(nm, base_p)
            if cr is None:
                continue
            all_rows.append(cr)
            cals[nm] = {"ib_gn_thr": cr["ib_gn_thr"], "best": cr["best"], "n_probes": len(cr["probes"]),
                        "wall_s": cr["wall_s"]}
            params = cr["params"]
            r0 = load_card(nm, params, 0)
            r1 = load_card(nm, params, 1)
            c0 = S19.score_card_group([r0], out, pz, bands) if r0 else None
            c1 = S19.score_card_group([r1], out, pz, bands) if r1 else None
            cp = S19.score_card_group([r0, r1], out, pz, bands) if (r0 and r1) else None
            if r0:
                all_rows.append(r0)
            if r1:
                all_rows.append(r1)
            cards_out[nm] = {
                "params": params,
                "seed0": compact_card(c0) if c0 else None,
                "seed1": compact_card(c1) if c1 else None,
                "pooled": compact_card(cp) if cp else None,
            }
            gates[nm] = go_gate_check(c0, c1, cp)
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        winners = [nm for nm, g in gates.items() if g.get("pass")]
        summary = {
            "rule": RULE, "arms": [nm for nm, _ in arms], "top_seed1": top_names,
            "proto": {"cal": pcal, "card": pz}, "gpu_h": gpu_h, "used_h": uh,
            "calibrations": cals, "cards": cards_out, "go_gate": gates,
            "verdict": {"go_stage2b": bool(winners), "winners": winners},
        }
        (out / "stage2a_scout.json").write_text(json.dumps(summary, indent=1))
        return summary

    if not a.score_only:
        for nm, base_p in arms:
            if not a.smoke and used_h >= BUDGET_H:
                break
            run_and_budget(_safe_cal, [(nm, base_p, pcal, model, str(out))])
            cr = load_cal(nm, base_p)
            if cr is not None and (a.smoke or used_h < BUDGET_H):
                run_and_budget(_safe_card_2a, [(nm, cr["params"], 0, pz, sweep, replay, model, str(out))])
            save_now([])

    ranked = []
    for nm, base_p in arms:
        cr = load_cal(nm, base_p)
        if cr is None:
            continue
        r0 = load_card(nm, cr["params"], 0)
        if r0 is None:
            continue
        c0 = S19.score_card_group([r0], out, pz, bands)
        ranked.append((rank_s0(c0), nm, cr["params"]))
    ranked.sort(reverse=True)
    top_pick = ranked[:top_k]
    top_names = [nm for _, nm, _ in top_pick]

    if not a.score_only:
        for _, nm, params in top_pick:
            if not a.smoke and used_h >= BUDGET_H:
                break
            run_and_budget(_safe_card_2a, [(nm, params, 1, pz, sweep, replay, model, str(out))])
            save_now(top_names)

    summary = save_now(top_names)
    print(json.dumps({"gpu_h": summary["gpu_h"], "top_seed1": summary["top_seed1"], "verdict": summary["verdict"]}, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
