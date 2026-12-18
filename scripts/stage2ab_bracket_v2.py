from __future__ import annotations

import argparse
import json
import shutil
import signal
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refit_grouped as RG  # noqa: E402
import stage1_v2 as S1  # noqa: E402
import stage19_v2 as S19  # noqa: E402
import stage2a_scout_v2 as S2A  # noqa: E402
import structure_organoid as S  # noqa: E402
import twin_card as TC  # noqa: E402

BUDGET_H = 4.2
A6_BASE = dict(S2A.ARMS_2A[5][1])
A2_BASE = dict(S2A.ARMS_2A[1][1])
ARMS_2AB = (
    ("b1_a6_calm", A6_BASE | dict(
        axon_reach_um=19.0, conduction_um_per_ms=90.0, ib_tau_dur_ms=700.0, ib_gn_thr=0.068)),
    ("b2_a6_mid", A6_BASE | dict(
        w_ee_ns=2.00, w_ie_ns=4.45, w_ei_ns=4.0, nmda_ratio=0.28, tau_adapt_ms=300.0, adapt_exc_ns=1.08,
        tonic_exc=0.372, axon_reach_um=19.2, inh_reach_scale=0.55, conduction_um_per_ms=90.0,
        ib_tau_dur_ms=700.0, ib_gn_thr=0.062)),
    ("b3_a6_r182", A6_BASE | dict(
        w_ee_ns=2.02, w_ie_ns=4.35, w_ei_ns=3.9, nmda_ratio=0.28, tau_adapt_ms=300.0, adapt_exc_ns=1.08,
        tonic_exc=0.372, axon_reach_um=18.2, inh_reach_scale=0.58, conduction_um_per_ms=95.0,
        ib_plat_pa=580.0, ib_tau_dur_ms=680.0, ib_gn_thr=0.064)),
    ("b4_a6_bright", A6_BASE | dict(
        w_ee_ns=2.00, w_ie_ns=4.45, w_ei_ns=3.9, nmda_ratio=0.28, tau_adapt_ms=300.0, adapt_exc_ns=1.08,
        tonic_exc=0.358, amp_d0_um=51.0, amp_uv=100.0, axon_reach_um=18.5, inh_reach_scale=0.58,
        conduction_um_per_ms=90.0, ib_plat_pa=620.0, ib_tau_dur_ms=700.0, ib_gn_thr=0.062)),
    ("b5_a6_mild_stp", A6_BASE | dict(
        w_ee_ns=1.82, stp_ee_u=0.32, stp_ee_rec_ms=200.0, w_ie_ns=5.0, stp_ie_u=0.24, stp_ie_rec_ms=240.0,
        w_ei_ns=3.9, nmda_ratio=0.28, tau_adapt_ms=310.0, adapt_exc_ns=1.10, tonic_exc=0.372,
        axon_reach_um=19.0, inh_reach_scale=0.55, conduction_um_per_ms=90.0, ib_plat_pa=570.0,
        ib_tau_dur_ms=700.0, ib_gn_thr=0.062)),
    ("b6_a2_clean", A2_BASE | dict(
        w_ei_ns=3.6, w_ie_ns=6.2, amp_d0_um=50.0, amp_uv=98.0, tonic_exc=0.370, axon_reach_um=18.8,
        inh_reach_scale=0.55, tau_adapt_ms=320.0, adapt_exc_ns=1.12, conduction_um_per_ms=90.0,
        ib_plat_pa=580.0, ib_tau_dur_ms=700.0, ib_gn_thr=0.060)),
)
PROTO_CAL_2AB = dict(warm_s=20.0, quiet_s=120.0, chunk_ms=1000.0, max_probes=5, bm_lo=1.0, bm_hi=2.4, rate_hi=2.7)
RULE = dict(
    base="Stage 2A bracket: a1_contrast (15/19 pooled, 16/19 s1, single=0.037, replies 0.35/0.49) vs a6_axon_strong "
         "(same_fast=1.76*, same_slow=3.14>2.90, wires=1.00*, burst_hz=37.4*, rise=25*, ~15% too hot on e014=0.261 & single=0.194)",
    design="6 surgical axon_p bracket arms (calibrating only ib_gn_thr into 1.0-2.4 bm & rate<=2.7 on seed=0, then freezing "
           "params for full 19-row card on seed=0 and top-2 confirmation on seed=1 with ZERO retuning; seeds 2-3 & TU Munich untouched)",
    go_gate="at least 1 top-2 arm clears on pooled seeds 0-1 (with core_ok=True and reply_ok=True on BOTH seed=0 and seed=1): "
            "same_fast in [0.85, 3.134], same_slow in [1.00, 2.900], other_fast<=0.161, other_slow<=0.129, rest_ratio in "
            "[0.831, 3.088], wires>=0.50, burst_hz>=33.92, single<=0.115, local_share>=0.741, e014<0.25, and >=15/19 must rows inside",
    cap_h=BUDGET_H,
)


def go_gate_2ab(c0: dict | None, c1: dict | None, cp: dict | None) -> dict:
    g = S2A.go_gate_check(c0, c1, cp)
    if not g.get("tested"):
        return g
    pk = g["pooled_key"]
    checks = dict(g["checks"])
    checks["same_fast"] = 0.85 <= pk["same_fast"] <= 3.134
    checks["same_slow"] = 1.00 <= pk["same_slow"] <= 2.900
    strict_card = bool(pk["inside"] >= 16 and pk["single"] <= 0.107 and pk["same_fast"] >= 1.031
                       and pk["same_slow"] >= 1.195 and all(checks.values()))
    return g | {"pass": all(checks.values()), "strict_16_pass": strict_card, "checks": checks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/stage2ab_bracket_v2")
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
    pcal = dict(S2A.SMOKE_CAL) if a.smoke else dict(PROTO_CAL_2AB)
    pz = dict(S1.SMOKE_1B_CARD) if a.smoke else dict(S1.PROTO_1B_CARD)
    arms = ARMS_2AB[:1] if a.smoke else ARMS_2AB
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
        p = out / "jobs" / f"{S2A.cal_stem(nm, base_p, pcal, model)}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def load_card(nm, params, sd):
        p = out / "jobs" / f"{S2A.card_stem(nm, params, sd, pz, sweep, replay, model)}.json"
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
                "seed0": S2A.compact_card(c0) if c0 else None,
                "seed1": S2A.compact_card(c1) if c1 else None,
                "pooled": S2A.compact_card(cp) if cp else None,
            }
            gates[nm] = go_gate_2ab(c0, c1, cp)
        gpu_h = round(sum(float(r.get("wall_s", 0.0)) for r in all_rows) / 3600.0, 3)
        b_path = out / "budget.json"
        uh = round(json.loads(b_path.read_text()).get("gpu_s", 0.0) / 3600.0, 3) if b_path.exists() else gpu_h
        winners = [nm for nm, g in gates.items() if g.get("pass")]
        strict = [nm for nm, g in gates.items() if g.get("strict_16_pass")]
        summary = {
            "rule": RULE, "arms": [nm for nm, _ in arms], "top_seed1": top_names,
            "proto": {"cal": pcal, "card": pz}, "gpu_h": gpu_h, "used_h": uh,
            "calibrations": cals, "cards": cards_out, "go_gate": gates,
            "verdict": {"go_next": bool(winners), "winners": winners, "strict_16_winners": strict},
        }
        (out / "stage2ab_bracket.json").write_text(json.dumps(summary, indent=1))
        return summary

    if not a.score_only:
        for nm, base_p in arms:
            if not a.smoke and used_h >= BUDGET_H:
                break
            run_and_budget(S2A._safe_cal, [(nm, base_p, pcal, model, str(out))])
            cr = load_cal(nm, base_p)
            if cr is not None and (a.smoke or used_h < BUDGET_H):
                run_and_budget(S2A._safe_card_2a, [(nm, cr["params"], 0, pz, sweep, replay, model, str(out))])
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
        ranked.append((S2A.rank_s0(c0), nm, cr["params"]))
    ranked.sort(reverse=True)
    top_pick = ranked[:top_k]
    top_names = [nm for _, nm, _ in top_pick]

    if not a.score_only:
        for _, nm, params in top_pick:
            if not a.smoke and used_h >= BUDGET_H:
                break
            run_and_budget(S2A._safe_card_2a, [(nm, params, 1, pz, sweep, replay, model, str(out))])
            save_now(top_names)

    summary = save_now(top_names)
    print(json.dumps({"gpu_h": summary["gpu_h"], "top_seed1": summary["top_seed1"], "verdict": summary["verdict"]}, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
