from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import signal
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cluster_screen as C  # noqa: E402
import drift_organoid as D  # noqa: E402
import fit_organoid as F  # noqa: E402
import footprint_check as FC  # noqa: E402
import locality_screen as L  # noqa: E402
import structure_organoid as S  # noqa: E402
import structure_screen as SS  # noqa: E402
import twin_card as TC  # noqa: E402

ROOT = SS.ROOT
DOME = {"dome_um": SS.DOME_UM}
SUB = {"modules": 2, "module_link": 0.01}
CLUMPS = {share: {"clump_share": share, "clumps": 8, "clump_um": 25.0} for share in (0.5, 0.8)}
ARMS = {"dome_sub": DOME | SUB, "dome_sub_clumps50": DOME | SUB | CLUMPS[0.5], "dome_sub_clumps80": DOME | SUB | CLUMPS[0.8]}
PIECES = {"sub": ("cluster_screen/clusters.json", "modules"), "clumps50": ("cluster_screen/clusters.json", "clump50"),
          "clumps80": ("cluster_screen/clusters.json", "clump80"), "dome": ("structure_screen/structure.json", "dome")}
RULE = dict(arms="on the 1x model (F-locality's control: r059_04, 12,519 neurons, 3 closed groups, axon pulse 12 um, recovery 0.3 s), "
                 "everything else fixed: dome_sub = the dome 250 um high (F-structure-screen) with 2 sub-groups per group joined at "
                 "0.01 (F-clusters); dome_sub_clumps50 and dome_sub_clumps80 add F-clusters' clumps holding 50% or 80% of the neurons "
                 "(8 clumps of 25 um); a clumped neuron in the dome keeps its relative height in the tissue column",
            pilot=SS.RULE["pilot"].replace("; real_half replaces real only if real fails and real_half goes on", ""),
            main="every arm that goes on, seeds 0-1, the card protocol (fs369's sweep and rested single pulses), against F-locality's control",
            card=L.RULE["card"],
            passes="an arm passes the card and its end electrodes in the main run are not edge-like",
            adds="else an arm's quiet rows pass the card (at most 1 quiet miss, none unread) while a pulse row moves (its distance "
                 "outside the band at most half the control's, or inside) and its end electrodes are not edge-like: the gains of "
                 "the pieces add",
            answer="passes / adds / no, in that order; ties go to the arm listed first (dome_sub, dome_sub_clumps50, dome_sub_clumps80)",
            report="beside the arms, scored the same way from their stored runs: the pieces alone (sub-groups, clumps 50% and 80% from "
                   "F-clusters, the dome from F-structure-screen); ring percentiles, neurons each electrode hears, events by electrodes "
                   "reached, warm-up and the top electrode's share of leads, firing inside bursts, wall time; which structure the "
                   "refit starts from is the user's call")


def preflight(base: dict) -> dict:
    from biocompute.culture.network import OrganoidCulture, make_config

    out = {}
    for arm, ch in ARMS.items():
        culture, _ = F.configs_of(SS.params_of(ch, base))
        if any(culture.get(k) != v for k, v in ch.items()):
            raise SystemExit(f"GUARD FAIL: {arm}'s settings do not reach the culture")
        c = OrganoidCulture(make_config("fs_organoid", **(culture | D.SMOKE_MODEL | {"n_neurons": 2000, "wells": 1})))
        out[arm] = {"z_max_um": round(float(c.pos[:, 2].max()), 1), "inside": round(float(c._inside(c.pos).float().mean()), 4),
                    "modules": len(c.module.unique()), "clumped": round(float((c.clump >= 0).float().mean()), 3)}
        want = ch.get("clump_share", 0.0)
        if out[arm]["inside"] < 1 or out[arm]["z_max_um"] <= 150.0 or out[arm]["modules"] != 2 * culture["groups"] \
                or abs(out[arm]["clumped"] - want) > 0.01:
            raise SystemExit(f"GUARD FAIL: {arm}'s positions do not show its structure: {out[arm]}")
    return out


def pilot_score(jobs: list, out: Path, smoke: bool) -> dict:
    reads, repeats = SS.pilot_reads(jobs, out, smoke)
    picks = [a for a in ARMS if SS.goes_on(reads[a])]
    fallback = [] if picks or not smoke else [next(iter(ARMS))]
    return {"question": "Which combinations keep the quiet rows inside and the end electrodes covered?", "rule": RULE["pilot"],
            "arms": ARMS, "reads": reads, "control_repeats_locality": repeats, "picks": picks or fallback,
            "smoke_fallback": fallback or None}


def quiet_pass(v: dict, r=TC.RULE) -> bool:
    return len(v["missed"]["quiet"]) <= r["quiet_misses"] and not set(TC.must_rows("quiet")) & set(v["unread"])


def answer(arms: dict, bands: dict, order: list) -> dict:
    c = L.against_control(arms, bands, order)
    pulse = set(TC.must_rows("pulse"))
    covered = [a for a in order if not SS.edge_like(arms[a]["footprint"])]
    passes = [a for a in covered if arms[a]["verdict"]["pass"]]
    adds = [a for a in covered if quiet_pass(arms[a]["verdict"]) and set(c["moves"][a]) & pulse]
    kind, best = next(((k, v[0]) for k, v in (("passes", passes), ("adds", adds)) if v), ("no", None))
    return {"answer": kind, "arm": best, "passes": passes, "adds": adds, "quiet_pass": [a for a in order if quiet_pass(arms[a]["verdict"])],
            "card_passes": c["passes"], "edge_like": [a for a in order if a not in covered]} | {k: c[k] for k in ("moves", "flags", "distance_in_band_widths")}


def pieces(quiet_s: float, gaps: tuple, bands: dict, heard: dict | None) -> dict:
    out = {}
    for name, (res, arm) in PIECES.items():
        v = json.loads((ROOT / "outputs" / res).read_text())["arms"][arm]
        npz = [ROOT / "outputs" / r.split("/")[0] / "jobs" / f"{r.split('/')[1]}.npz" for r in v["runs"]]
        out[name] = SS.arm_of(npz, v["changes"], quiet_s, gaps, bands, heard)
    return out


def main_score(jobs: list, out: Path, pilot: dict, smoke: bool) -> dict:
    pz, rz, sweep, iz = jobs[0][0][3], jobs[0][0][4], jobs[0][0][5], jobs[0][1]
    bands, _, _ = TC.real_side()
    quiet_s, gaps, heard = pz["quiet_s"], (rz["gap_ms"], iz["gap_ms"]), pilot["reads"]["control"]["heard"]
    files = {"control": C.control_npz(smoke, jobs, out)} | {a: [out / "jobs" / f"{C.stem(j)}.npz" for j in jobs if j[0][0] == a]
                                                           for a in dict.fromkeys(j[0][0] for j in jobs) if a != "control"}
    arms = {arm: SS.arm_of(npz, {} if arm == "control" else ARMS[arm], quiet_s, gaps, bands, heard) for arm, npz in files.items()}
    order = [a for a in arms if a != "control"]
    sha = hashlib.sha256(json.dumps(sweep).encode()).hexdigest()[:16]
    real_fp = json.loads((ROOT / "outputs/footprint_check/footprint.json").read_text())
    alone = {} if smoke else pieces(quiet_s, gaps, bands, heard)
    return {"question": "Do the pieces that each moved part of the card add up: the dome, 2 sub-groups per group (quiet rows pass) and "
                        "clumps (pulse rows move), together on the 1x model?",
            "rule": RULE, "card_rule": TC.RULE, "proto": pz, "run": rz, "single": iz, "pilot_picks": pilot["picks"],
            "sweep": {"pulses": len(sweep), "by_charge_pc": {str(q): sweep.count(q) for q in sorted(set(sweep))}, "sha256": sha,
                      "source": "fs369's first whole-array sweep (FinalSpark, confidential): its first pulses at each charge, in order; "
                                "the sequence itself stays local"},
            "real": {f: bands.get(f) for f in TC.must_rows("quiet") + TC.must_rows("pulse") + ["dip", "return", "handoff"]},
            "real_footprint": {d: {k: real_fp[d]["rings"][k]["mean_percentile"] for k in FC.RINGS} for d in ("fs369", "tum")},
            "arms": arms, "pieces": alone, "reading": answer(arms, bands, order),
            "pieces_reading": answer(arms | alone, bands, list(alone)) if alone else None,
            "data": "fs369 (FinalSpark, confidential, research use with citation): bands from its quiet half hours and pulse sessions; "
                    "TU Munich organoids recorded on FinalSpark's Neuroplatform, Zenodo 10.5281/zenodo.22755004 (CC-BY 4.0); "
                    "only pooled values are kept"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/combo_screen")
    ap.add_argument("--workers", type=int, default=3)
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
    shapes = preflight(dict(D.candidates(False))[S.BASE])
    pj = SS.pilot_jobs(a.smoke, out, ARMS)
    print(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": a.smoke, "workers": a.workers, "pilot_jobs": len(pj),
                      "preflight": shapes}), flush=True)
    if not a.score_only:
        C.run(pj, a.workers)
    pilot = pilot_score(pj, out, a.smoke)
    (out / "pilot.json").write_text(json.dumps(pilot, indent=1, default=str))
    for k, r in pilot["reads"].items():
        print(f"pilot {k:18s} on={k == 'control' or SS.goes_on(r)} hold={C.holds(r)} shape_read={r['shape_read']} "
              + " ".join(f"{f}={(r['score'][f] or {}).get('value')}" for f in L.HOLD + L.SHAPE)
              + f" ends={r['footprint']['end_pct']} centre={r['footprint']['centre_pct']} heard={r['heard']}", flush=True)
    print(json.dumps({"picks": pilot["picks"], "control_repeats_locality": pilot["control_repeats_locality"]}), flush=True)
    if not a.smoke and pilot["control_repeats_locality"] is not True:
        raise SystemExit("GUARD FAIL: the pilot's control does not repeat F-locality's quiet spikes")
    mj = SS.main_jobs(a.smoke, out, pilot["picks"], ARMS)
    if not [j for j in mj if j[0][0] != "control"]:
        print(json.dumps({"main": "no arm goes on; nothing to run"}), flush=True)
        return
    print(json.dumps({"main_jobs": len(mj), "arms": list(dict.fromkeys(j[0][0] for j in mj))}), flush=True)
    if not a.score_only:
        C.run(mj, a.workers)
    res = main_score(mj, out, pilot, a.smoke)
    (out / "combo.json").write_text(json.dumps(res, indent=1, default=str))
    SS.show(res | {"arms": res["arms"] | res["pieces"]})


if __name__ == "__main__":
    main()
