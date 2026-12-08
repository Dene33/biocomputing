from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import burst_rise as BR  # noqa: E402
import burst_starts as BS  # noqa: E402
import cluster_screen as C  # noqa: E402
import drift_organoid as D  # noqa: E402
import fit_organoid as F  # noqa: E402
import footprint_check as FC  # noqa: E402
import locality_screen as L  # noqa: E402
import structure_organoid as S  # noqa: E402
import twin_card as TC  # noqa: E402

ROOT = BR.ROOT
SEEDS = (0, 1)
TABLE6 = dict(shell_um=33.768, nuclei=(33, 160, 473, 801, 1032, 1018, 763, 598, 418, 33), ball_shells=8,
              source="Govindan et al. 2021, Supplementary Table 6: DAPI nuclei of one 12-16-week minibrain in 3D shells; the first 8 "
                     "shells reach 270 um, the protocol paper's mean radius (551 um across), so the last two measure where the ball ends")
CELLS = 5300
DOME_UM = 250.0


def core_shells(t=TABLE6) -> tuple:
    r = t["shell_um"] * np.arange(len(t["nuclei"]) + 1)
    per_mm3 = np.array(t["nuclei"]) / (4 / 3 * math.pi * (r[1:] ** 3 - r[:-1] ** 3)) * 1e9
    d = per_mm3[: t["ball_shells"]]
    return tuple(round(float(x), 4) for x in d / d.max())


CORE = core_shells()
HALF = tuple(round(math.sqrt(x), 4) for x in CORE)
ARMS = {"real": {"n_neurons": CELLS, "dome_um": DOME_UM, "density_shells": CORE},
        "fewer": {"n_neurons": CELLS},
        "dome": {"dome_um": DOME_UM},
        "dome_core": {"dome_um": DOME_UM, "density_shells": CORE}}
FALLBACK = {"real": "real_half"}
EXTRA = {"real_half": {"n_neurons": CELLS, "dome_um": DOME_UM, "density_shells": HALF}}
RULE = dict(arms="on the 1x model (F-locality's control: r059_04, 3 closed groups, axon pulse 12 um, recovery 0.3 s), everything else "
                 "fixed: real = 5,300 cells in a dome 250 um high on the same 870 um base with the minibrain's dense core; fewer = "
                 "5,300 cells in today's flat disc; dome = the dome alone; dome_core = dome and core at 12,519 cells; real_half = "
                 "real with half the core-to-rim contrast (square roots), run only as real's fallback; the core: Table 6's "
                 "densities in 8 equal steps of depth, from the point at half the tissue's height (0) to the tissue's surface "
                 "along the same line (1)",
            pilot="seed 0, 30 s warm-up and 10 quiet minutes, the 3 ms rule; an arm goes on if its medians over the 4 organoids "
                  "keep rate, bursts per minute and both correlations inside the card's bands with all four shape rows read in "
                  "at least 3 of the 4 organoids, and its end electrodes are not edge-like (mean percentile above 0.30, "
                  "F-footprint's edge line); real_half replaces real only if real fails and real_half goes on; the control must "
                  "repeat F-locality's quiet spikes bit for bit, so the main run takes F-locality's control",
            main="every arm that goes on, seeds 0-1, the card protocol (fs369's sweep and rested single pulses)",
            card=L.RULE["card"],
            passes="an arm passes the card and its end electrodes in the main run are not edge-like",
            moves="else a pulse row moves (its distance outside the band at most half the control's, or inside) while no quiet "
                  "row flags (inside for the control, outside for the arm)",
            answer="passes / moves / no, in that order; ties go to the arm listed first (real, fewer, dome, dome_core)",
            report="ring percentiles of the electrodes (real ends 53-55th, TU Munich's centre the quietest at 38th), neurons each "
                   "electrode hears, events by electrodes reached, firing inside bursts, wall time")


def changes_of(arm: str) -> dict:
    return ARMS.get(arm) or EXTRA[arm]


def params_of(changes: dict, base: dict) -> dict:
    return L.arm_params("control", base) | {k: list(v) if isinstance(v, tuple) else v for k, v in changes.items()}


def preflight(base: dict) -> dict:
    from biocompute.culture.network import OrganoidCulture, make_config

    out = {}
    for arm in list(ARMS) + list(EXTRA):
        culture, _ = F.configs_of(params_of(changes_of(arm), base))
        if any(culture.get(k) != (list(v) if isinstance(v, tuple) else v) for k, v in changes_of(arm).items()):
            raise SystemExit(f"GUARD FAIL: {arm}'s settings do not reach the culture")
        c = OrganoidCulture(make_config("fs_organoid", **(culture | D.SMOKE_MODEL | {"n_neurons": 2000, "wells": 1})))
        out[arm] = {"z_max_um": round(float(c.pos[:, 2].max()), 1), "inner_half": round(float((c.depth(c.pos) < 0.5).float().mean()), 3)}
        dome, core = "dome_um" in changes_of(arm), "density_shells" in changes_of(arm)
        if dome != (out[arm]["z_max_um"] > 150.0) or core != (out[arm]["inner_half"] > 0.16):
            raise SystemExit(f"GUARD FAIL: {arm}'s positions do not show its shape: {out[arm]}")
    return out


def all_arms() -> dict:
    return {a: changes_of(a) for a in list(ARMS) + list(EXTRA)}


def pilot_jobs(smoke: bool, out: Path, arms: dict | None = None) -> list:
    pz, rz, _, _, model = L.protocol(smoke)
    base = dict(D.candidates(False))[S.BASE]
    rz = rz | {"pause_s": 0.0} if smoke else C.PILOT_RUN
    return [((f"pilot_{a}", params_of(ch, base), 0, pz, rz, [], model, None, out), None)
            for a, ch in ({"control": {}} | (arms or all_arms())).items()]


def main_jobs(smoke: bool, out: Path, picks: list, arms: dict | None = None) -> list:
    pz, rz, iz, sweep, model = L.protocol(smoke)
    base = dict(D.candidates(False))[S.BASE]
    changes = {"control": {}} | (arms or all_arms())
    return [((a, params_of(changes[a], base), s_, pz, rz, sweep, model, None, out), iz)
            for a in (["control"] if smoke else []) + picks for s_ in (SEEDS[:1] if smoke else SEEDS)]


def footprint(npz: list[Path], quiet_s: float, shuffles: int = 2000) -> dict:
    recs = []
    for p in npz:
        z = np.load(p)
        for w in range(4):
            t, ch = TC.organoid_spikes(z, "quiet", w, True)
            recs.append((f"{p.stem}:{w}", FC.rates_of(t, ch, quiet_s)))
    s = FC.summary(recs, FC.ring_of(BR.model_xy()), FC.FOOT | {"shuffles": shuffles})
    return {"end_pct": s["rings"]["end"]["mean_percentile"], "centre_pct": s["rings"]["centre"]["mean_percentile"],
            "end_p": s["end_p"], "rings": s["rings"], "quietest_is_end": s["quietest_is_end"]}


def edge_like(fp: dict, f=FC.FOOT) -> bool:
    return fp["end_pct"] <= f["edge_pct"]


def goes_on(read: dict) -> bool:
    return C.holds(read) and not edge_like(read["footprint"])


def pick(reads: dict) -> list:
    out = []
    for a in ARMS:
        if goes_on(reads[a]):
            out.append(a)
        elif a in FALLBACK and goes_on(reads[FALLBACK[a]]):
            out.append(FALLBACK[a])
    return out


def pilot_reads(jobs: list, out: Path, smoke: bool) -> tuple[dict, bool | None]:
    bands, _, _ = TC.real_side()
    quiet_s = jobs[0][0][3]["quiet_s"]
    reads = {}
    for j in jobs:
        npz = out / "jobs" / f"{C.stem(j)}.npz"
        reads[j[0][0].removeprefix("pilot_")] = C.quiet_read([npz], quiet_s, bands) | {
            "heard": C.heard([C.seen_path(out, C.stem(j))]), "footprint": footprint([npz], quiet_s),
            "wall_s": json.loads(npz.with_suffix(".json").read_text())["wall_s"]}
    ctl = out / "jobs" / f"{C.stem(jobs[0])}.npz"
    return reads, None if smoke else L.repeats_burst_rise(ctl, 0)


def pilot_score(jobs: list, out: Path, smoke: bool) -> dict:
    reads, repeats = pilot_reads(jobs, out, smoke)
    picks = pick({k: v for k, v in reads.items() if k != "control"})
    fallback = [] if picks or not smoke else ["real"]
    return {"question": "Which structure arms keep the quiet rows inside and the end electrodes covered?", "rule": RULE["pilot"],
            "arms": {a: changes_of(a) for a in list(ARMS) + list(EXTRA)}, "table6": TABLE6, "reads": reads,
            "control_repeats_locality": repeats, "picks": picks or fallback, "smoke_fallback": fallback or None}


def answer(arms: dict, bands: dict, order: list) -> dict:
    c = L.against_control(arms, bands, order)
    pulse, quiet = set(TC.must_rows("pulse")), set(TC.must_rows("quiet"))
    passes = [a for a in order if arms[a]["verdict"]["pass"] and not edge_like(arms[a]["footprint"])]
    moved = [a for a in order if set(c["moves"][a]) & pulse and not set(c["flags"][a]) & quiet]
    kind, best = next(((k, v[0]) for k, v in (("passes", passes), ("moves", moved)) if v), ("no", None))
    return {"answer": kind, "arm": best, "passes": passes, "moved": moved, "card_passes": c["passes"],
            "edge_like": [a for a in order if edge_like(arms[a]["footprint"])]} | {k: c[k] for k in ("moves", "flags", "distance_in_band_widths")}


def arm_of(npz: list[Path], changes: dict, quiet_s: float, gaps: tuple, bands: dict, heard_default: dict | None) -> dict:
    rows = [json.loads(p.with_suffix(".json").read_text()) for p in npz]
    card = TC.model_card(npz, [p.with_name(f"{p.stem}.single.npz") for p in npz], quiet_s, gaps, bands)
    return {"changes": changes, "runs": [f"{p.parent.parent.name}/{p.stem}" for p in npz],
            "seeds": [r["seed"] for r in rows], "wall_s": [r["wall_s"] for r in rows], "electrode_hz": [r["electrode_hz"] for r in rows],
            "heard": C.heard([C.seen_path(p.parent.parent, p.stem) for p in npz]) or heard_default,
            "footprint": footprint(npz, quiet_s), "events": BS.summary(BS.model_rows(npz, quiet_s))} | card


def main_score(jobs: list, out: Path, pilot: dict, smoke: bool) -> dict:
    pz, rz, sweep, iz = jobs[0][0][3], jobs[0][0][4], jobs[0][0][5], jobs[0][1]
    bands, _, _ = TC.real_side()
    quiet_s, gaps = pz["quiet_s"], (rz["gap_ms"], iz["gap_ms"])
    files = {"control": C.control_npz(smoke, jobs, out)} | {a: [out / "jobs" / f"{C.stem(j)}.npz" for j in jobs if j[0][0] == a]
                                                           for a in dict.fromkeys(j[0][0] for j in jobs) if a != "control"}
    arms = {arm: arm_of(npz, {} if arm == "control" else changes_of(arm), quiet_s, gaps, bands, pilot["reads"]["control"]["heard"])
            for arm, npz in files.items()}
    order = [a for a in arms if a != "control"]
    sha = hashlib.sha256(json.dumps(sweep).encode()).hexdigest()[:16]
    real_fp = json.loads((ROOT / "outputs/footprint_check/footprint.json").read_text())
    return {"question": "Does the real organoid's structure (about 5,300 cells, a dome on the electrodes, a dense core) bring the model "
                        "inside the real range, above all the pulse rows, while the quiet rows hold and the end electrodes stay covered?",
            "rule": RULE, "table6": TABLE6, "core_shells": CORE, "half_shells": HALF, "card_rule": TC.RULE, "proto": pz, "run": rz,
            "single": iz, "pilot_picks": pilot["picks"],
            "sweep": {"pulses": len(sweep), "by_charge_pc": {str(q): sweep.count(q) for q in sorted(set(sweep))}, "sha256": sha,
                      "source": "fs369's first whole-array sweep (FinalSpark, confidential): its first pulses at each charge, in order; "
                                "the sequence itself stays local"},
            "real": {f: bands.get(f) for f in TC.must_rows("quiet") + TC.must_rows("pulse") + ["dip", "return", "handoff"]},
            "real_footprint": {d: {k: real_fp[d]["rings"][k]["mean_percentile"] for k in FC.RINGS} for d in ("fs369", "tum")},
            "arms": arms, "reading": answer(arms, bands, order),
            "data": "fs369 (FinalSpark, confidential, research use with citation): bands from its quiet half hours and pulse sessions; "
                    "TU Munich organoids recorded on FinalSpark's Neuroplatform, Zenodo 10.5281/zenodo.22755004 (CC-BY 4.0); "
                    "Govindan et al. 2021's Table 6 (one HEPIA minibrain, the same protocol); only pooled values are kept"}


def show(res: dict) -> None:
    for arm, v in res["arms"].items():
        cells, fp = v["score"], v["footprint"]
        print(f"{arm:10s} {v['verdict']['inside']}/{v['verdict']['of']} pass={v['verdict']['pass']} missed={v['verdict']['missed']} "
              + " ".join(f"{f}={cells.get(f, {}).get('value')}" for f in L.SHAPE + L.HOLD + tuple(TC.must_rows("pulse")))
              + f" ends={fp['end_pct']} centre={fp['centre_pct']} heard={v['heard']}", flush=True)
    print(json.dumps(res["reading"], indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/structure_screen")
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
    pj = pilot_jobs(a.smoke, out)
    print(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": a.smoke, "workers": a.workers, "pilot_jobs": len(pj),
                      "core": CORE, "preflight": shapes}), flush=True)
    if not a.score_only:
        C.run(pj, a.workers)
    pilot = pilot_score(pj, out, a.smoke)
    (out / "pilot.json").write_text(json.dumps(pilot, indent=1, default=str))
    for k, r in pilot["reads"].items():
        print(f"pilot {k:10s} on={k == 'control' or goes_on(r)} hold={C.holds(r)} shape_read={r['shape_read']} "
              + " ".join(f"{f}={(r['score'][f] or {}).get('value')}" for f in L.HOLD + L.SHAPE)
              + f" ends={r['footprint']['end_pct']} centre={r['footprint']['centre_pct']} heard={r['heard']}", flush=True)
    print(json.dumps({"picks": pilot["picks"], "control_repeats_locality": pilot["control_repeats_locality"]}), flush=True)
    if not a.smoke and pilot["control_repeats_locality"] is not True:
        raise SystemExit("GUARD FAIL: the pilot's control does not repeat F-locality's quiet spikes")
    mj = main_jobs(a.smoke, out, pilot["picks"])
    if not [j for j in mj if j[0][0] != "control"]:
        print(json.dumps({"main": "no arm goes on; nothing to run"}), flush=True)
        return
    print(json.dumps({"main_jobs": len(mj), "arms": list(dict.fromkeys(j[0][0] for j in mj))}), flush=True)
    if not a.score_only:
        C.run(mj, a.workers)
    res = main_score(mj, out, pilot, a.smoke)
    (out / "structure.json").write_text(json.dumps(res, indent=1, default=str))
    show(res)


if __name__ == "__main__":
    main()
