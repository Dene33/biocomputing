from __future__ import annotations

import argparse
import hashlib
import json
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
import closed_loop_vestibular as clv  # noqa: E402
import drift_organoid as D  # noqa: E402
import locality_screen as L  # noqa: E402
import structure_organoid as S  # noqa: E402
import twin_card as TC  # noqa: E402

ROOT = BR.ROOT
LOCALITY = ROOT / "outputs/locality_screen"
SEEDS = (0, 1)
FAMILIES = {
    "clump50": ({"clump_share": 0.5, "clumps": 8, "clump_um": 25.0}, {"clump_share": 0.5, "clumps": 8, "clump_um": 50.0},
                {"clump_share": 0.5, "clumps": 16, "clump_um": 25.0}),
    "clump80": ({"clump_share": 0.8, "clumps": 8, "clump_um": 25.0}, {"clump_share": 0.8, "clumps": 8, "clump_um": 50.0},
                {"clump_share": 0.8, "clumps": 16, "clump_um": 25.0}),
    "modules": ({"modules": 2, "module_link": 0.001}, {"modules": 2, "module_link": 0.003}, {"modules": 2, "module_link": 0.01}),
}
PARTIAL = dict(two_per_min=1.0, one_per_min=5.0, shape_read=3)
PILOT_RUN = BR.RUN | {"pause_s": 0.0}
RULE = dict(pilot="seed 0, 30 s warm-up and 10 quiet minutes, the 3 ms rule; per family the strongest setting in the listed order "
                  "(own-clump input, or the weakest link) whose medians over the 4 organoids keep rate, bursts per minute and both "
                  "correlations inside the card's bands, with all four shape rows read in at least 3 of the 4 organoids; a family "
                  "with none is dropped; the control must repeat F-locality's quiet spikes bit for bit, so the main run takes "
                  "F-locality's control",
            card=L.RULE["card"],
            partial="else an arm gives two-electrode events >= 1.0 a minute and one-electrode events >= 5 a minute (pooled over "
                    "its 8 organoids, the 3 ms rule, the card's detector, as F-burst-starts read real) while rate, bursts per "
                    "minute and both correlations stay inside",
            moves=L.RULE["moves"], flag=L.RULE["flag"],
            answer="passes / partial / moves / no, in that order; ties go to the family listed first (clump50, clump80, modules)",
            report="warm-up before a burst, events per minute by electrodes reached, small pulses, neurons each electrode hears")


def params_of(changes: dict, base: dict) -> dict:
    return L.arm_params("control", base) | changes


def pilot_jobs(smoke: bool, out: Path) -> list:
    pz, rz, _, _, model = L.protocol(smoke)
    base = dict(D.candidates(False))[S.BASE]
    rz = rz | {"pause_s": 0.0} if smoke else PILOT_RUN
    arms = {"control": {}} | {f"{fam}_{i}": c for fam, cs in FAMILIES.items() for i, c in enumerate(cs)}
    return [((f"pilot_{a}", params_of(c, base), 0, pz, rz, [], model, None, out), None) for a, c in arms.items()]


def main_jobs(smoke: bool, out: Path, picks: dict) -> list:
    pz, rz, iz, sweep, model = L.protocol(smoke)
    base = dict(D.candidates(False))[S.BASE]
    arms = ({"control": {}} if smoke else {}) | {fam: FAMILIES[fam][i] for fam, i in picks.items() if i is not None}
    return [((a, params_of(c, base), s_, pz, rz, sweep, model, None, out), iz) for a, c in arms.items() for s_ in (SEEDS[:1] if smoke else SEEDS)]


def stem(job) -> str:
    return L.stem(job)


def seen_path(out: Path, name: str) -> Path:
    return out / "jobs" / f"{name}.seen.json"


def after(dev, g, name: str, iz: dict | None, pz: dict, out: Path) -> None:
    seen_path(out, name).write_text(json.dumps(np.round(dev.mea.detect3.sum(-1).cpu().numpy(), 1).tolist()))
    if iz is not None:
        L.singles(dev, g, name, iz, pz, out)


def done(job) -> bool:
    core, iz = job
    out = core[-1]
    return (out / "jobs" / f"{stem(job)}.single.npz").exists() if iz is not None else seen_path(out, stem(job)).exists()


def job_run(job) -> dict:
    core, iz = job
    return BR.job_run(core, after=lambda dev, g, name: after(dev, g, name, iz, core[3], core[-1]))


def _job_safe(job):
    try:
        return job_run(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def run(jobs: list, workers: int) -> None:
    todo = [j for j in jobs if not done(j)]
    if todo:
        res = clv.pool_map(_job_safe, todo, min(workers, len(todo)), 4)
        stopped = [r["stopped"] for r in res if "stopped" in r]
        if stopped:
            print(json.dumps({"stopped": len(stopped), "first": stopped[0]}), flush=True)
            raise SystemExit(0)


def heard(paths: list[Path]) -> dict | None:
    x = [v for p in paths if p.exists() for w in json.loads(p.read_text()) for v in w]
    return {"min": min(x), "median": float(np.median(x)), "max": max(x)} if x else None


def quiet_read(npz: list[Path], quiet_s: float, bands: dict) -> dict:
    rule, _, _ = TC.base_model(npz, quiet_s)
    cells = TC.score(rule, bands)
    return {"score": {f: cells.get(f) for f in L.HOLD + L.SHAPE}, "shape_read": min(sum(r[f] is not None for r in rule) for f in L.SHAPE),
            "events": BS.summary(BS.model_rows(npz, quiet_s))}


def holds(read: dict, p=PARTIAL) -> bool:
    return all((read["score"][f] or {}).get("in") is True for f in L.HOLD) and read["shape_read"] >= p["shape_read"]


def pick(reads: dict) -> dict:
    return {fam: next((i for i in range(len(cs)) if holds(reads[f"{fam}_{i}"])), None) for fam, cs in FAMILIES.items()}


def pilot_score(jobs: list, out: Path, smoke: bool) -> dict:
    bands, _, _ = TC.real_side()
    quiet_s = jobs[0][0][3]["quiet_s"]
    reads = {}
    for j in jobs:
        npz = out / "jobs" / f"{stem(j)}.npz"
        reads[j[0][0].removeprefix("pilot_")] = quiet_read([npz], quiet_s, bands) | {"heard": heard([seen_path(out, stem(j))]),
                                                                                    "wall_s": json.loads(npz.with_suffix(".json").read_text())["wall_s"]}
    ctl = out / "jobs" / f"{stem(jobs[0])}.npz"
    repeats = None if smoke else L.repeats_burst_rise(ctl, 0)
    picks = pick(reads)
    fallback = {fam: 0 for fam, i in picks.items() if i is None} if smoke else {}
    return {"question": "Which clustering setting per family is the strongest that keeps the quiet rows inside?", "rule": RULE["pilot"],
            "partial": PARTIAL, "families": FAMILIES, "reads": reads, "control_repeats_locality": repeats,
            "picks": picks | fallback, "smoke_fallback": fallback or None}


def control_npz(smoke: bool, jobs: list, out: Path) -> list[Path]:
    if smoke:
        return [out / "jobs" / f"{stem(j)}.npz" for j in jobs if j[0][0] == "control"]
    ctl = [j for j in L.setup(False, LOCALITY)[0] if j[0][0] == "control"]
    return [LOCALITY / "jobs" / f"{L.stem(j)}.npz" for j in ctl]


def answer(arms: dict, bands: dict, order: list, p=PARTIAL) -> dict:
    c = L.against_control(arms, bands, order)
    ev = lambda a: arms[a]["events"]["per_min_by_electrodes"]  # noqa: E731
    partial = [a for a in order if ev(a)[1] >= p["two_per_min"] and ev(a)[0] >= p["one_per_min"]
               and all(L.inside(arms, a, f) is True for f in L.HOLD)]
    moved = [a for a in order if c["moves"][a]]
    kind, best = next(((k, v[0]) for k, v in (("passes", c["passes"]), ("partial", partial), ("moves", moved)) if v), ("no", None))
    return {"answer": kind, "arm": best, "partial": partial} | c


def main_score(jobs: list, out: Path, pilot: dict, smoke: bool) -> dict:
    pz, rz, sweep, iz = jobs[0][0][3], jobs[0][0][4], jobs[0][0][5], jobs[0][1]
    bands, _, _ = TC.real_side()
    quiet_s, gaps = pz["quiet_s"], (rz["gap_ms"], iz["gap_ms"])
    files = {"control": control_npz(smoke, jobs, out)} | {fam: [out / "jobs" / f"{stem(j)}.npz" for j in jobs if j[0][0] == fam]
                                                         for fam in dict.fromkeys(j[0][0] for j in jobs) if fam != "control"}
    arms = {}
    for arm, npz in files.items():
        rows = [json.loads(p.with_suffix(".json").read_text()) for p in npz]
        card = TC.model_card(npz, [p.with_name(f"{p.stem}.single.npz") for p in npz], quiet_s, gaps, bands)
        arms[arm] = {"changes": FAMILIES[arm][pilot["picks"][arm]] if arm != "control" else {}, "runs": [f"{p.parent.parent.name}/{p.stem}" for p in npz],
                     "seeds": [r["seed"] for r in rows], "wall_s": [r["wall_s"] for r in rows], "electrode_hz": [r["electrode_hz"] for r in rows],
                     "heard": heard([seen_path(p.parent.parent, p.stem) for p in npz]) or pilot["reads"]["control"]["heard"],
                     "events": BS.summary(BS.model_rows(npz, quiet_s))} | card
    order = [f for f in FAMILIES if f in arms]
    sha = hashlib.sha256(json.dumps(sweep).encode()).hexdigest()[:16]
    return {"question": "Does clustering inside each closed group give local and partial events at real rates, a warm-up before bursts "
                        "and fewer set-offs by small pulses, while the quiet rows hold?",
            "rule": RULE, "partial_thresholds": PARTIAL, "card_rule": TC.RULE, "proto": pz, "run": rz, "single": iz,
            "pilot_picks": pilot["picks"],
            "sweep": {"pulses": len(sweep), "by_charge_pc": {str(q): sweep.count(q) for q in sorted(set(sweep))}, "sha256": sha,
                      "source": "fs369's first whole-array sweep (FinalSpark, confidential): its first pulses at each charge, in order; "
                                "the sequence itself stays local"},
            "real": {f: bands.get(f) for f in TC.must_rows("quiet") + TC.must_rows("pulse") + ["dip", "return", "handoff"]},
            "real_events": {k: {f: v[f] for f in ("per_min_by_electrodes", "lead_x_baseline", "other_x_baseline")}
                            for k, v in json.loads((ROOT / "outputs/burst_starts/starts.json").read_text()).items() if k in ("fs369", "tum")},
            "arms": arms, "reading": answer(arms, bands, order),
            "data": "fs369 (FinalSpark, confidential, research use with citation): bands from its quiet half hours and pulse sessions; "
                    "TU Munich organoids recorded on FinalSpark's Neuroplatform, Zenodo 10.5281/zenodo.22755004 (CC-BY 4.0); only pooled "
                    "values are kept"}


def show(res: dict) -> None:
    for arm, v in res["arms"].items():
        cells, ev = v["score"], v["events"]
        print(f"{arm:8s} {v['verdict']['inside']}/{v['verdict']['of']} pass={v['verdict']['pass']} missed={v['verdict']['missed']} "
              + " ".join(f"{f}={cells.get(f, {}).get('value')}" for f in L.SHAPE + L.HOLD + tuple(TC.must_rows("pulse")))
              + f" by_electrodes={ev['per_min_by_electrodes'][:4]} warm={ev['lead_x_baseline']}/{ev['other_x_baseline']} heard={v['heard']}",
              flush=True)
    print(json.dumps(res["reading"], indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/cluster_screen")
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
    pj = pilot_jobs(a.smoke, out)
    print(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": a.smoke, "workers": a.workers, "pilot_jobs": len(pj)}), flush=True)
    if not a.score_only:
        run(pj, a.workers)
    pilot = pilot_score(pj, out, a.smoke)
    (out / "pilot.json").write_text(json.dumps(pilot, indent=1, default=str))
    for k, r in pilot["reads"].items():
        print(f"pilot {k:10s} hold={holds(r)} shape_read={r['shape_read']} "
              + " ".join(f"{f}={(r['score'][f] or {}).get('value')}" for f in L.HOLD + L.SHAPE)
              + f" by_electrodes={r['events']['per_min_by_electrodes'][:4]} heard={r['heard']}", flush=True)
    print(json.dumps({"picks": pilot["picks"], "control_repeats_locality": pilot["control_repeats_locality"]}), flush=True)
    if not a.smoke and pilot["control_repeats_locality"] is not True:
        raise SystemExit("GUARD FAIL: the pilot's control does not repeat F-locality's quiet spikes")
    mj = main_jobs(a.smoke, out, pilot["picks"])
    if not [j for j in mj if j[0][0] != "control"]:
        print(json.dumps({"main": "no family holds; nothing to run"}), flush=True)
        return
    print(json.dumps({"main_jobs": len(mj), "arms": sorted({j[0][0] for j in mj})}), flush=True)
    if not a.score_only:
        run(mj, a.workers)
    res = main_score(mj, out, pilot, a.smoke)
    (out / "clusters.json").write_text(json.dumps(res, indent=1, default=str))
    show(res)


if __name__ == "__main__":
    main()
