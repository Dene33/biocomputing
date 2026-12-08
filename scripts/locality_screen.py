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
import closed_loop_vestibular as clv  # noqa: E402
import drift_organoid as D  # noqa: E402
import refit_grouped as G  # noqa: E402
import structure_organoid as S  # noqa: E402
import twin_card as TC  # noqa: E402

from biocompute.runguard import job_key  # noqa: E402

ROOT = BR.ROOT
SEEDS = (0, 1)
ARMS = {"control": {}, "reach100": {"length_um": 100.0}, "reach60": {"length_um": 60.0},
        "reach100_inh_base": {"length_um": 100.0, "length_inh_um": "base"}}
SINGLE = {k: G.IGNITE_RUN[k] for k in ("single_pc", "single_n", "gap_ms", "pause_s")}
SMOKE_SINGLE = {k: G.SMOKE_IGNITE[k] for k in ("single_pc", "single_n", "pause_s")} | {"gap_ms": 5000.0}
SMOKE_RUN = BR.SMOKE_RUN | {"gap_ms": 5000.0}
SHAPE = ("burst_ms", "rise_ms", "join_ms", "burst_hz")
HOLD = ("rate_hz", "bursts_min", "within", "between")
RULE = dict(card="the card's verdict on each arm's 8 organoids: the 3 ms rule, 600 s windows, fs369's sweep and rested single pulses, "
                 "at most 1 of 8 quiet must rows outside, no pulse row outside",
            shape="else an arm brings at least 3 of the 4 shape rows inside while rate, bursts per minute and both correlations stay inside",
            moves="else a row moves when its distance outside the band, in band widths, is at most half the control's",
            flag="a row inside for the control and outside for an arm",
            answer="passes / shape / moves / no, in that order; ties go to the arm with fewer changes, then the longer reach")


def arm_params(arm: str, base: dict) -> dict:
    p = G.pretest_params(G.IGNITE_ARM, base)
    return p | {k: (p["length_um"] if v == "base" else v) for k, v in ARMS[arm].items()}


def protocol(smoke: bool) -> tuple:
    pz = {k: (S.SMOKE_PROTO if smoke else G.PROTO).get(k, G.PROTO[k]) for k in BR.PROTO_KEYS}
    rz, iz = (SMOKE_RUN, SMOKE_SINGLE) if smoke else (BR.RUN, SINGLE)
    sweep = [80, 200, 450] if smoke else S.real_sweep(rz["per_charge"])
    return pz, rz, iz, sweep, dict(D.SMOKE_MODEL) if smoke else {}


def setup(smoke: bool, out: Path) -> tuple:
    pz, rz, iz, sweep, model = protocol(smoke)
    base = dict(D.candidates(False))[S.BASE]
    seeds = SEEDS[:1] if smoke else SEEDS
    jobs = []
    for arm in ARMS:
        params = arm_params(arm, base)
        for s_ in seeds:
            expect = None
            if arm == "control" and not smoke:
                old = S.load_row((f"p_{G.IGNITE_ARM}", params, s_, G.protocol(False), {}, ROOT / "outputs/refit_grouped"))
                if old is None:
                    raise SystemExit(f"GUARD FAIL: no stored pre-test row for seed {s_}")
                expect = {k: old[k] for k in BR.GUARD_KEYS}
            jobs.append(((arm, params, s_, pz, rz, sweep, model, expect, out), iz))
    return jobs, pz, rz, iz, sweep


def stem(job) -> str:
    return BR.stem(job[0])


def singles(dev, g, name: str, iz: dict, pz: dict, out: Path) -> None:
    _, events, _ = S.ignite_phases(iz | {"sweep": []})[1]
    T, CH, st, _ = S.deliver(dev, events, iz, pz, g, name, "single")
    p = out / "jobs" / f"{name}.single.npz"
    np.savez_compressed(p.with_suffix(".tmp.npz"), single_t_ms=T, single_ch=CH, single_stim_ms=st,
                        single_charges=np.array([q for _, q in events]))
    p.with_suffix(".tmp.npz").replace(p)


def job_run(job) -> dict:
    core, iz = job
    out = core[-1]
    return BR.job_run(core, after=lambda dev, g, name: singles(dev, g, name, iz, core[3], out))


def _job_safe(job):
    try:
        return job_run(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def distance(x: float | None, b: dict | None) -> float | None:
    if x is None or not b:
        return None
    return max(b["p5"] - x, x - b["p95"], 0.0) / max(b["p95"] - b["p5"], 1e-9)


def inside(arms: dict, a: str, f: str) -> bool | None:
    return arms[a]["score"].get(f, {}).get("in")


def against_control(arms: dict, bands: dict, order: list) -> dict:
    ctl = arms["control"]["score"]
    val = lambda a, f: arms[a]["score"].get(f, {}).get("value")  # noqa: E731
    flags = {a: [f for f in arms[a]["score"] if ctl.get(f, {}).get("in") is True and inside(arms, a, f) is False] for a in order}
    moves = {}
    for a in order:
        d0 = {f: distance(ctl.get(f, {}).get("value"), bands.get(f)) for f in TC.must_rows("quiet") + TC.must_rows("pulse")}
        moves[a] = [f for f, d in d0.items() if d and distance(val(a, f), bands.get(f)) is not None and distance(val(a, f), bands.get(f)) <= d / 2]
    passes = [a for a in order if arms[a]["verdict"]["pass"]]
    return {"control_passes": arms["control"]["verdict"]["pass"], "passes": passes, "moves": moves, "flags": flags,
            "distance_in_band_widths": {a: {f: None if distance(val(a, f), bands.get(f)) is None else round(distance(val(a, f), bands.get(f)), 3)
                                            for f in SHAPE + tuple(TC.must_rows("pulse"))} for a in arms}}


def answer(arms: dict, bands: dict, r=RULE) -> dict:
    order = sorted((a for a in arms if a != "control"), key=lambda a: (len(ARMS[a]), -float(ARMS[a].get("length_um", 1e9))))
    c = against_control(arms, bands, order)
    shape = [a for a in order if sum(inside(arms, a, f) is True for f in SHAPE) >= 3 and all(inside(arms, a, f) is True for f in HOLD)]
    moved = [a for a in order if c["moves"][a]]
    kind, best = next(((k, v[0]) for k, v in (("passes", c["passes"]), ("shape", shape), ("moves", moved)) if v), ("no", None))
    return {"answer": kind, "arm": best, "control_passes": c["control_passes"], "passes": c["passes"], "shape": shape,
            "moves": c["moves"], "flags": c["flags"], "distance_in_band_widths": c["distance_in_band_widths"]}


def repeats_burst_rise(npz: Path, seed: int) -> bool | None:
    old = [p for p in sorted((ROOT / "outputs/burst_rise/jobs").glob("rise_*.npz"))
           if json.loads(p.with_suffix(".json").read_text())["seed"] == seed]
    if not old:
        return None
    a, b = np.load(npz), np.load(old[0])
    return all(np.array_equal(a[k], b[k]) for k in ("quiet_t_ms", "quiet_ch", "quiet_per_ms"))


def score_all(jobs: list, out: Path, pz: dict, rz: dict, iz: dict, sweep: list) -> dict:
    bands, _, _ = TC.real_side()
    arms = {}
    for arm in ARMS:
        js = [j for j in jobs if j[0][0] == arm]
        npz = [out / "jobs" / f"{stem(j)}.npz" for j in js]
        rows = [json.loads(p.with_suffix(".json").read_text()) for p in npz]
        card = TC.model_card(npz, [p.with_name(f"{p.stem}.single.npz") for p in npz], pz["quiet_s"], (rz["gap_ms"], iz["gap_ms"]), bands)
        arms[arm] = {"changes": ARMS[arm], "params": {k: js[0][0][1][k] for k in ("length_um", "length_inh_um") if k in js[0][0][1]},
                     "seeds": [j[0][2] for j in js], "wall_s": [r["wall_s"] for r in rows], "electrode_hz": [r["electrode_hz"] for r in rows]} | card
        if arm == "control":
            arms[arm]["repeats_pretest"] = [r.get("repeats_pretest") for r in rows]
            arms[arm]["repeats_burst_rise_quiet"] = [repeats_burst_rise(p, j[0][2]) for p, j in zip(npz, js)]
    sha = hashlib.sha256(json.dumps(sweep).encode()).hexdigest()[:16]
    return {"question": "Do shorter connections inside each closed group slow the spread and lengthen bursts (the four shape rows) while "
                        "the rest of the card holds?",
            "rule": RULE, "card_rule": TC.RULE, "proto": pz, "run": rz, "single": iz,
            "sweep": {"pulses": len(sweep), "by_charge_pc": {str(q): sweep.count(q) for q in sorted(set(sweep))}, "sha256": sha,
                      "source": "fs369's first whole-array sweep (FinalSpark, confidential): its first pulses at each charge, in order; "
                                "the sequence itself stays local"},
            "real": {f: bands.get(f) for f in TC.must_rows("quiet") + TC.must_rows("pulse") + ["dip", "return", "handoff"]},
            "arms": arms, "reading": answer(arms, bands),
            "data": "fs369 (FinalSpark, confidential, research use with citation): bands from its quiet half hours and pulse sessions; "
                    "TU Munich organoids recorded on FinalSpark's Neuroplatform, Zenodo 10.5281/zenodo.22755004 (CC-BY 4.0); only pooled "
                    "bands are kept"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/locality_screen")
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
    jobs, pz, rz, iz, sweep = setup(a.smoke, out)
    print(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": a.smoke, "workers": a.workers, "jobs": len(jobs),
                      "pulses": len(sweep) + iz["single_n"]}), flush=True)
    if not a.score_only:
        todo = [j for j in jobs if not (out / "jobs" / f"{stem(j)}.single.npz").exists()]
        if todo:
            res = clv.pool_map(_job_safe, todo, min(a.workers, len(todo)), 4)
            stopped = [r["stopped"] for r in res if "stopped" in r]
            if stopped:
                print(json.dumps({"stopped": len(stopped), "first": stopped[0]}), flush=True)
                raise SystemExit(0)
    res = score_all(jobs, out, pz, rz, iz, sweep)
    (out / "locality.json").write_text(json.dumps(res, indent=1, default=str))
    for arm, v in res["arms"].items():
        cells = v["score"]
        print(f"{arm:18s} {v['verdict']['inside']}/{v['verdict']['of']} pass={v['verdict']['pass']} missed={v['verdict']['missed']} "
              + " ".join(f"{f}={cells.get(f, {}).get('value')}" for f in SHAPE + HOLD + tuple(TC.must_rows("pulse"))), flush=True)
    print(json.dumps(res["reading"], indent=1), flush=True)


if __name__ == "__main__":
    main()
