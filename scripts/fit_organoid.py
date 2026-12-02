from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import closed_loop_vestibular as clv  # noqa: E402
import organoid_scorecard as OS  # noqa: E402
import public_data_targets as PDT  # noqa: E402

from biocompute.runguard import job_key  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIT_TARGETS = ROOT / "outputs/organoid_scorecard/spontaneous.json"
REAL_EVOKED = ROOT / "outputs/organoid_scorecard/evoked.json"
REAL_DOSE = ROOT / "outputs/real_pathways/real_pathways_fs369.json"
HOLD_TARGETS = ROOT / "outputs/public_data/tum_targets.json"
GATED = OS.GATED
SPACE = (
    ("n_neurons", 2500.0, 15000.0, True),
    ("radius_um", 250.0, 450.0, False),
    ("synapses_per_neuron", 30.0, 200.0, True),
    ("length_um", 50.0, 250.0, False),
    ("w_exc", 1.0, 4.0, False),
    ("w_inh", -12.0, -3.0, False),
    ("background_rate_hz", 0.2, 5.0, True),
    ("noise_std", 1.0, 5.0, False),
    ("stp_u", 0.1, 0.5, False),
    ("stp_tau_rec_ms", 500.0, 5000.0, True),
    ("nmda_ratio", 0.0, 0.6, False),
    ("stf_tau_ms", 0.0, 1000.0, False),
    ("adapt_inc", 0.0, 3.0, False),
    ("tau_adapt_ms", 300.0, 5000.0, True),
    ("k_pc", 0.02, 1.0, True),
    ("stim_length_um", 30.0, 150.0, False),
)
MEA_KEYS = ("k_pc", "stim_length_um")
MAX_PC = 800.0
PULSE_KEYS = ("stim_mode", "axon_reach_um")
CYCLES = ((2.0, 100.0), (2.0, 200.0), (4.0, 100.0), (4.0, 200.0))
PROTO = dict(warm_s=10.0, spont_s=600.0, check_s=60.0, isi_ms=200.0, stims=38, pulse_gap_ms=10.0)
REJECT_HZ = (0.05, 50.0)
REJECTED_LOSS = 100.0
MISSING = 4.0
EPS = {"rate_hz_median": 0.01, "burst_rate_per_min": 0.1, "burst_duration_ms_median": 10.0, "ibi_cv": 0.05,
       "spikes_in_bursts": 0.01}
STAGES = dict(screen=256, gens=4, per_gen=32, elite=8, sigmas=(0.12, 0.08, 0.05, 0.03), confirm=3, seeds=(1, 2, 3, 4))
SMOKE = dict(screen=2, gens=1, per_gen=2, elite=1, sigmas=(0.1,), confirm=1, seeds=(1,))
SMOKE_PROTO = dict(warm_s=1.0, spont_s=5.0, check_s=2.0, stims=1)
BUDGET_H = 48.0
GATE = dict(spont_min=4, seeds_min=3, hold_min=3)


def params_of(u, space=SPACE) -> dict:
    out = {}
    for x, (name, lo, hi, log) in zip(np.asarray(u, float), space, strict=True):
        v = math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo))) if log else lo + x * (hi - lo)
        out[name] = int(round(v)) if name == "n_neurons" else round(float(v), 6)
    return out


def configs_of(params: dict) -> tuple[dict, dict]:
    culture = {k: v for k, v in params.items() if k not in MEA_KEYS + PULSE_KEYS}
    mea = {"stim_current": params["k_pc"] * MAX_PC, "stim_length_um": params["stim_length_um"],
           **{k: params[k] for k in PULSE_KEYS if k in params}}
    return culture, mea


def log_term(x, centre, lo, hi, eps) -> float:
    if x is None:
        return MISSING
    width = math.log(hi + eps) - math.log(lo + eps)
    return ((math.log(x + eps) - math.log(centre + eps)) / width) ** 2


def median_of(rows, k):
    v = [r[k] for r in rows if r.get(k) is not None]
    return float(np.median(v)) if v else None


def evoked_reference(evoked_real: dict, dose: dict) -> dict:
    rs, rg, rx = evoked_real["responding_share"], evoked_real["median_responding_gain"], evoked_real["excess_pct"]
    return {"share": (math.sqrt(min(rs) * max(rs)), min(rs) / 2, 2 * max(rs)),
            "gain": (math.sqrt(min(rg) * max(rg)), min(rg) / 2, 2 * max(rg)),
            "excess": (float(np.mean(rx)), max(2 * max(rx), max(rx) + 2)),
            "dose_ratio": dose["4.0"] / dose["2.0"]}


def loss(wells: list[dict], fit: dict, ref: dict) -> dict:
    spont = {k: log_term(median_of(wells, k), fit[k]["median"], *fit[k]["p5_p95"], EPS[k]) for k in GATED}
    share, gain = median_of(wells, "responding_share"), median_of(wells, "median_responding_gain")
    excess, ratio = median_of(wells, "excess_pct"), median_of(wells, "dose_ratio")
    ev = {"share": log_term(share, *ref["share"], 0.01),
          "gain": log_term(gain, *ref["gain"], 0.0),
          "excess": MISSING if excess is None else ((excess - ref["excess"][0]) / ref["excess"][1]) ** 2,
          "dose_ratio": MISSING if ratio is None or ratio <= 0 else (
              (math.log(ratio) - math.log(ref["dose_ratio"])) / math.log(2.0)) ** 2}
    total = float(np.mean(list(spont.values())) + np.mean(list(ev.values())))
    return {"loss": round(total, 4), "spont_terms": {k: round(v, 4) for k, v in spont.items()},
            "evoked_terms": {k: round(v, 4) for k, v in ev.items()}}


def in_range(wells: list[dict], targets: dict) -> dict:
    out = {}
    for k in GATED:
        m = median_of(wells, k)
        lo, hi = targets[k]["p5_p95"]
        out[k] = m is not None and lo <= m <= hi
    return out


def gate_f3(runs: list[dict], fit: dict, hold: dict, evoked_real: dict, g=GATE) -> dict:
    per_seed = {str(r["seed"]): sum(in_range(r["wells"], fit).values()) for r in runs}
    seeds_ok = sum(v >= g["spont_min"] for v in per_seed.values())
    wells = [w for r in runs for w in r["wells"]]
    reading = OS.like_real(wells, evoked_real)
    held = in_range(wells, hold)
    tested = len(runs) >= 1 + len(STAGES["seeds"]) and not any(r.get("rejected") for r in runs)
    passed = (tested and seeds_ok >= g["seeds_min"] and all(v["like_real"] for v in reading.values())
              and sum(held.values()) >= g["hold_min"])
    return {"tested": tested, "pass": passed, "spont_in_range_per_seed": per_seed, "seeds_with_enough": seeds_ok,
            "evoked": reading, "held_out_in_range": held, "held_out_count": int(sum(held.values()))}


def refine(points: np.ndarray, losses: np.ndarray, n: int, elite: int, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    order = np.argsort(losses, kind="stable")[:elite]
    w = np.log(elite + 0.5) - np.log(np.arange(1, elite + 1))
    pick = rng.choice(order, size=n, p=w / w.sum())
    return np.clip(points[pick] + sigma * rng.standard_normal((n, points.shape[1])), 0.0, 1.0)


def screen_points(n: int) -> np.ndarray:
    from scipy.stats import qmc

    return qmc.Sobol(len(SPACE), scramble=True, seed=0).random(n)


def well_measures(sp: tuple, ev: dict | None, w: int, dur: float) -> dict:
    t, ch = sp
    m = (ch >= 8 * w) & (ch < 8 * w + 8)
    row = PDT.spike_stats(t[m], ch[m] - 8 * w, dur, 8)
    if ev is not None:
        block = list(range(8 * w, 8 * w + 8))
        mm = OS.map_measures(ev["e_t_ms"], ev["e_ch"], ev["stim_t_ms"], ev["stim_input"], block, (t, ch, dur),
                             stim_group=ev["stim_amp_ua"])
        by = mm.pop("median_responding_gain_by_group")
        g2, g4 = by.get("2.0"), by.get("4.0")
        row |= {k: mm[k] for k in ("responding", "responding_share", "median_responding_gain", "excess_pct")}
        row |= {"gain_2ua": g2, "gain_4ua": g4,
                "dose_ratio": round(g4 / g2, 3) if g2 is not None and g4 is not None and g2 > 0 else None}
    return row


def fit_job(job):
    import torch

    from biocompute.culture.network import make_config
    from biocompute.device import SimulatedBiocomputer
    from biocompute.mea.electrodes import make_mea_config
    from biocompute.runguard import Guard

    name, params, seed, pz, out = job
    stem = job_key(name, params | {"seed": seed} | pz)
    if clv.stop_requested():
        raise clv.Stopped(f"{stem} before start")
    t_wall = time.time()
    g = Guard(name, out)
    culture, mea = configs_of(params)
    dev = SimulatedBiocomputer(make_config("fs_organoid", seed=seed, **culture), make_mea_config("fs8", seed=seed, **mea))
    c = dev.culture
    g.check(c.plasticity is None, "plasticity is on")
    w_ref = c.w.clone()
    for _ in range(int(round(pz["warm_s"] * 10))):
        dev.step(100.0)
    n_sp = int(round(pz["spont_s"] * 10))
    t0_ms, ts, chs = float(c.t_ms), [], []
    row = {"name": name, "key": stem, "seed": seed, "params": params, "proto": pz, "rejected": None}
    for i in range(n_sp):
        if clv.stop_requested():
            raise clv.Stopped(f"{stem} at spontaneous step {i}/{n_sp} (redone on resume)")
        b = dev.step(100.0)
        ts.append((float(c.t_ms) - 100.0 - t0_ms + b.times_ms) / 1000.0)
        chs.append(b.channels.astype(np.int16))
        if i + 1 == int(round(pz["check_s"] * 10)):
            hz = sum(len(x) for x in chs) / pz["check_s"] / dev.n_channels
            if not REJECT_HZ[0] <= hz <= REJECT_HZ[1]:
                row |= {"rejected": f"electrode rate {hz:.3g} Hz outside {REJECT_HZ} after {pz['check_s']} s",
                        "check_hz": round(hz, 3)}
                break
        if g.due():
            g.check(bool(torch.isfinite(c.v).all()), "culture.v has NaN/Inf")
            g.beat(i, n_sp, phase="spont")
    g.check(bool(torch.equal(c.w, w_ref)), "weights moved with plasticity off")
    if row["rejected"] is None:
        sp = (np.concatenate(ts), np.concatenate(chs).astype(int))
        n = len(CYCLES) * 8 * pz["stims"]
        st_t, st_in, st_a, st_c, et, ec = np.zeros(n), np.zeros(n, int), np.zeros(n), np.zeros(n, int), [], []
        i = 0
        for ci, (a_ua, d_us) in enumerate(CYCLES):
            amp = a_ua * d_us / MAX_PC
            for s_ in range(8):
                for _ in range(pz["stims"]):
                    if clv.stop_requested():
                        raise clv.Stopped(f"{stem} at stimulation {i}/{n} (redone on resume)")
                    t0 = float(c.t_ms)
                    chans = np.array([8 * w + s_ for w in range(4)] * 2)
                    times = np.array([0.0] * 4 + [pz["pulse_gap_ms"]] * 4)
                    dev.stimulate(chans, times, np.full(8, amp))
                    b = dev.step(pz["isi_ms"])
                    st_t[i], st_in[i], st_a[i], st_c[i] = t0, s_, a_ua, ci
                    et.append(t0 + b.times_ms)
                    ec.append(b.channels.astype(np.int16))
                    i += 1
                    if g.due():
                        g.beat(i, n, phase="evoked")
        g.check(bool(torch.equal(c.w, w_ref)), "weights moved with plasticity off")
        e_ch = np.concatenate(ec).astype(int)
        ev_all = {"e_t_ms": np.concatenate(et), "e_ch": e_ch, "stim_t_ms": st_t, "stim_input": st_in,
                  "stim_amp_ua": st_a}
        row["wells"] = [well_measures(sp, ev_all, w, pz["spont_s"]) for w in range(4)]
        row["electrode_hz"] = round(len(sp[0]) / pz["spont_s"] / dev.n_channels, 3)
        if pz.get("quads"):
            row["quads"] = task_pulse_quads(ev_all["e_t_ms"], e_ch, st_t, st_in, st_c)
    row["wall_s"] = round(time.time() - t_wall, 1)
    p = out / "jobs" / f"{stem}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.with_suffix(".tmp").write_text(json.dumps(row))
    p.with_suffix(".tmp").replace(p)
    g.beat(1, 1, force=True, wall_s=row["wall_s"])
    del dev, c
    torch.cuda.empty_cache()
    return row


def task_pulse_quads(e_t, e_ch, st_t, st_in, st_c) -> list:
    import drift_organoid as D

    task = st_c == CYCLES.index((4.0, 200.0))
    return [D.choose_quad(*D.map_gains(e_t, e_ch, st_t[task], st_in[task], list(range(8 * w, 8 * w + 8))))
            for w in range(4)]


def _fit_safe(job):
    try:
        return fit_job(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def load_row(out: Path, name: str, params: dict, seed: int, pz: dict) -> dict | None:
    p = out / "jobs" / f"{job_key(name, params | {'seed': seed} | pz)}.json"
    return json.loads(p.read_text()) if p.exists() else None


def scored(row: dict, fit: dict, ref: dict) -> dict:
    if row.get("rejected"):
        return {"loss": REJECTED_LOSS}
    return loss(row["wells"], fit, ref)


class Budget:
    def __init__(self, path: Path, hours: float):
        self.path, self.hours = path, hours
        self.used_s = json.loads(path.read_text())["used_s"] if path.exists() else 0.0
        self.t = time.time()

    def tick(self) -> float:
        now = time.time()
        self.used_s += now - self.t
        self.t = now
        self.path.write_text(json.dumps({"used_s": round(self.used_s, 1), "hours": self.hours}))
        return self.used_s / 3600.0


def run_batch(jobs, out, workers, budget) -> None:
    todo = [j for j in jobs if load_row(out, j[0], j[1], j[2], j[3]) is None]
    if todo:
        threads = max(1, min(4, (os.cpu_count() or 4) // max(workers, 1)))
        res = clv.pool_map(_fit_safe, todo, min(workers, len(todo)), threads)
        stopped = [r["stopped"] for r in res if "stopped" in r]
        if stopped:
            budget.tick()
            print(json.dumps({"stopped": len(stopped), "first": stopped[0]}), flush=True)
            raise SystemExit(0)
    budget.tick()


def search(out: Path, workers: int, smoke: bool, score_only: bool) -> dict:
    st, pz = (SMOKE, PROTO | SMOKE_PROTO) if smoke else (STAGES, dict(PROTO))
    fit = json.loads(FIT_TARGETS.read_text())["real"]["fs369"]["targets"]
    evoked_real = json.loads(REAL_EVOKED.read_text())["real"]
    dose = json.loads(REAL_DOSE.read_text())["mapping_session"]["median_responding_gain_by_amplitude_uA"]
    ref = evoked_reference(evoked_real, dose)
    budget = Budget(out / "budget.json", BUDGET_H)
    pts = screen_points(st["screen"])
    names = [f"screen_{i:04d}" for i in range(len(pts))]
    if not score_only:
        run_batch([(n, params_of(u), 0, pz, out) for n, u in zip(names, pts)], out, workers, budget)
    rows = [load_row(out, n, params_of(u), 0, pz) for n, u in zip(names, pts)]
    losses = [scored(r, fit, ref)["loss"] if r else math.inf for r in rows]
    gens_run = 0
    for gi in range(st["gens"]):
        if not score_only and budget.tick() > BUDGET_H * 0.85:
            break
        new = refine(pts, np.array(losses), st["per_gen"], st["elite"], st["sigmas"][gi], seed=1000 + gi)
        gnames = [f"gen{gi}_{i:03d}" for i in range(len(new))]
        if not score_only:
            run_batch([(n, params_of(u), 0, pz, out) for n, u in zip(gnames, new)], out, workers, budget)
        grow = [load_row(out, n, params_of(u), 0, pz) for n, u in zip(gnames, new)]
        if any(r is None for r in grow):
            break
        pts, names, rows = np.vstack([pts, new]), names + gnames, rows + grow
        losses += [scored(r, fit, ref)["loss"] for r in grow]
        gens_run += 1
    order = [i for i in np.argsort(losses, kind="stable") if np.isfinite(losses[i])]
    best, seen = [], set()
    for i in order:
        key = json.dumps(params_of(pts[i]), sort_keys=True)
        if key not in seen:
            seen.add(key)
            best.append(i)
        if len(best) == st["confirm"]:
            break
    if not score_only:
        run_batch([(names[i], params_of(pts[i]), s_, pz, out) for i in best for s_ in st["seeds"]], out, workers,
                  budget)
    hold = json.loads(HOLD_TARGETS.read_text())["targets"]
    fs437 = json.loads(FIT_TARGETS.read_text())["real"]["fs437"]["targets"]
    confirmed = []
    for i in best:
        runs = [rows[i]] + [load_row(out, names[i], params_of(pts[i]), s_, pz) for s_ in st["seeds"]]
        runs = [r for r in runs if r is not None]
        wells = [w for r in runs if not r.get("rejected") for w in r["wells"]]
        confirmed.append({"name": names[i], "params": params_of(pts[i]), "screen_loss": losses[i],
                          "runs": len(runs), "loss_all_seeds": scored({"wells": wells}, fit, ref) if wells else None,
                          "gate": gate_f3(runs, fit, hold, evoked_real),
                          "fs437_in_range": in_range(wells, fs437) if wells else None,
                          "medians": {k: median_of(wells, k) for k in GATED + (
                              "responding_share", "median_responding_gain", "excess_pct", "gain_2ua", "gain_4ua",
                              "dose_ratio")}})
    chosen = min(confirmed, key=lambda r: (r["loss_all_seeds"] or {"loss": math.inf})["loss"]) if confirmed else None
    rejected = sum(1 for r in rows if r and r.get("rejected"))
    return {"stages": st, "proto": pz, "space": SPACE, "reject_hz": REJECT_HZ, "evaluated": len(rows),
            "rejected_early": rejected, "generations_run": gens_run, "budget_hours_used": round(budget.used_s / 3600, 2),
            "best_screen_losses": [round(losses[i], 4) for i in order[:10]],
            "confirmed": confirmed, "chosen": chosen, "pass": bool(chosen and chosen["gate"]["pass"]),
            "fit_targets": "fs369 group-days (FinalSpark, local)", "hold_targets": "TU Munich organoids (CC-BY)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/fit_organoid")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    import faulthandler

    faulthandler.register(signal.SIGUSR1)
    out = Path(a.out)
    if a.smoke:
        out = out / "smoke"
        if not a.score_only:
            shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": a.smoke, "workers": a.workers}), flush=True)
    res = search(out, a.workers, a.smoke, a.score_only)
    (out / "fit.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("space", "confirmed")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
