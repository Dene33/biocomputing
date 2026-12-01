from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import closed_loop_vestibular as clv  # noqa: E402
import drift_organoid as D  # noqa: E402
import structure_organoid as SO  # noqa: E402

from biocompute.runguard import job_key  # noqa: E402

BASE = {"groups": 3, "group_link": 0.0}
SETTINGS = {
    "base": {},
    "order_reversed": {"order": ["1000", "200"]},
    "no_facilitation": {"stf_tau_ms": 0.0},
    "recover_300": {"stp_tau_rec_ms": 300.0},
    "no_adaptation": {"adapt_inc": 0.0},
    "adaptation_300": {"tau_adapt_ms": 300.0},
    "no_nmda": {"nmda_ratio": 0.0},
    "inhibition_half": {"w_inh": 0.5},
    "pulse_x2": {"k_pc": 2.0},
}
MULTIPLIED = ("w_inh", "k_pc")
PROTO = dict(warm_s=30.0, quiet_s=30.0, maps={"200": 38, "1000": 20}, pulse_gap_ms=10.0, amp=1.0, iso_um=60.0)
SMOKE_PROTO = dict(warm_s=1.0, quiet_s=1.0, maps={"200": 4, "1000": 4}, iso_um=60.0)
WINDOWS = {"early": (0.0, 14.0), "main": (14.0, 60.0), "late": (60.0, 200.0)}
PRE = (-46.0, 0.0)
SEEDS = (0, 1)


def isolate_electrodes(dev, lab: np.ndarray) -> None:
    import torch

    c = dev.culture
    n = c.cfg.n_neurons
    for w in range(c.cfg.wells):
        for e in range(lab.shape[1]):
            own = torch.as_tensor(c.group[w * n:(w + 1) * n].cpu().numpy() == lab[w, e], device=dev.mea.drive3.device)
            dev.mea.drive3[w, e] *= own
            dev.mea.detect3[w, e] *= own


def window_counts(T: np.ndarray, CH: np.ndarray, times: np.ndarray, ch: int, a: float, b: float) -> np.ndarray:
    tc = T[CH == ch]
    return (np.searchsorted(tc, times + b) - np.searchsorted(tc, times + a)).astype(float)


def group_replies(T, CH, st_t, st_in, lab: np.ndarray) -> dict:
    n_pulse = int((st_in == 0).sum())
    third = np.minimum((np.arange(len(st_in)) % n_pulse) * 3 // n_pulse, 2)
    W: dict[tuple, list] = {}
    for w in range(lab.shape[0]):
        base_ch = 8 * w
        cells = {}
        for r in range(8):
            base = window_counts(T, CH, st_t, base_ch + r, *PRE)
            for name, (a, b) in WINDOWS.items():
                x = window_counts(T, CH, st_t, base_ch + r, a, b)
                cells[(r, name)] = x - base * ((b - a) / (PRE[1] - PRE[0])) if name != "early" else x
        for s in range(8):
            sel = st_in == s
            for r in range(8):
                if r == s:
                    continue
                kind = "same" if lab[w, s] == lab[w, r] else "cross"
                for name in WINDOWS:
                    W.setdefault((kind, name), []).append(cells[(r, name)][sel].mean())
                W.setdefault((kind, "main_thirds"), []).append(
                    [cells[(r, "main")][sel & (third == q)].mean() for q in range(3)])
    return {f"{k}_{name}": (np.mean(v, 0).round(3).tolist() if name == "main_thirds" else round(float(np.mean(v)), 3))
            for (k, name), v in W.items()}


def params_for(name: str, base: dict) -> dict:
    p = dict(base) | BASE
    for k, v in SETTINGS[name].items():
        if k == "order":
            continue
        p[k] = round(base[k] * v, 6) if k in MULTIPLIED else v
    return p


def job_run(job):
    import torch

    from biocompute.runguard import Guard

    name, params, seed, pz, model, out = job
    order = SETTINGS[name].get("order", list(pz["maps"]))
    stem = job_key(name, {"params": params, "seed": seed, "proto": pz, "model": model, "order": order})
    if clv.stop_requested():
        raise clv.Stopped(f"{stem} before start")
    t_wall, g = time.time(), Guard(f"{name}_s{seed}", out)
    dev = D.build(params, seed, model)
    c = dev.culture
    lab = SO.electrode_groups(dev, pz["iso_um"])
    isolate_electrodes(dev, lab)
    row = {"name": name, "seed": seed, "params": params, "electrode_groups": lab.tolist(), "gaps": {}}
    for _ in range(int(round(pz["warm_s"] * 10))):
        dev.step(100.0)
    n_spk = 0
    for _ in range(int(round(pz["quiet_s"] * 10))):
        n_spk += len(dev.step(100.0).times_ms)
    row["electrode_hz"] = round(n_spk / pz["quiet_s"] / dev.n_channels, 3)
    for isi in order:
        stims, st_t, st_in, et, ec = pz["maps"][isi], [], [], [], []
        for s_ in range(8):
            for k in range(stims):
                if clv.stop_requested():
                    raise clv.Stopped(f"{stem} at {isi} ms pulse {s_}/{k} (redone on resume)")
                at = float(c.t_ms)
                chans = np.array([8 * w + s_ for w in range(4)] * 2)
                dev.stimulate(chans, np.array([0.0] * 4 + [pz["pulse_gap_ms"]] * 4), np.full(8, pz["amp"]))
                b = dev.step(float(isi))
                st_t.append(at)
                st_in.append(s_)
                et.append(at + b.times_ms)
                ec.append(b.channels.astype(np.int16))
                if g.due():
                    g.check(bool(torch.isfinite(c.v).all()), "culture.v has NaN/Inf")
                    g.beat(s_, 8, phase=f"map {isi} ms")
        T, CH, st_t, st_in = np.concatenate(et), np.concatenate(ec).astype(int), np.array(st_t), np.array(st_in)
        o = np.argsort(T, kind="stable")
        T, CH = T[o], CH[o]
        wires = []
        for w in range(4):
            d = np.stack([D.evoked(T, CH, st_t, 8 * w + r) for r in range(8)], 1)
            wires.append(SO.held_out_wires(d, st_in))
        row["gaps"][isi] = {"replies": group_replies(T, CH, st_t, st_in, lab),
                            "wires_kept": int(sum(x["keeps"] for x in wires)), "wires_found": int(sum(x["found"] for x in wires))}
    row["wall_s"] = round(time.time() - t_wall, 1)
    p = out / "jobs" / f"{stem}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.with_suffix(".tmp").write_text(json.dumps(row))
    p.with_suffix(".tmp").replace(p)
    g.beat(1, 1, force=True, wall_s=row["wall_s"])
    del dev, c
    torch.cuda.empty_cache()
    return row


def _job_safe(job):
    try:
        return job_run(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def load_row(job) -> dict | None:
    name, params, seed, pz, model, out = job
    order = SETTINGS[name].get("order", list(pz["maps"]))
    p = out / "jobs" / f"{job_key(name, {'params': params, 'seed': seed, 'proto': pz, 'model': model, 'order': order})}.json"
    return json.loads(p.read_text()) if p.exists() else None


def reading(rows: list[dict]) -> dict:
    out = {"electrode_hz": [r["electrode_hz"] for r in rows]}
    for isi in rows[0]["gaps"]:
        reps = [r["gaps"][isi]["replies"] for r in rows]
        out[isi] = {k: [round(float(np.mean(x[k])), 3) for x in reps] for k in reps[0] if not k.endswith("thirds")}
        out[isi]["same_main_thirds"] = np.mean([x["same_main_thirds"] for x in reps], 0).round(3).tolist()
        out[isi]["wires_kept"] = [r["gaps"][isi]["wires_kept"] for r in rows]
    s1, s2 = np.mean(out["1000"]["same_main"]), np.mean(out["200"]["same_main"])
    out["ratio_1s_to_200ms"] = round(float(s1 / s2), 3) if s2 else None
    return out


def table(res: dict) -> str:
    lines = [f"{'setting':18s} Hz     | same 200 ms: early main late | same 1 s: early main late | ratio | wires kept 200/1000 (of 8)"]
    for n, r in res["readings"].items():
        m = lambda isi, k: f"{np.mean(r[isi][k]):.2f}"  # noqa: E731
        lines.append(f"{n:18s} {np.mean(r['electrode_hz']):.2f}   | {m('200', 'same_early')} {m('200', 'same_main')} {m('200', 'same_late')}"
                     f"        | {m('1000', 'same_early')} {m('1000', 'same_main')} {m('1000', 'same_late')}"
                     f"     | {r['ratio_1s_to_200ms']} | {sum(r['200']['wires_kept'])}/{sum(r['1000']['wires_kept'])}")
    return "\n".join(lines)


def run(out: Path, workers: int, smoke: bool, score_only: bool, names: list[str]) -> dict:
    pz = PROTO | SMOKE_PROTO if smoke else dict(PROTO)
    model = dict(D.SMOKE_MODEL) if smoke else {}
    seeds = SEEDS[:1] if smoke else SEEDS
    base = dict(D.candidates(False))[SO.BASE]
    jobs = {(n, s_): (n, params_for(n, base), s_, pz, model, out) for n in names for s_ in seeds}
    if not score_only:
        todo = [j for j in jobs.values() if load_row(j) is None]
        if todo:
            threads = max(1, min(4, (os.cpu_count() or 4) // max(workers, 1)))
            res = clv.pool_map(_job_safe, todo, min(workers, len(todo)), threads)
            stopped = [r["stopped"] for r in res if "stopped" in r]
            if stopped:
                print(json.dumps({"stopped": len(stopped), "first": stopped[0]}), flush=True)
                raise SystemExit(0)
    rows = {n: [load_row(jobs[(n, s_)]) for s_ in seeds] for n in names}
    done = {n: v for n, v in rows.items() if all(r is not None for r in v)}
    return {"settings": {n: SETTINGS[n] for n in names}, "base": SO.BASE, "proto": pz, "seeds": seeds,
            "missing": sorted(set(names) - set(done)), "readings": {n: reading(v) for n, v in done.items()},
            "wall_s": {n: [r["wall_s"] for r in v] for n, v in done.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/reply_fade")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--settings", nargs="*", default=list(SETTINGS))
    a = ap.parse_args()
    import faulthandler

    faulthandler.register(signal.SIGUSR1)
    out, names = Path(a.out), a.settings
    if a.smoke:
        out, names = out / "smoke", ["base", "order_reversed"]
        if not a.score_only:
            shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": a.smoke, "workers": a.workers}), flush=True)
    res = run(out, a.workers, a.smoke, a.score_only, names)
    (out / "fade.json").write_text(json.dumps(res, indent=1, default=str))
    print(table(res), flush=True)
    print(json.dumps({"missing": res["missing"]}), flush=True)


if __name__ == "__main__":
    main()
