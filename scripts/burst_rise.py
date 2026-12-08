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
import drift_organoid as D  # noqa: E402
import finalspark_data as FD  # noqa: E402
import fit_organoid as F  # noqa: E402
import public_data_targets as PDT  # noqa: E402
import refit_grouped as G  # noqa: E402
import structure_organoid as S  # noqa: E402

from biocompute.runguard import Guard, job_key  # noqa: E402

ROOT = F.ROOT
SEEDS = (0, 1)
CHARGES = (80, 200, 450)
PROTO_KEYS = ("warm_s", "quiet_s", "check_s", "pulse_gap_ms", "amp")
RUN = dict(pause_s=30.0, gap_ms=10000.0, per_charge=20, chunk_ms=1000.0)
SMOKE_RUN = dict(pause_s=1.0, gap_ms=1000.0, per_charge=1, chunk_ms=1000.0)
RISE = dict(bin_ms=5.0, smooth_bins=3, pre_ms=500.0, post_ms=1500.0, base_ms=(-400.0, -200.0), lo=0.1, hi=0.9,
            max_peak_ms=1000.0, shape_ms=(-300.0, 300.0), min_per_source=5)
EVOKED = dict(bin_ms=10.0, to_ms=1000.0, from_ms=30.0, split_ms=100.0, late_ms=300.0)
DEAD = dict(ms=3.0, keep=0.5, seed=17)
THIN_SEED = 23
SPREAD = dict(min_spikes=15, bins_um=(0.0, 250.0, 450.0, 1000.0), local_x=2.0, spread_x=2.0, bin_floor_ms=5.0, extra_keeps=(0.2, 0.15))
GUARD_KEYS = ("spikes_quiet", "electrode_hz", "wells", "direct")


def cum_times(t_ms: np.ndarray):
    t = np.sort(np.asarray(t_ms, float))
    return lambda x: np.searchsorted(t, x)


def cum_counts(per_ms: np.ndarray):
    cs = np.r_[0, np.cumsum(per_ms)]
    return lambda x: cs[np.clip(np.floor(x).astype(int), 0, len(cs) - 1)]


def cross(c: np.ndarray, ip: int, level: float) -> int:
    below = np.flatnonzero(c[:ip + 1] < level)
    return int(below[-1] + 1) if len(below) else 0


def quartiles(x) -> list | None:
    x = np.asarray(x, float)
    return np.percentile(x, [25, 50, 75]).round(1).tolist() if len(x) else None


def rise(cum, bursts: list, r=RISE) -> dict:
    b = r["bin_ms"]
    edges = np.arange(-r["pre_ms"], r["post_ms"] + b / 2, b)
    i0 = int(round(r["pre_ms"] / b))
    nb = [int(round((x + r["pre_ms"]) / b)) for x in r["base_ms"]]
    half = int(round(r["shape_ms"][1] / b))
    k = np.ones(r["smooth_bins"]) / r["smooth_bins"]
    per, shapes = {"rise_10_90_ms": [], "lo_to_peak_ms": [], "start_to_peak_ms": [], "duration_ms": [], "spikes": []}, []
    for s, e in bursts:
        c = np.convolve(np.diff(cum(s + edges)).astype(float), k, "same")
        z = i0 + max(1, min(int(np.ceil((e - s) / b)), int(r["max_peak_ms"] / b)))
        ip = i0 + int(np.argmax(c[i0:z]))
        base, pk = float(c[nb[0]:nb[1]].mean()), float(c[ip])
        if pk <= base:
            continue
        lo, hi = cross(c, ip, base + r["lo"] * (pk - base)), cross(c, ip, base + r["hi"] * (pk - base))
        per["rise_10_90_ms"].append((hi - lo) * b)
        per["lo_to_peak_ms"].append((ip - lo) * b)
        per["start_to_peak_ms"].append((ip - i0) * b)
        per["duration_ms"].append(e - s)
        a, z_ = cum(np.array([s, e]))
        per["spikes"].append(float(z_ - a))
        mid = cross(c, ip, base + 0.5 * (pk - base))
        if half <= mid <= len(c) - half - 1:
            shapes.append((c[mid - half:mid + half + 1] - base) / (pk - base))
    return {"n": len(per["rise_10_90_ms"]), **per, "shapes": shapes}


def rise_summary(parts: list[dict], r=RISE) -> dict:
    keys = ("rise_10_90_ms", "lo_to_peak_ms", "start_to_peak_ms", "duration_ms", "spikes")
    out = {"bursts": sum(p["n"] for p in parts), "sources": len(parts)}
    out |= {k: quartiles([x for p in parts for x in p[k]]) for k in keys}
    meds = [float(np.median(p["rise_10_90_ms"])) for p in parts if p["n"] >= RISE["min_per_source"]]
    out["per_source_median_rise_10_90_ms"] = np.percentile(meds, [0, 25, 50, 75, 100]).round(1).tolist() if meds else None
    out["sources_scored"] = len(meds)
    sh = [s for p in parts for s in p["shapes"]]
    if sh:
        m = np.mean(sh, 0)
        ip = int(np.argmax(m))
        lo, hi = cross(m, ip, r["lo"] * m[ip]), cross(m, ip, r["hi"] * m[ip])
        out["shape"] = m.round(3).tolist()
        out["shape_rise_10_90_ms"] = (hi - lo) * r["bin_ms"]
    return out


def evoked(cum, stim_ms: np.ndarray, unit: float, ev=EVOKED) -> np.ndarray:
    edges = np.arange(0.0, ev["to_ms"] + ev["bin_ms"] / 2, ev["bin_ms"])
    return np.diff(cum(np.asarray(stim_ms, float)[:, None] + edges[None, :]), axis=1) / unit


def add_evoked(acc: dict, prof: np.ndarray, q: np.ndarray, hit: np.ndarray) -> None:
    for x in set(q.tolist()):
        for h in (True, False):
            m = (q == x) & (hit == h)
            if m.any():
                key = f"{x}_{'hit' if h else 'miss'}"
                n, s = acc.get(key, (0, 0.0))
                acc[key] = (n + int(m.sum()), s + prof[m].sum(0))


def evoked_summary(acc: dict, ev=EVOKED) -> dict:
    a, m, z = (int(round(x / ev["bin_ms"])) for x in (ev["from_ms"], ev["split_ms"], ev["late_ms"]))
    out = {}
    for key in sorted(acc, key=lambda k: (int(k.split("_")[0]), k)):
        n, s = acc[key]
        p = s / n
        tot = float(p[a:z].sum())
        out[key] = {"n": n, "peak_after_ms": float((a + int(np.argmax(p[a:]))) * ev["bin_ms"]),
                    "share_30_100": round(float(p[a:m].sum()) / tot, 3) if tot > 0 else None,
                    "profile": p.round(3).tolist()}
    return out


def dead_time(t_ms: np.ndarray, ch: np.ndarray, d=DEAD) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(d["seed"])
    keep = np.ones(len(t_ms), bool)
    u = rng.random(len(t_ms))
    for c in np.unique(ch):
        idx = np.flatnonzero(ch == c)
        idx = idx[np.argsort(t_ms[idx], kind="stable")]
        last = -np.inf
        for i in idx:
            if t_ms[i] - last < d["ms"] and u[i] >= d["keep"]:
                keep[i] = False
            else:
                last = t_ms[i]
    return t_ms[keep], ch[keep]


def ms_bursts(t_ms: np.ndarray, ch: np.ndarray, dur_s: float) -> list:
    _, _, nb, _ = PDT.network_bursts(t_ms / 1000.0, ch, dur_s, 8)
    return [(b[0] * 1000.0, b[1] * 1000.0) for b in nb]


def fs369_data() -> tuple:
    import real_pathways as RP

    rec = FD.load_record(FD.FS["fs369"], "fs369")
    keep = np.abs(rec["amp"]) <= S.ART_UV
    t, e = rec["t"][keep], rec["e"][keep]
    ev = FD.stim_events(rec["st"])
    orgs = [(t[(e // 8) == g], e[(e // 8) == g] - 8 * g) for g in range(4)]
    sessions = []
    for kind, idx in [("all8", x) for x in S.sweep_sessions(rec, ev)] + [("single", RP.find_mapping_session(ev))]:
        tt = ev["t"][idx]
        sessions.append((kind, idx, tt, S.quiet_before(ev, int(tt[0])), round(float(tt[0] - rec["t"][0]) / (3600 * FD.S), 1)))
    return ev, orgs, sessions


def quiet_of(tg: np.ndarray, eg: np.ndarray, span: tuple) -> tuple:
    wq = (tg >= span[0]) & (tg < span[1])
    return (tg[wq] - span[0]) / FD.MS, eg[wq], (span[1] - span[0]) / FD.S


def real_stretches() -> dict:
    _, orgs, sess = fs369_data()
    return {"fs369": [quiet_of(tg, eg, x[3]) for x in sess if x[3] is not None for tg, eg in orgs], "tum": list(tum_records())}


def tum_records():
    for p in sorted(PDT.fetch_tum(ROOT / "outputs/public_data/raw").glob("fs*-org*.mat")):
        ts, es, dur = PDT.tum_record(p)
        yield ts * 1000.0, es, dur


def real_side() -> dict:
    ev, orgs, sess = fs369_data()
    spont, acc, sessions = [], {}, []
    for kind, idx, tt, span, hour in sess:
        sessions.append({"kind": kind, "hour": hour, "quiet": span is not None})
        if span is None:
            continue
        q = np.array(S.charges(ev, idx))
        gap = np.r_[np.inf, np.diff(tt) / FD.MS]
        sel = (np.r_[np.diff(tt) / FD.MS, np.inf] >= EVOKED["to_ms"]) & (gap >= S.IGNITE["rested_ms"])
        for tg, eg in orgs:
            tq, cq, dur_s = quiet_of(tg, eg, span)
            spont.append(rise(cum_times(tq), ms_bursts(tq, cq, dur_s)))
            if kind != "all8":
                continue
            r = S.late_bursts((tg - tt[0]) / FD.MS, eg, (tt[sel] - tt[0]) / FD.MS, (tq, cq, dur_s), S.IGNITE["window_ms"])
            if r is None:
                continue
            unit = max(r["threshold"], 1.0) / r["span_ms"] * EVOKED["bin_ms"]
            prof = evoked(cum_times((tg - tt[0]) / FD.MS), (tt[sel] - tt[0]) / FD.MS, unit)
            add_evoked(acc, prof, q[sel], np.array(r["late"]) >= r["threshold"])
    tum = [rise(cum_times(t), ms_bursts(t, e, dur)) for t, e, dur in tum_records()]
    return {"sessions": sessions, "fs369": rise_summary(spont), "tum": rise_summary(tum), "evoked": evoked_summary(acc)}


def model_xy() -> np.ndarray:
    from biocompute.mea.electrodes import MEA, make_mea_config

    return MEA(make_mea_config("fs8", seed=0), torch.zeros((4, 3)), torch.device("cpu")).xy[:8].astype(float)


def onsets(t_ms: np.ndarray, ch: np.ndarray, dur_s: float) -> list[tuple[float, float, dict]]:
    _, _, nb, bl = PDT.network_bursts(t_ms / 1000.0, ch, dur_s, 8)
    starts, out = np.array([x[0] for x in bl]) * 1000.0, []
    for s, e, _ in nb:
        s, e, on = s * 1000.0, e * 1000.0, {}
        for j in range(np.searchsorted(starts, s), np.searchsorted(starts, e, "right")):
            on.setdefault(int(bl[j][2]), float(starts[j]))
        out.append((s, e, on))
    return out


def spread(t_ms: np.ndarray, ch: np.ndarray, dur_s: float, dist: np.ndarray, sp=SPREAD) -> dict:
    by_ch = {c: np.sort(t_ms[ch == c]) for c in range(8)}
    spans, lags, per_ch, width = [], [], {c: [] for c in range(8)}, []
    for s, e, on in onsets(t_ms, ch, dur_s):
        lead = min(on, key=on.get)
        spans.append(max(on.values()) - on[lead])
        width.append(len(on))
        lags += [(float(dist[lead, c]), on[c] - on[lead]) for c in on if c != lead]
        for c, a in on.items():
            if np.searchsorted(by_ch[c], e) - np.searchsorted(by_ch[c], a) >= sp["min_spikes"]:
                per_ch[c].append((a, e))
    return {"spans": spans, "lags": lags, "channels": width,
            "parts": [rise(cum_times(by_ch[c]), per_ch[c]) for c in range(8) if per_ch[c]]}


def spread_summary(rows: list[dict], sp=SPREAD) -> dict:
    lags = np.array([x for r in rows for x in r["lags"]], float).reshape(-1, 2)
    b = sp["bins_um"]
    return {"bursts": sum(len(r["spans"]) for r in rows), "onset_span_ms": quartiles([x for r in rows for x in r["spans"]]),
            "channels_per_burst": quartiles([x for r in rows for x in r["channels"]]),
            "lag_by_distance_um": {f"{int(lo)}-{int(hi)}": quartiles(lags[(lags[:, 0] > lo) & (lags[:, 0] <= hi), 1])
                                   for lo, hi in zip(b[:-1], b[1:])},
            "pairs_by_distance_um": {f"{int(lo)}-{int(hi)}": int(((lags[:, 0] > lo) & (lags[:, 0] <= hi)).sum())
                                     for lo, hi in zip(b[:-1], b[1:])},
            "electrode_rise": rise_summary([p for r in rows for p in r["parts"]]), "electrode_hz_in_burst": in_burst_hz(rows)}


def in_burst_hz(rows: list[dict]) -> float | None:
    x = [n / d * 1000.0 for r in rows for p in r["parts"] for n, d in zip(p["spikes"], p["duration_ms"]) if d > 0]
    return round(float(np.median(x)), 1) if x else None


def real_spread() -> dict:
    dist = S.pair_dist(S.FS_XY)
    _, orgs, sess = fs369_data()
    fs = [spread(*quiet_of(tg, eg, span), dist) for _, _, _, span, _ in sess if span is not None for tg, eg in orgs]
    return {"fs369": spread_summary(fs), "tum": spread_summary([spread(t, e, dur, dist) for t, e, dur in tum_records()])}


def model_spread(npz: list[Path], quiet_s: float, keep: float = 1.0) -> dict:
    dist, rows, rng = S.pair_dist(model_xy()), [], np.random.default_rng(THIN_SEED)
    for p in npz:
        z = np.load(p)
        for w in range(4):
            m = (z["quiet_ch"] >= 8 * w) & (z["quiet_ch"] < 8 * w + 8)
            t, c = z["quiet_t_ms"][m], z["quiet_ch"][m] - 8 * w
            k = rng.random(len(t)) < keep
            rows.append(spread(t[k], c[k], quiet_s, dist))
    return spread_summary(rows) | {"keep": keep}


def spread_reading(real: dict, model: dict, rule=SPREAD, keys=("fs369", "tum")) -> dict:
    med = lambda s: s["electrode_rise"]["rise_10_90_ms"][1] if s["electrode_rise"]["rise_10_90_ms"] else None  # noqa: E731
    out = {}
    for k in keys:
        r = real[k]
        out[k] = {"electrode_rise_x_model": round(med(r) / med(model), 2) if med(r) and med(model) else None,
                  "onset_span_x_model": round(r["onset_span_ms"][1] / max(model["onset_span_ms"][1], rule["bin_floor_ms"]), 2)}
        out[k] |= {"local": bool(out[k]["electrode_rise_x_model"] and out[k]["electrode_rise_x_model"] >= rule["local_x"]),
                   "spreads": out[k]["onset_span_x_model"] >= rule["spread_x"]}
    return out


def job_run(job, on_step=None, after=None) -> dict:
    name, params, seed, pz, rz, sweep, model, expect, out = job
    stem = job_key(name, {"params": params, "seed": seed, "proto": pz, "run": rz, "sweep": sweep, "model": model})
    t_wall, g = time.time(), Guard(f"{name}_s{seed}", out)
    dev = D.build(params, seed, model)
    c = dev.culture
    dev.keep_raster = True
    lab = S.electrode_groups(dev)
    row = {"name": name, "key": stem, "seed": seed, "direct": S.direct_fired(dev, lab, pz["amp"])}
    n, wells = c.cfg.n_neurons, c.cfg.wells
    ar = torch.arange(c.n, device=c.device)
    M = torch.zeros(c.n, wells, device=c.device)
    M[ar, ar // n] = c.excitatory.to(c.device).float()
    per_sub = int(round(1.0 / c.cfg.dt_ms))

    def chunk(ms: float):
        a = float(c.t_ms)
        b = dev.step(ms)
        if on_step is not None:
            on_step(a, dev)
        per = (dev.last_raster.float() @ M).reshape(-1, per_sub, wells).sum(1)
        return a + b.times_ms, b.channels.astype(np.int16), per.round().to(torch.int32).cpu().numpy()

    for _ in range(int(round(pz["warm_s"] * 10))):
        dev.step(100.0)
    t0, ts, chs, pers = float(c.t_ms), [], [], []
    n_q = int(round(pz["quiet_s"] * 10))
    for i in range(n_q):
        if clv.stop_requested():
            raise clv.Stopped(f"{stem} at quiet step {i}/{n_q} (redone on resume)")
        a, ch, per = chunk(100.0)
        ts.append((a - t0) / 1000.0)
        chs.append(ch)
        pers.append(per)
        if g.due():
            g.check(bool(torch.isfinite(c.v).all()), "culture.v has NaN/Inf")
            g.beat(i, n_q, phase="quiet")
    t, ch = np.concatenate(ts), np.concatenate(chs).astype(int)
    row |= {"spikes_quiet": int(len(t)), "electrode_hz": round(len(t) / pz["quiet_s"] / dev.n_channels, 3),
            "wells": [F.well_measures((t, ch), None, w, pz["quiet_s"]) for w in range(4)]}
    if expect is not None:
        same = json.loads(json.dumps({k: row[k] for k in GUARD_KEYS})) == expect
        g.check(same, "quiet phase does not repeat the stored pre-test row")
        row["repeats_pretest"] = same
    quiet_per = np.concatenate(pers)
    for _ in range(int(round(rz["pause_s"] * 1000 / rz["chunk_ms"]))):
        dev.step(rz["chunk_ms"])
    et, ec, ep, st, dropped = [], [], [], [], dev.pulses_dropped
    for i, q in enumerate(sweep):
        if clv.stop_requested():
            raise clv.Stopped(f"{stem} at pulse {i}/{len(sweep)} (redone on resume)")
        st.append(float(c.t_ms))
        chans = np.array([8 * w + x for w in range(4) for x in range(8)] * 2)
        k = len(chans) // 2
        dev.stimulate(chans, np.r_[np.zeros(k), np.full(k, pz["pulse_gap_ms"])], np.full(2 * k, q / F.MAX_PC))
        for _ in range(int(round(rz["gap_ms"] / rz["chunk_ms"]))):
            a, cc, per = chunk(rz["chunk_ms"])
            et.append(a)
            ec.append(cc)
            ep.append(per)
        if g.due():
            g.check(bool(torch.isfinite(c.v).all()), "culture.v has NaN/Inf")
            g.beat(i, len(sweep), phase="sweep")
    g.check(dev.pulses_dropped == dropped, f"{dev.pulses_dropped - dropped} pulses dropped")
    p = out / "jobs" / f"{stem}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    swept = dict(sweep_t_ms=np.concatenate(et), sweep_ch=np.concatenate(ec).astype(int), sweep_per_ms=np.concatenate(ep),
                 sweep_start_ms=st[0], stim_ms=np.array(st), charges=np.array(sweep)) if st else {}
    np.savez_compressed(p.with_suffix(".tmp.npz"), quiet_t_ms=t * 1000.0, quiet_ch=ch, quiet_per_ms=quiet_per, **swept,
                        n_exc=int(M.sum(0)[0].item()))
    p.with_suffix(".tmp.npz").replace(p)
    row["wall_s"] = round(time.time() - t_wall, 1)
    p.with_suffix(".json").write_text(json.dumps(row))
    g.beat(1, 1, force=True, wall_s=row["wall_s"])
    if after is not None:
        after(dev, g, stem)
    return row


def thinned(npz: list[Path], quiet_s: float, real_spikes: float) -> tuple[float, dict]:
    spb = []
    for p in npz:
        z = np.load(p)
        for w in range(4):
            m = (z["quiet_ch"] >= 8 * w) & (z["quiet_ch"] < 8 * w + 8)
            tq, cq = z["quiet_t_ms"][m], z["quiet_ch"][m] - 8 * w
            spb += [float(np.sum((tq >= a) & (tq < b))) for a, b in ms_bursts(tq, cq, quiet_s)]
    keep = min(1.0, real_spikes / float(np.median(spb))) if spb else 1.0
    rng, parts = np.random.default_rng(THIN_SEED), []
    for p in npz:
        z = np.load(p)
        for w in range(4):
            m = (z["quiet_ch"] >= 8 * w) & (z["quiet_ch"] < 8 * w + 8)
            tq, cq = z["quiet_t_ms"][m], z["quiet_ch"][m] - 8 * w
            bursts = ms_bursts(tq, cq, quiet_s)
            parts.append(rise(cum_times(tq[rng.random(len(tq)) < keep]), bursts))
    return round(keep, 4), rise_summary(parts)


def model_side(npz: list[Path], quiet_s: float, real_spikes: float | None = None) -> dict:
    raw, dead, neuron, acc, nacc = [], [], [], {}, {}
    for p in npz:
        z = np.load(p)
        q, st, n_exc = z["charges"], z["stim_ms"], int(z["n_exc"])
        t0 = float(z["sweep_start_ms"])
        for w in range(4):
            m = (z["quiet_ch"] >= 8 * w) & (z["quiet_ch"] < 8 * w + 8)
            tq, cq = z["quiet_t_ms"][m], z["quiet_ch"][m] - 8 * w
            bursts = ms_bursts(tq, cq, quiet_s)
            raw.append(rise(cum_times(tq), bursts))
            neuron.append(rise(cum_counts(z["quiet_per_ms"][:, w]), bursts))
            td, cd = dead_time(tq, cq)
            dead.append(rise(cum_times(td), ms_bursts(td, cd, quiet_s)))
            ms = (z["sweep_ch"] >= 8 * w) & (z["sweep_ch"] < 8 * w + 8)
            r = S.late_bursts(z["sweep_t_ms"][ms] - t0, z["sweep_ch"][ms] - 8 * w, st - t0, (tq, cq, quiet_s), S.IGNITE["window_ms"])
            if r is None:
                continue
            hit = np.array(r["late"]) >= r["threshold"]
            unit = max(r["threshold"], 1.0) / r["span_ms"] * EVOKED["bin_ms"]
            add_evoked(acc, evoked(cum_times(z["sweep_t_ms"][ms] - t0), st - t0, unit), q, hit)
            add_evoked(nacc, evoked(cum_counts(z["sweep_per_ms"][:, w]), st - t0, n_exc), q, hit)
    out = {"electrode": rise_summary(raw), "electrode_dead_time": rise_summary(dead), "neurons": rise_summary(neuron),
           "evoked": evoked_summary(acc), "evoked_neurons_per_exc": evoked_summary(nacc)}
    if real_spikes:
        out["thin_keep"], out["electrode_thinned"] = thinned(npz, quiet_s, real_spikes)
    return out


def reading(real: dict, model: dict) -> dict:
    pick = lambda s: {k: s.get(k) for k in ("bursts", "rise_10_90_ms", "lo_to_peak_ms", "start_to_peak_ms", "duration_ms",  # noqa: E731
                                            "spikes", "per_source_median_rise_10_90_ms", "sources_scored", "shape_rise_10_90_ms")}
    ev = lambda d: {k: {x: v[x] for x in ("n", "peak_after_ms", "share_30_100")} for k, v in d.items()  # noqa: E731
                    if int(k.split("_")[0]) in CHARGES}
    return {"spont": {"fs369": pick(real["fs369"]), "tum": pick(real["tum"]), "model": pick(model["electrode"]),
                      "model_dead_time": pick(model["electrode_dead_time"]), "model_neurons": pick(model["neurons"])}
            | ({"model_thinned": pick(model["electrode_thinned"]) | {"keep": model["thin_keep"]}} if "electrode_thinned" in model else {}),
            "evoked": {"fs369": ev(real["evoked"]), "model": ev(model["evoked"])}}


def rise_setup(smoke: bool, out: Path) -> tuple:
    src = S.SMOKE_PROTO if smoke else G.PROTO
    pz = {k: src.get(k, G.PROTO[k]) for k in PROTO_KEYS}
    rz = SMOKE_RUN if smoke else RUN
    sweep = list(CHARGES) if smoke else [q for q in S.real_sweep(rz["per_charge"]) if q in CHARGES]
    model = dict(D.SMOKE_MODEL) if smoke else {}
    params = G.pretest_params(G.IGNITE_ARM, dict(D.candidates(False))[S.BASE])
    seeds = SEEDS[:1] if smoke else SEEDS
    expect = {}
    for s_ in seeds:
        old = None if smoke else S.load_row((f"p_{G.IGNITE_ARM}", params, s_, G.protocol(False), {}, ROOT / "outputs/refit_grouped"))
        if not smoke and old is None:
            raise SystemExit(f"GUARD FAIL: no stored pre-test row for seed {s_}")
        expect[s_] = None if old is None else {k: old[k] for k in GUARD_KEYS}
    return [("rise", params, s_, pz, rz, sweep, model, expect[s_], out) for s_ in seeds], pz, rz, sweep, params, seeds


def stem(j) -> str:
    return job_key(j[0], {"params": j[1], "seed": j[2], "proto": j[3], "run": j[4], "sweep": j[5], "model": j[6]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/burst_rise")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--spread", action="store_true")
    a = ap.parse_args()
    import faulthandler

    faulthandler.register(signal.SIGUSR1)
    torch.set_num_threads(4)
    out = Path(a.out) / "smoke" if a.smoke else Path(a.out)
    if a.smoke and not a.score_only:
        shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    jobs, pz, rz, sweep, params, seeds = rise_setup(a.smoke, out)
    print(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": a.smoke, "workers": a.workers, "pulses": len(sweep)}),
          flush=True)
    if not a.score_only:
        todo = [j for j in jobs if not (out / "jobs" / f"{stem(j)}.npz").exists()]
        if todo:
            res = clv.pool_map(_job_safe, todo, min(a.workers, len(todo)), 4)
            stopped = [r["stopped"] for r in res if "stopped" in r]
            if stopped:
                print(json.dumps({"stopped": len(stopped), "first": stopped[0]}), flush=True)
                raise SystemExit(0)
    if a.spread:
        npz = [out / "jobs" / f"{stem(j)}.npz" for j in jobs]
        real, model_res = real_spread(), model_spread(npz, pz["quiet_s"])
        for k in ("fs369", "tum"):
            keep = round(min(1.0, real[k]["electrode_hz_in_burst"] / model_res["electrode_hz_in_burst"]), 3)
            model_res[f"thinned_to_{k}"] = model_spread(npz, pz["quiet_s"], keep)
        for keep in SPREAD["extra_keeps"]:
            model_res[f"thinned_{keep}"] = model_spread(npz, pz["quiet_s"], keep)
        res = {"spread": SPREAD, "rise": RISE, "seeds": list(seeds), "real": real, "model": model_res,
               "data": "fs369 (FinalSpark, confidential, research use with citation): quiet half hours before the 3 whole-array "
                       "sweeps and the hour-309 session; TU Munich organoids recorded on FinalSpark's Neuroplatform, Zenodo "
                       "10.5281/zenodo.22755004 (CC-BY 4.0); the model's quiet phase of the burst_rise run",
               "reading": spread_reading(real, model_res),
               "reading_thinned": {k: spread_reading({k: real[k]}, model_res[f"thinned_to_{k}"], keys=(k,))[k] for k in ("fs369", "tum")}}
        (out / "spread.json").write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps(res["reading"], indent=1), flush=True)
        return
    rows = [json.loads((out / "jobs" / f"{stem(j)}.json").read_text()) for j in jobs]
    real = real_side()
    spb = real["fs369"]["spikes"]
    model_res = model_side([out / "jobs" / f"{stem(j)}.npz" for j in jobs], pz["quiet_s"], spb[1] if spb else None)
    res = {"proto": pz, "run": rz, "sweep": {"pulses": len(sweep), "by_charge_pc": {str(q): sweep.count(q) for q in CHARGES},
                                             "source": "fs369's first whole-array sweep (FinalSpark, confidential), its first pulses "
                                                       "at 80, 200 and 450 pC in order"},
           "rise": RISE, "evoked_bins": EVOKED, "dead_time": DEAD, "arm": params, "seeds": list(seeds),
           "guard_pretest_repeat": {f"s{r['seed']}": r.get("repeats_pretest") for r in rows}, "wall_s": [r["wall_s"] for r in rows],
           "data": "fs369 (FinalSpark, confidential, research use with citation): quiet half hours before the 3 whole-array sweeps "
                   "and the hour-309 session, the sweeps' rested pulses; TU Munich organoids recorded on FinalSpark's Neuroplatform, "
                   "Zenodo 10.5281/zenodo.22755004 (CC-BY 4.0)",
           "real": real, "model": model_res, "reading": reading(real, model_res)}
    (out / "burst_rise.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res["reading"], indent=1), flush=True)


def _job_safe(job):
    try:
        return job_run(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


if __name__ == "__main__":
    main()
