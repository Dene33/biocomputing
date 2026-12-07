from __future__ import annotations

import argparse
import base64
import gzip
import json
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import burst_readiness as BRD  # noqa: E402
import burst_rise as BR  # noqa: E402
import closed_loop_vestibular as clv  # noqa: E402
import finalspark_data as FD  # noqa: E402
import fit_organoid as F  # noqa: E402
import group_screen as GS  # noqa: E402
import public_data_targets as PDT  # noqa: E402
import refit_grouped as G  # noqa: E402
import structure_organoid as S  # noqa: E402

from biocompute.runguard import GuardFail  # noqa: E402

ROOT = F.ROOT
OUT = ROOT / "outputs/replay_page"
SINGLE = {k: G.IGNITE_RUN[k] for k in ("pause_s", "single_pc", "single_n", "gap_ms")}
SMOKE_SINGLE = {k: G.SMOKE_IGNITE[k] for k in SINGLE}
COMBO_SEED, COMBO_SCALE = 0, 1.1
SLOW_SEED = 0
SLOW_KEEP = (("control", 1.1), ("nmda_x4_conductance_1", 1.021), ("nmda_x8", 0.938))
BLOCK = 4000
STORED = {"rise": ROOT / "outputs/burst_rise", "combo": ROOT / "outputs/group_screen_combo", "slow": ROOT / "outputs/group_screen_slow"}
RISE_ARRAYS = ("quiet_t_ms", "quiet_ch", "quiet_per_ms", "sweep_t_ms", "sweep_ch", "sweep_per_ms", "stim_ms", "charges")
PAGE = OUT / "replay.html"
TEMPLATE = Path(__file__).with_name("replay_page.html")
MERGE_S = BRD.SILENCE["merge_s"]
MIN_BURSTS = S.IGNITE["min_bursts"]
PULSE_MS = (-500.0, 1500.0)
FIX_QUIET_S = 300.0
NEXT_EDGES_S = (0.5, 1.0, 2.0, 3.5, 5.0, 7.5, 10.5)
VARIANTS = {"control": "base model", "adapt_e_0.5s": "excitatory adaptation 0.5 s", "facil_10s": "facilitation 10 s",
            "adapt_e_0.5s_facil_5s": "excitatory adaptation 0.5 s + facilitation 5 s",
            "adapt_e_0.5s_facil_10s": "excitatory adaptation 0.5 s + facilitation 10 s",
            "nmda_x4_conductance_1": "slow NMDA excitation x4 + conductance synapses", "nmda_x8": "slow NMDA excitation x8"}


def sub(smoke: bool) -> str:
    return "smoke" if smoke else ""


def flat(t: list, i: list) -> tuple[np.ndarray, np.ndarray]:
    return (np.concatenate(t) if t else np.zeros(0, np.int32)), (np.concatenate(i) if i else np.zeros(0, np.int32))


class RiseTape:
    def __init__(self, ref: dict | None, chunks: list[tuple[int, int, str]]):
        self.ref, self.chunks, self.calls, self.t, self.i, self.t0, self.M = ref, chunks, 0, [], [], None, None

    def __call__(self, a: float, dev) -> None:
        c, R = dev.culture, dev.last_raster
        if self.t0 is None:
            self.t0 = a
            n, wells = c.cfg.n_neurons, c.cfg.wells
            ar = torch.arange(c.n, device=c.device)
            self.M = torch.zeros(c.n, wells, device=c.device)
            self.M[ar, ar // n] = c.excitatory.to(c.device).float()
        t, i = R.nonzero(as_tuple=True)
        self.t.append((t + int(round(a / c.cfg.dt_ms))).to(torch.int32).cpu().numpy())
        self.i.append(i.to(torch.int32).cpu().numpy())
        if self.ref is not None and self.calls < len(self.chunks):
            lo, hi, key = self.chunks[self.calls]
            got = (R.float() @ self.M).sum(0).round().to(torch.int64).cpu().numpy()
            want = self.ref[key][lo:hi].sum(0)
            if not np.array_equal(got, want):
                raise GuardFail(f"chunk {self.calls} ({key} {lo}-{hi} ms): excitatory spikes {got.tolist()} != stored {want.tolist()}")
        self.calls += 1


def rise_chunks(pz: dict, rz: dict, n_pulses: int) -> list[tuple[int, int, str]]:
    q = [(k * 100, (k + 1) * 100, "quiet_per_ms") for k in range(int(round(pz["quiet_s"] * 10)))]
    per = int(round(rz["gap_ms"] / rz["chunk_ms"]))
    c = int(rz["chunk_ms"])
    return q + [(k * c, (k + 1) * c, "sweep_per_ms") for k in range(n_pulses * per)]


def single_phase(dev, g, stem: str, sz: dict, pulse_gap_ms: float, tape: RiseTape) -> dict:
    c, ck = dev.culture, S.IGNITE["chunk_ms"]
    for _ in range(int(round(sz["pause_s"] * 1000 / ck))):
        a = float(c.t_ms)
        dev.step(ck)
        tape(a, dev)
    et, ec, st, dropped = [], [], [], dev.pulses_dropped
    for k in range(sz["single_n"]):
        if clv.stop_requested():
            raise clv.Stopped(f"{stem} at single pulse {k}/{sz['single_n']} (redone on resume)")
        st.append(float(c.t_ms))
        chans = np.array([8 * w + k % 8 for w in range(4)] * 2)
        dev.stimulate(chans, np.r_[np.zeros(4), np.full(4, pulse_gap_ms)], np.full(8, sz["single_pc"] / F.MAX_PC))
        for _ in range(int(round(sz["gap_ms"] / ck))):
            a = float(c.t_ms)
            b = dev.step(ck)
            tape(a, dev)
            et.append(a + b.times_ms)
            ec.append(b.channels.astype(np.int16))
        if g.due():
            g.check(bool(torch.isfinite(c.v).all()), "culture.v has NaN/Inf")
            g.beat(k, sz["single_n"], phase="single")
    g.check(dev.pulses_dropped == dropped, f"{dev.pulses_dropped - dropped} single pulses dropped")
    T, CH = np.concatenate(et), np.concatenate(ec).astype(int)
    o = np.argsort(T, kind="stable")
    return {"single_t_ms": T[o], "single_ch": CH[o], "single_stim_ms": np.array(st), "single_el": np.arange(sz["single_n"]) % 8}


def same_rise(mine: Path, stored: Path) -> list[str]:
    a, b = np.load(mine), np.load(stored)
    bad = [k for k in RISE_ARRAYS if not np.array_equal(a[k], b[k])]
    ra, rb = (json.loads(p.with_suffix(".json").read_text()) for p in (mine, stored))
    return bad + [k for k in rb if k != "wall_s" and ra.get(k) != rb[k]]


def rec_rise(job, smoke: bool) -> dict:
    stem = BR.stem(job)
    rec = job[-1] / "rec" / f"{stem}.npz"
    if rec.exists():
        return {"done": stem}
    stored = STORED["rise"] / sub(smoke) / "jobs" / f"{stem}.npz"
    if not stored.exists():
        raise GuardFail(f"no stored burst_rise run {stored}")
    ref = dict(np.load(stored))
    pz, rz, sweep = job[3], job[4], job[5]
    tape = RiseTape(ref, rise_chunks(pz, rz, len(sweep)))
    sz = SMOKE_SINGLE if smoke else SINGLE
    keep = {}

    def after(dev, g, st):
        c = dev.culture
        keep.update(single_phase(dev, g, st, sz, pz["pulse_gap_ms"], tape))
        keep.update(pos=c.pos.cpu().numpy().astype(np.float32), exc=c.excitatory.cpu().numpy().astype(bool),
                    group=c.group.cpu().numpy().astype(np.int8), xy=np.asarray(dev.mea.xy, np.float32),
                    n_per_well=c.cfg.n_neurons, dt_ms=c.cfg.dt_ms, quiet_t0_ms=tape.t0, single_pc=sz["single_pc"])

    BR.job_run(job, on_step=tape, after=after)
    bad = same_rise(job[-1] / "jobs" / f"{stem}.npz", stored)
    if bad:
        raise GuardFail(f"{stem} does not repeat the stored burst_rise run: {bad}")
    t, i = flat(tape.t, tape.i)
    rec.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(rec.with_suffix(".tmp.npz"), t_step=t, neuron=i, **keep)
    rec.with_suffix(".tmp.npz").replace(rec)
    return {"done": stem, "spikes": int(len(t))}


class GroupTape:
    def __init__(self, keep: list[int], n_per: int, wells: int, n_exc: int, per_ms: int, ref: np.ndarray | None, warm: int,
                 quiet: int):
        self.keep, self.n_per, self.wells, self.ne, self.per_ms = keep, n_per, wells, n_exc, per_ms
        self.ref, self.warm, self.quiet = ref, warm, quiet
        self.k = self.j = self.done = 0
        self.idx = self.buf = self.ce = None
        self.acc = None if ref is None else np.zeros(ref.shape, np.int64)
        self.t, self.i = [], []

    def __call__(self, spikes: torch.Tensor) -> None:
        if self.idx is None:
            self.idx = torch.cat([torch.arange(w * self.n_per, (w + 1) * self.n_per) for w in self.keep]).to(spikes.device)
            self.buf = torch.zeros(BLOCK, len(self.idx), dtype=torch.bool, device=spikes.device)
            self.ce = torch.zeros(BLOCK, self.wells, dtype=torch.int64, device=spikes.device)
        self.buf[self.j] = spikes[self.idx]
        if self.ref is not None:
            self.ce[self.j] = spikes.view(self.wells, self.n_per)[:, : self.ne].sum(1)
        self.j += 1
        self.k += 1
        if self.j == BLOCK:
            self.flush()

    def flush(self) -> None:
        if not self.j:
            return
        k0 = self.k - self.j
        t, i = self.buf[: self.j].nonzero(as_tuple=True)
        self.t.append((t + k0).to(torch.int32).cpu().numpy())
        self.i.append(i.to(torch.int32).cpu().numpy())
        if self.ref is not None:
            q = np.arange(k0, self.k) - self.warm
            m = (q >= 0) & (q < self.quiet)
            if m.any():
                np.add.at(self.acc, q[m] // self.per_ms, self.ce[: self.j].cpu().numpy()[m])
                upto = (int(q[m].max()) + 1) // self.per_ms
                if not np.array_equal(self.acc[self.done:upto], self.ref[self.done:upto]):
                    raise GuardFail(f"quiet ms {self.done}-{upto}: excitatory spikes differ from the stored run")
                self.done = upto
        self.j = 0


def group_jobs(smoke: bool) -> list[tuple]:
    params = GS.base_params()
    pz = GS.COMBO_PROTO | GS.SMOKE_PROTO if smoke else dict(GS.COMBO_PROTO)
    combo = GS.combo_jobs(params, pz, (COMBO_SEED,), smoke, OUT / "combo" / sub(smoke))[0]
    scales = ({p: v[:1] for p, v in GS.PILOT_SCALES.items()} if smoke
              else {p: tuple(v) for p, v in json.loads((STORED["slow"] / "slow_screen.json").read_text())["scales"].items()})
    slow = ("slow", params, SLOW_SEED, GS.slow_proto(smoke), smoke, OUT / "slow" / sub(smoke), GS.slow_arms(smoke, scales))
    return [combo, slow]


def kept(job, smoke: bool) -> list[int]:
    arms = job[6]
    if job[0] == "combo":
        return [w for w, (_, _, s) in enumerate(arms) if s == COMBO_SCALE]
    return list(range(len(arms))) if smoke else [w for w, (p, _, s) in enumerate(arms) if (p, s) in SLOW_KEEP]


def rec_group(job, smoke: bool) -> dict:
    name, params, seed, pz, _, out, arms = job
    stem = GS.stem_of(job)
    rec = out / "rec" / f"{stem}.npz"
    if rec.exists():
        return {"done": stem}
    stored = STORED[name] / sub(smoke) / "jobs" / f"{stem}.json"
    if not stored.exists():
        raise GuardFail(f"no stored run {stored}")
    ref = np.load(stored.with_suffix(".npz"))["ce"] if pz.get("trace") else None
    old = json.loads(stored.read_text())
    cfg = GS.group_config(params, seed, len(arms), smoke)
    n_per, n_exc = cfg.n_neurons, old["n_exc"]
    per_ms = int(round(1.0 / cfg.dt_ms))
    keep = kept(job, smoke)
    tape = GroupTape(keep, n_per, len(arms), n_exc, per_ms, ref, int(round(pz["warm_s"] * 1000 * per_ms)),
                     int(round(pz["quiet_s"] * 1000 * per_ms)))
    row = GS.job_run(job, on_step=tape)
    tape.flush()
    probe = GS.Group(cfg)
    pos = probe.pos[:n_per].cpu().numpy().astype(np.float32)
    del probe
    bad = [k for k in old if k not in ("wall_s",) and row.get(k) != old[k]]
    if ref is not None:
        mine = np.load(out / "jobs" / f"{stem}.npz")
        bad += [k for k in ("ce", "ci", "st") if not np.array_equal(mine[k], np.load(stored.with_suffix(".npz"))[k])]
    if bad:
        raise GuardFail(f"{stem} does not repeat the stored run: {bad}")
    t, i = flat(tape.t, tape.i)
    kicks = GS.schedule(pz) if pz.get("repeats") else []
    rec.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(rec.with_suffix(".tmp.npz"), t_step=t, neuron=i, keep=np.array(keep), pos=pos, n_per=n_per, n_exc=n_exc,
                        dt_ms=cfg.dt_ms, warm_s=pz["warm_s"], quiet_s=pz["quiet_s"], kick_sizes=np.array(kicks),
                        kick_gap_s=pz.get("gap_s", 0.0), parts=np.array([arms[w][0] for w in keep]),
                        scales=np.array([arms[w][2] for w in keep]))
    rec.with_suffix(".tmp.npz").replace(rec)
    return {"done": stem, "spikes": int(len(t)), "wells": [f"{arms[w][0]}@{arms[w][2]}" for w in keep]}


def rec_job(task) -> dict:
    kind, job, smoke = task
    return rec_rise(job, smoke) if kind == "rise" else rec_group(job, smoke)


def _rec_safe(task):
    try:
        return rec_job(task)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def record(workers: int, smoke: bool) -> list[dict]:
    rise_jobs = BR.rise_setup(smoke, OUT / "rise" / sub(smoke))[0]
    tasks = [("rise", j, smoke) for j in rise_jobs] + [("group", j, smoke) for j in group_jobs(smoke)]
    res = clv.pool_map(_rec_safe, tasks, min(workers, len(tasks)), 4)
    stopped = [r["stopped"] for r in res if "stopped" in r]
    if stopped:
        print(json.dumps({"stopped": len(stopped), "first": stopped[0]}), flush=True)
        raise SystemExit(0)
    return res


def pack(a: np.ndarray) -> str:
    return base64.b64encode(gzip.compress(np.ascontiguousarray(a).tobytes(), 6, mtime=0)).decode()


def deltas(t_ms: np.ndarray, res: float) -> str:
    ti = np.round(np.asarray(t_ms, float) * res).astype(np.int64)
    return pack(np.diff(ti, prepend=0).astype(np.int32))


def spikes(t_ms: np.ndarray, ch: np.ndarray) -> dict:
    o = np.argsort(t_ms, kind="stable")
    return {"n": int(len(o)), "res": 10, "t": deltas(np.asarray(t_ms)[o], 10), "c": pack(np.asarray(ch)[o].astype(np.uint8))}


def neurons(t_ms: np.ndarray, nid: np.ndarray) -> dict:
    o = np.argsort(t_ms, kind="stable")
    return {"n": int(len(o)), "res": 2, "t": deltas(np.asarray(t_ms)[o], 2), "i": pack(np.asarray(nid)[o].astype(np.uint16))}


def gap_stats(st: np.ndarray, en: np.ndarray) -> dict:
    gaps = st[1:] - en[:-1]
    if not len(gaps):
        return {"median_gap_s": None, "under_10_5": None, "next_counts": None}
    h = np.histogram(gaps, np.r_[NEXT_EDGES_S, np.inf])[0]
    return {"median_gap_s": round(float(np.median(gaps)), 1), "under_10_5": round(float(np.mean(gaps < 10.5)), 2),
            "next_counts": [int(np.sum(gaps < NEXT_EDGES_S[0])), *h.tolist()]}


def stretch(t_ms: np.ndarray, ch: np.ndarray, dur_s: float, label: str, source: str, layout: str, neu: dict | None = None) -> dict:
    r = BRD.merge_record(BRD.burst_record(t_ms, ch, dur_s), MERGE_S)
    st, en = np.asarray(r["st"], float), np.asarray(r["en"], float)
    nb = [[round(a / 1000, 4), round(b / 1000, 4), [round(on[c] - a, 1) if c in on else None for c in range(8)]]
          for a, b, on in BR.onsets(np.asarray(t_ms, float), np.asarray(ch, int), dur_s)]
    return {"label": label, "source": source, "layout": layout, "dur_s": round(float(dur_s), 1),
            "bursts": np.c_[st, en].round(3).tolist(), "per_min": round(len(st) / (dur_s / 60), 2), "nb": nb,
            **gap_stats(st, en), "spikes": spikes(t_ms, ch), "neurons": neu}


def typical(items: list[dict]) -> list[dict]:
    ok = [x for x in items if len(x["bursts"]) >= MIN_BURSTS]
    med = float(np.median([x["per_min"] for x in ok])) if ok else 1.0
    return sorted(items, key=lambda x: (len(x["bursts"]) < MIN_BURSTS, abs(np.log(max(x["per_min"], 1e-3) / med))))


def centred(xy: np.ndarray) -> np.ndarray:
    return np.asarray(xy, float) - np.asarray(xy, float).mean(0)


def real_quiet() -> tuple[list, list]:
    _, orgs, sess = BR.fs369_data()
    fs = [stretch(*BR.quiet_of(tg, eg, span), f"fs369 organoid {g + 1}, recording hour {hour:.0f}", "fs369", "real")
          for _, _, _, span, hour in sess if span is not None for g, (tg, eg) in enumerate(orgs)]
    paths = sorted(PDT.fetch_tum(ROOT / "outputs/public_data/raw").glob("fs*-org*.mat"))
    tum = [stretch(t, e, dur, f"TU Munich {p.stem}", "tum", "real") for p, (t, e, dur) in zip(paths, BR.tum_records())]
    return typical(fs), typical(tum)


def windows(t: np.ndarray, at: np.ndarray, win=PULSE_MS) -> np.ndarray:
    keep = np.zeros(len(t), bool)
    o = np.argsort(t, kind="stable")
    ts = t[o]
    for x in at:
        keep[o[np.searchsorted(ts, x + win[0]):np.searchsorted(ts, x + win[1])]] = True
    return keep


def pulse_item(label: str, source: str, layout: str, kind: str, stim: np.ndarray, q, els, late, thr: float, rested,
               t_ms: np.ndarray, ch: np.ndarray, win, nt=None, nid=None) -> dict:
    k = windows(t_ms, stim)
    late = np.asarray(late, float)
    out = {"label": label, "source": source, "layout": layout, "kind": kind, "window_ms": list(win), "threshold": round(float(thr), 2),
           "pulses": [{"t": round(float(a), 1), "pc": int(b), "els": [int(x) for x in e], "late": int(c), "hit": bool(c >= thr),
                       "rested": bool(r)} for a, b, e, c, r in zip(stim, q, els, late, rested)],
           "spikes": spikes(t_ms[k], ch[k]), "neurons": None}
    if nt is not None:
        kn = windows(nt, stim)
        out["neurons"] = neurons(nt[kn], nid[kn])
    return out


def real_pulses() -> list[dict]:
    out = []
    for s in S.ignition_sessions():
        sel, t0 = s["sel"], s["tt"][0]
        tt, q, gap, mask = s["tt"][sel], s["q"][sel], s["gap"][sel], s["mask"][sel]
        rested = gap >= S.IGNITE["rested_ms"]
        for g, o in enumerate(s["organoids"]):
            if o["r"] is None:
                continue
            keep = np.ones(len(tt), bool) if s["kind"] == "all8" else rested
            els = [[b for b in range(8) if (int(m) >> (8 * g + b)) & 1] for m in mask]
            stim = (tt - t0) / FD.MS
            what = "all 8 electrodes" if s["kind"] == "all8" else "one electrode at a time"
            out.append(pulse_item(f"fs369 organoid {g + 1}, hour {s['hour']:.0f}, {what}", "fs369", "real", s["kind"], stim[keep],
                                  q[keep], [e for e, k in zip(els, keep) if k], np.array(o["r"]["late"])[keep], o["r"]["threshold"],
                                  rested[keep], (o["t"] - t0) / FD.MS, o["e"], s["window_ms"]))
    return out


def model_runs(smoke: bool) -> tuple[list, list, dict]:
    quiet, pulses, layouts = [], [], {}
    base = OUT / "rise" / sub(smoke)
    for j in BR.rise_setup(smoke, base)[0]:
        stem, seed, quiet_s = BR.stem(j), j[2], j[3]["quiet_s"]
        z, r = np.load(base / "jobs" / f"{stem}.npz"), np.load(base / "rec" / f"{stem}.npz")
        dt, n, t0 = float(r["dt_ms"]), int(r["n_per_well"]), float(r["quiet_t0_ms"])
        tn, nid = r["t_step"] * dt, r["neuron"]
        well = nid // n
        for w in range(4):
            key = f"s{seed}w{w}"
            off = r["xy"][8 * w:8 * w + 8].mean(0)
            layouts[key] = {"xy": (r["xy"][8 * w:8 * w + 8] - off).round(1).tolist(),
                            "pos": pack(np.round(r["pos"][w * n:(w + 1) * n, :2] - off).astype(np.int16)),
                            "exc": pack(r["exc"][w * n:(w + 1) * n].astype(np.uint8)),
                            "group": pack(r["group"][w * n:(w + 1) * n].astype(np.uint8)), "n": n}
            mw = well == w
            m = (z["quiet_ch"] >= 8 * w) & (z["quiet_ch"] < 8 * w + 8)
            tq, cq = z["quiet_t_ms"][m], z["quiet_ch"][m] - 8 * w
            mq = mw & (tn >= t0) & (tn < t0 + quiet_s * 1000)
            quiet.append(stretch(tq, cq, quiet_s, f"model seed {seed}, organoid {w + 1}", "model", key,
                                 neurons(tn[mq] - t0, nid[mq] - w * n)))
            phases = (("all8", z["stim_ms"], z["charges"], [list(range(8))] * len(z["stim_ms"]), z["sweep_t_ms"], z["sweep_ch"],
                       S.IGNITE["window_ms"], "all 8 electrodes"),
                      ("single", r["single_stim_ms"], np.full(len(r["single_stim_ms"]), int(r["single_pc"])),
                       [[int(e)] for e in r["single_el"]], r["single_t_ms"], r["single_ch"], S.IGNITE["single_window_ms"],
                       "one electrode at a time"))
            for kind, stim, q, els, T, CH, win, what in phases:
                me = (CH >= 8 * w) & (CH < 8 * w + 8)
                lb = S.late_bursts(T[me], CH[me] - 8 * w, stim, (tq, cq, quiet_s), win)
                if lb is None:
                    continue
                t1 = stim[0]
                pulses.append(pulse_item(f"model seed {seed}, organoid {w + 1}, {what}", "model", key, kind, stim - t1, q, els,
                                         lb["late"], lb["threshold"], np.ones(len(stim), bool), T[me] - t1, CH[me] - 8 * w, win,
                                         tn[mw] - t1, nid[mw] - w * n))
    return typical(quiet), pulses, layouts


def fix_runs(smoke: bool) -> tuple[list, dict]:
    combo = json.loads((STORED["combo"] / "combo_screen.json").read_text())["reading"]
    slow = json.loads((STORED["slow"] / "slow_screen.json").read_text())["reading"]
    out, layouts = [], {}
    for name in ("combo", "slow"):
        for f in sorted((OUT / name / sub(smoke) / "rec").glob("*.npz")):
            r = np.load(f)
            dt, n, ne = float(r["dt_ms"]), int(r["n_per"]), int(r["n_exc"])
            warm, quiet_s, gap = float(r["warm_s"]) * 1000, float(r["quiet_s"]) * 1000, float(r["kick_gap_s"]) * 1000
            layouts[name] = {"xy": [], "pos": pack(np.round(r["pos"][:, :2] - r["pos"][:, :2].mean(0)).astype(np.int16)),
                             "exc": pack((np.arange(n) < ne).astype(np.uint8)), "group": pack(np.zeros(n, np.uint8)), "n": n}
            tn, slot, lid = r["t_step"] * dt, r["neuron"] // n, r["neuron"] % n
            q1 = warm + min(quiet_s, FIX_QUIET_S * 1000)
            kick_t = warm + quiet_s + np.arange(len(r["kick_sizes"])) * gap
            for k, (part, scale) in enumerate(zip(r["parts"].tolist(), r["scales"].tolist())):
                m = slot == k
                mq = m & (tn >= warm) & (tn < q1)
                e = mq & (lid < ne)
                ce = np.bincount((tn[e] - warm).astype(np.int64), minlength=int(q1 - warm))
                b = np.array(GS.quiet_bursts(ce, ne), float).reshape(-1, 3)
                rec = BRD.merge_record({"st": b[:, 0] / 1000, "en": b[:, 1] / 1000, "size": b[:, 2], "dur_s": (q1 - warm) / 1000}, MERGE_S)
                mk = m & windows(tn, kick_t)
                arm = f"{part}@{scale:g}" if name == "slow" else f"{part}@{scale}"
                summ = {"run": "F-combo-silence" if name == "combo" else "F-slow-screen", "scale": scale}
                if name == "combo" and arm in combo["kicks"]["arms"]:
                    a, ka = combo["arms"][part], combo["kicks"]["arms"][arm]
                    bs = a["by_scale"][str(scale)]
                    summ |= {"per_min": bs["per_min"], "after_burst": [x["ratio"] for x in a["window"]["bins"]], "burst_ms": a["burst_ms"],
                             "kick_1pct": ka["share"]["0.01"]}
                elif arm in slow["arms"]:
                    ka = slow["arms"][arm]
                    summ |= {"burst_ms": ka["burst_ms"], "kick_1pct": ka["share"]["0.01"], "spont_per_min": ka["spont_per_min"],
                             "climb_ms": ka.get("climb_ms")}
                st, en = np.asarray(rec["st"], float), np.asarray(rec["en"], float)
                out.append({"label": f"{VARIANTS.get(part, part)} ({scale:g}x)", "part": part, "layout": name, "n_exc": ne,
                            "dur_s": (q1 - warm) / 1000, "bursts": np.c_[st, en].round(3).tolist(),
                            "per_min": round(len(st) / ((q1 - warm) / 60000), 2), **gap_stats(st, en),
                            "neurons": neurons(tn[mq] - warm, lid[mq]), "kicks": {"t": (kick_t - kick_t[0]).tolist(),
                                                                                  "size": r["kick_sizes"].tolist(),
                                                                                  "neurons": neurons(tn[mk] - kick_t[0], lid[mk])},
                            "summary": summ})
    order = list(VARIANTS)
    out.sort(key=lambda x: (x["part"] != "control" or x["layout"] != "combo", x["layout"],
                            order.index(x["part"]) if x["part"] in order else len(order)))
    return out, layouts


def facts() -> dict:
    sil = json.loads((ROOT / "outputs/burst_readiness/silence.json").read_text())
    combo = json.loads((STORED["combo"] / "combo_screen.json").read_text())
    rise = json.loads((ROOT / "outputs/burst_rise/burst_rise.json").read_text())
    spread = json.loads((ROOT / "outputs/burst_rise/spread.json").read_text())
    ign = json.loads((ROOT / "outputs/refit_grouped/ignite.json").read_text())["reading"]
    bins = lambda x: [[b["from"], b["to"], b["ratio"], *b["drift_band"]] for b in x["bins"]]  # noqa: E731
    return {"next_burst": {"fs369": bins(sil["real"]["fs369"]), "tum": bins(sil["real"]["tum"]),
                           "model_group": bins(combo["reading"]["arms"]["control"]["bins"]),
                           "latest_try": bins(combo["reading"]["arms"]["adapt_e_0.5s_facil_10s"]["bins"]),
                           "silences": {"fs369": sil["real"]["fs369"]["silences"], "tum": sil["real"]["tum"]["silences"],
                                        "model_group": combo["reading"]["arms"]["control"]["bins"]["silences"],
                                        "latest_try": combo["reading"]["arms"]["adapt_e_0.5s_facil_10s"]["bins"]["silences"],
                                        "model_1x": sil["model_1x"]["silences"]}},
            "rise": {k: rise["real"][k]["rise_10_90_ms"] for k in ("fs369", "tum")} | {"model": rise["model"]["electrode"]["rise_10_90_ms"]},
            "duration": {k: rise["real"][k]["duration_ms"] for k in ("fs369", "tum")} | {"model": rise["model"]["electrode"]["duration_ms"]},
            "spread": {k: spread["real"][k]["onset_span_ms"] for k in ("fs369", "tum")} | {"model": spread["model"]["onset_span_ms"]},
            "electrode_hz": {k: spread["real"][k]["electrode_hz_in_burst"] for k in ("fs369", "tum")} | {"model": spread["model"]["electrode_hz_in_burst"]},
            "real_after": {k: v["ratio"] for k, v in combo["real"].items()}, "small_max": combo["gate"]["small_max"],
            "model_early": combo["reading"]["arms"]["control"]["window"]["bins"][0]["ratio"],
            "ignite": {"all8": {"model": ign["all8"]["model"], "real": {q: v["share"] for q, v in ign["all8"]["real"].items() if v}},
                       "single": {"model": ign["single"]["model"], "real": {q: v["share"] for q, v in ign["single"]["real"].items() if v}}}}


def build(smoke: bool) -> Path:
    fs, tum = real_quiet()
    mq, mp, layouts = model_runs(smoke)
    fx, fl = fix_runs(smoke)
    layouts |= fl | {"real": {"xy": centred(S.FS_XY).round(1).tolist(), "pos": None, "n": 0}}
    data = {"built": time.strftime("%Y-%m-%d %H:%M"), "merge_s": MERGE_S, "min_bursts": MIN_BURSTS, "next_edges_s": list(NEXT_EDGES_S),
            "pulse_ms": list(PULSE_MS), "layouts": layouts, "quiet": {"fs369": fs, "tum": tum, "model": mq},
            "pulses": {"real": real_pulses(), "model": mp}, "fix": fx, "facts": facts()}
    html = TEMPLATE.read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    page = PAGE.with_name("replay.smoke.html") if smoke else PAGE
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(html)
    return page


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    if a.build:
        p = build(a.smoke)
        print(json.dumps({"page": str(p), "mb": round(p.stat().st_size / 1e6, 1)}), flush=True)
        return
    import faulthandler

    faulthandler.register(signal.SIGUSR1)
    torch.set_num_threads(4)
    if a.smoke:
        for k in ("rise", "combo", "slow"):
            shutil.rmtree(OUT / k / "smoke", ignore_errors=True)
    print(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": a.smoke, "workers": a.workers}), flush=True)
    res = record(a.workers, a.smoke)
    print(json.dumps({"recorded": res, "end": time.strftime("%Y-%m-%d %H:%M:%S")}, default=str), flush=True)


if __name__ == "__main__":
    main()
