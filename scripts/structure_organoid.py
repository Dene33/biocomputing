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
import drift_organoid as D  # noqa: E402
import finalspark_data as FD  # noqa: E402
import fit_organoid as F  # noqa: E402
import public_data_targets as PDT  # noqa: E402

from biocompute.runguard import job_key  # noqa: E402

ROOT = F.ROOT
BASE = "r059_04"
FS_XY = np.array([(200, 0), (0, 200), (200, 200), (200, 400), (400, 400), (400, 200), (600, 200), (400, 0)], float)
NEAR, MID = 210.0, 290.0
BIN_S, MIN_HZ, MERGE = 0.1, 0.1, 0.7
WINDOW_S = 600.0
REAL_GAP_MS, REAL_MIN_N, ART_UV = (150.0, 1500.0), 10, 300.0
PROTO = dict(warm_s=30.0, quiet_s=600.0, check_s=60.0, maps=((200.0, 38), (1000.0, 20)), pulse_gap_ms=10.0, amp=1.0)
SMOKE_PROTO = dict(warm_s=1.0, quiet_s=5.0, check_s=2.0, maps=((200.0, 4), (1000.0, 4)))
SEEDS = (0, 1)
ARMS = {
    "base": {},
    "short60": {"length_um": 60.0},
    "short120": {"length_um": 120.0},
    "g3_l0": {"groups": 3, "group_link": 0.0},
    "g5_l0": {"groups": 5, "group_link": 0.0},
    "g5_l05": {"groups": 5, "group_link": 0.05},
    "g5_l20": {"groups": 5, "group_link": 0.2},
    "reach40": {"stim_length_um": 40.0},
    "reach40_x2": {"stim_length_um": 40.0, "k_pc": 2.0},
    "g5_l0_reach40": {"groups": 5, "group_link": 0.0, "stim_length_um": 40.0},
    "g5_l05_reach40_x2": {"groups": 5, "group_link": 0.05, "stim_length_um": 40.0, "k_pc": 2.0},
    "g3_l0_reach40_x2": {"groups": 3, "group_link": 0.0, "stim_length_um": 40.0, "k_pc": 2.0},
    "short60_reach40": {"length_um": 60.0, "stim_length_um": 40.0},
    "inh_100_300": {"length_um": 100.0, "length_inh_um": 300.0},
    "inh_60_250": {"length_um": 60.0, "length_inh_um": 250.0},
    "inh_60_250_reach40": {"length_um": 60.0, "length_inh_um": 250.0, "stim_length_um": 40.0},
}
SECOND = {
    "g3_l0_reach70": {"groups": 3, "group_link": 0.0, "stim_length_um": 70.0},
    "g3_l0_reach55_x2": {"groups": 3, "group_link": 0.0, "stim_length_um": 55.0, "k_pc": 2.0},
    "g3_l01": {"groups": 3, "group_link": 0.01},
    "g3_l02": {"groups": 3, "group_link": 0.02},
    "g3_l01_reach55_x2": {"groups": 3, "group_link": 0.01, "stim_length_um": 55.0, "k_pc": 2.0},
    "g5_l01_reach55_x2": {"groups": 5, "group_link": 0.01, "stim_length_um": 55.0, "k_pc": 2.0},
}
THIRD = {
    "g3_l0_gap50": {"groups": 3, "group_link": 0.0, "group_gap_um": 50.0},
    "g3_l0_gap100": {"groups": 3, "group_link": 0.0, "group_gap_um": 100.0},
    "g3_l0_gap150": {"groups": 3, "group_link": 0.0, "group_gap_um": 150.0},
    "g5_l0_gap100": {"groups": 5, "group_link": 0.0, "group_gap_um": 100.0},
    "g5_l0_gap150": {"groups": 5, "group_link": 0.0, "group_gap_um": 150.0},
    "g3_l0_gap100_inh70": {"groups": 3, "group_link": 0.0, "group_gap_um": 100.0, "w_inh": 0.7},
    "g3_l0_gap100_reach70": {"groups": 3, "group_link": 0.0, "group_gap_um": 100.0, "stim_length_um": 70.0},
}
FOURTH = {
    f"g3_l0_gap100_reach{r}_inh{i}": {"groups": 3, "group_link": 0.0, "group_gap_um": 100.0, "stim_length_um": float(r), "w_inh": i / 100}
    for r in (50, 60, 70) for i in (70, 85)
}
FIFTH = {
    f"g3_l0_axon{r}{tag}": {"groups": 3, "group_link": 0.0, "stim_mode": "axon", "axon_reach_um": float(r)} | inh
    for r in (10, 15, 30) for tag, inh in (("", {}), ("_inh85", {"w_inh": 0.85}))
}
RECOVERY = {
    f"g3_l0_axon15_rec{r}{tag}": {"groups": 3, "group_link": 0.0, "stim_mode": "axon", "axon_reach_um": 15.0, "stp_tau_rec_ms": float(r)} | u
    for r in (800, 300) for tag, u in (("", {}), ("_u25", {"stp_u": 0.25}))
}
REACH = {
    f"g3_l0_axon{r}_rec300": {"groups": 3, "group_link": 0.0, "stim_mode": "axon", "axon_reach_um": float(r), "stp_tau_rec_ms": 300.0}
    for r in (8, 10, 12)
}
EXCITATION = {
    f"g3_l0_axon12_rec300_exc{e}": {"groups": 3, "group_link": 0.0, "stim_mode": "axon", "axon_reach_um": 12.0, "stp_tau_rec_ms": 300.0,
                                    "w_exc": e / 100}
    for e in (80, 60)
}
FINE = {
    f"g3_l0_axon12_rec300_exc{e}": {"groups": 3, "group_link": 0.0, "stim_mode": "axon", "axon_reach_um": 12.0, "stp_tau_rec_ms": 300.0,
                                    "w_exc": e / 100}
    for e in (85, 90, 95)
}
ALL_ARMS = ARMS | SECOND | THIRD | FOURTH | FIFTH | RECOVERY | REACH | EXCITATION | FINE
FIRST_KEPT = ("base", "g3_l0", "g5_l0", "g3_l0_reach40_x2", "g5_l0_reach40")
SETS = {
    "first": (list(ARMS), "g5_l05_reach40_x2", "structure.json"),
    "second": ([*FIRST_KEPT, *SECOND], "g3_l01_reach55_x2", "structure2.json"),
    "third": (["base", "g3_l0", "g5_l0", *THIRD], "g3_l0_gap100", "structure3.json"),
    "fourth": (["base", "g3_l0_gap100", "g3_l0_gap100_inh70", "g3_l0_gap100_reach70", *FOURTH], "g3_l0_gap100_reach60_inh70", "structure4.json"),
    "fifth": (["base", "g3_l0", "g3_l0_gap100", "g3_l0_gap100_reach70_inh85", *FIFTH], "g3_l0_axon15", "structure5.json"),
    "trace": (["g3_l0", "g3_l0_axon15", "g3_l0_axon30"], "g3_l0_axon15", "trace.json"),
    "recovery": (["base", "g3_l0", "g3_l0_axon15", *RECOVERY], "g3_l0_axon15_rec300_u25", "recovery.json"),
    "reach": (["base", "g3_l0", "g3_l0_axon15_rec300", *REACH], "g3_l0_axon10_rec300", "reach.json"),
    "excitation": (["base", "g3_l0", "g3_l0_axon12_rec300", *EXCITATION], "g3_l0_axon12_rec300_exc60", "excitation.json"),
    "excitation_fine": (["base", "g3_l0", "g3_l0_axon12_rec300", "g3_l0_axon12_rec300_exc80", *FINE], "g3_l0_axon12_rec300_exc90",
                        "excitation_fine.json"),
}
FRESH = {"excitation": (["g3_l0_axon12_rec300"], (2, 3))}
RULED = ("excitation", "excitation_fine")
GATE = dict(grouped_min=4, whole_max=2, within_min=0.57, between_max=0.23, near_min=0.3, far_share=0.1, spont_slack=1,
            rate_ratio=(0.5, 2.0), wires_min=4)
EVOKED_KEYS = ("responding_share", "median_responding_gain", "after_stim_pct", "chance_pct", "excess_pct")
GROUP_RULE = dict(other_max=0.2, same_min=0.8, wires_min=4, in_group_min=0.75)
REAL_GAPS = {"200": "150-300", "1000": "700-1500"}
REAL_BAND = (2 / 3, 1.5)
REPLAY_BANDS = ((150, 300), (700, 1500))
REPLAY_CHARGES = (400, 200, 800)
REPLAY_CHUNK_MS = 1000.0
REST_BINS = ((0, 300), (300, 700), (700, 1500), (1500, 5000), (5000, math.inf))


def since_last(t, keys) -> np.ndarray:
    out, last = np.full(len(t), math.inf), {}
    for j, k in enumerate(keys):
        if k is None:
            continue
        if k in last:
            out[j] = t[j] - last[k]
        last[k] = t[j]
    return out


def pair_dist(xy: np.ndarray) -> np.ndarray:
    return np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))


def counts_of(t_s: np.ndarray, ch: np.ndarray, dur: float, n_ch: int = 8) -> np.ndarray:
    edges = np.arange(0.0, dur + 1e-9, BIN_S)
    return np.stack([np.histogram(t_s[ch == k], bins=edges)[0] for k in range(n_ch)]).astype(float)


def window_corr(c: np.ndarray, window_s: float = WINDOW_S) -> np.ndarray:
    w = min(int(round(window_s / BIN_S)), c.shape[1])
    mats = []
    for i in range(0, c.shape[1] - w + 1, w):
        x = c[:, i:i + w].copy()
        x[x.sum(1) / (w * BIN_S) <= MIN_HZ] = np.nan
        with np.errstate(all="ignore"):
            mats.append(np.corrcoef(x))
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmedian(np.array(mats), 0)


def structure(c: np.ndarray, dist: np.ndarray) -> dict | None:
    import scipy.cluster.hierarchy as H
    import scipy.spatial.distance as SD

    live = np.flatnonzero(c.sum(1) / (c.shape[1] * BIN_S) > MIN_HZ)
    if len(live) < 4:
        return {"live": len(live)}
    M = np.nan_to_num(window_corr(c)[np.ix_(live, live)])
    gap = np.maximum(1 - M, 0)
    np.fill_diagonal(gap, 0)
    lab = H.fcluster(H.linkage(SD.squareform((gap + gap.T) / 2, checks=False), "average"), t=MERGE, criterion="distance")
    grp: dict[int, list[int]] = {}
    for i, v in enumerate(lab):
        grp.setdefault(int(v), []).append(int(live[i]))
    multi = [g for g in grp.values() if len(g) > 1]
    iu = np.triu_indices(len(live), 1)
    same, v, d = lab[iu[0]] == lab[iu[1]], M[iu], dist[np.ix_(live, live)][iu]
    return {"live": len(live), "groups": len(multi), "largest": max((len(g) for g in multi), default=1),
            "whole": bool(multi and max(len(g) for g in multi) == len(live)),
            "neighbours": sum(is_connected(g, dist) for g in multi),
            "within": float(v[same].mean()) if same.any() else None, "between": float(v[~same].mean()) if (~same).any() else None,
            "pairs": {"d": np.round(d, 1).tolist(), "r": np.round(v, 4).tolist()}}


def is_connected(g: list[int], dist: np.ndarray, reach: float = MID) -> bool:
    seen, todo = {g[0]}, [g[0]]
    while todo:
        x = todo.pop()
        for y in g:
            if y not in seen and dist[x, y] <= reach:
                seen.add(y)
                todo.append(y)
    return len(seen) == len(g)


def by_distance(rows: list[dict]) -> dict:
    d = np.concatenate([r["pairs"]["d"] for r in rows])
    v = np.concatenate([r["pairs"]["r"] for r in rows])
    return {f"{x:.0f}": {"mean": round(float(v[np.round(d) == x].mean()), 3), "n": int((np.round(d) == x).sum())}
            for x in np.unique(np.round(d))}


def summary(rows: list[dict]) -> dict:
    ok = [r for r in rows if "groups" in r]
    med = lambda k: (round(float(np.median([r[k] for r in ok if r[k] is not None])), 3)  # noqa: E731
                     if any(r[k] is not None for r in ok) else None)
    return {"organoids": len(ok), "too_few_live": len(rows) - len(ok), "with_groups": sum(r["groups"] >= 1 for r in ok),
            "with_two_or_more": sum(r["groups"] >= 2 for r in ok), "one_whole": sum(r["whole"] for r in ok),
            "largest_median": float(np.median([r["largest"] for r in ok])) if ok else None, "within": med("within"),
            "between": med("between"), "groups": int(sum(r["groups"] for r in ok)),
            "groups_of_neighbours": int(sum(r["neighbours"] for r in ok)), "by_distance": by_distance(ok) if ok else {}}


def real_spontaneous() -> dict:
    dist, rows = pair_dist(FS_XY), []
    indiv = PDT.fetch_tum(ROOT / "outputs/public_data/raw")
    for p in sorted(indiv.glob("fs*-org*.mat")):
        t, e, dur = PDT.tum_record(p)
        rows.append(structure(counts_of(t, e, dur), dist))
    return {"source": "TU Munich organoids, Zenodo 10.5281/zenodo.22755004 (CC-BY 4.0), recorded on FinalSpark's "
                      "Neuroplatform", **summary(rows)}


def gain_map(d: np.ndarray, src: np.ndarray, min_n: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    G, SE, n = np.zeros((8, 8)), np.full((8, 8), math.inf), np.zeros(8, int)
    for s_ in range(8):
        x = d[src == s_]
        n[s_] = len(x)
        if len(x) >= min_n:
            G[s_], SE[s_] = x.mean(0), x.std(0, ddof=1) / math.sqrt(len(x))
    return G, SE, n


def reply_gains(by_ch: list, times: np.ndarray, unit: float) -> np.ndarray:
    d = np.zeros((len(times), len(by_ch)))
    for r, s_ in enumerate(by_ch):
        at = lambda ms: np.searchsorted(s_, times + int(ms * unit))  # noqa: E731,B023
        d[:, r] = at(60) - at(14) - (at(0) - at(-46))
    return d


def group_mean(G: np.ndarray, n: np.ndarray, lab: np.ndarray, kind: str) -> float | None:
    m = (lab[:, None] == lab[None, :] if kind == "same" else lab[:, None] != lab[None, :])
    m &= (lab >= 0)[:, None] & (lab >= 0)[None, :] & ~np.eye(len(lab), dtype=bool) & (n >= REAL_MIN_N)[:, None]
    return float(G[m].mean()) if m.any() else None


def stim_rows(st: dict, lo: float, up: float, sel=None, qc=None) -> tuple:
    use = np.flatnonzero(st["ok"] & (st["after"] >= 100) & (st["gap"] >= lo) & (st["gap"] < up) & (True if sel is None else sel)
                         & (True if qc is None else st["q"] == qc))
    return reply_gains(st["by_ch"], st["tt"][use], st["unit"]), st["src"][use]


def stim_gains(st: dict, lo: float, up: float, sel=None, qc=None) -> tuple:
    return gain_map(*stim_rows(st, lo, up, sel, qc), 8)


def stim_table(by_ch: list, tt: np.ndarray, unit: float, src: np.ndarray, ok: np.ndarray, q: np.ndarray, one: np.ndarray | None = None,
               tail: float = math.inf) -> dict:
    return {"by_ch": by_ch, "tt": tt, "unit": unit, "src": src, "ok": ok, "q": q, "one": ok if one is None else one,
            "gap": np.r_[np.inf, np.diff(tt) / unit], "after": np.r_[np.diff(tt) / unit, tail]}


def organoid_replies(st: dict, lab: np.ndarray, bands, charge: float | None = None, rest: bool = False) -> dict | None:
    G, SE, n = stim_gains(st, *REAL_GAP_MS)
    if len(np.unique(lab[lab >= 0])) < 2 or replies(G, SE, n >= REAL_MIN_N, pair_dist(FS_XY))["responding"] < 0.1:
        return None
    out: dict = {"same": {}, "cross": {}}
    for a, b in bands:
        G, _, n = stim_gains(st, a, b, qc=charge)
        for kind in ("same", "cross"):
            out[kind][f"{a}-{b}"] = group_mean(G, n, lab, kind)
    if rest:
        since = since_last(st["tt"] / st["unit"], [int(lab[s_]) if k and lab[s_] >= 0 else None for k, s_ in zip(st["one"], st["src"])])
        out["rest"] = {}
        for lo, up in REST_BINS:
            G, _, n = stim_gains(st, 0, math.inf, (since >= lo) & ((since < up) | (up == math.inf)), charge)
            out["rest"][f"{lo}-{up}"] = {"same": group_mean(G, n, lab, "same"), "stimuli": int(n[lab >= 0].sum())}
    return out


def replies(G: np.ndarray, SE: np.ndarray, ok: np.ndarray, dist: np.ndarray) -> dict:
    P = [(s_, r) for s_ in range(8) for r in range(8) if s_ != r and ok[s_]]
    g = np.array([G[p] for p in P])
    d = np.array([dist[p] for p in P])
    resp = (g >= 0.1) & (g > 3 * np.array([SE[p] for p in P]))
    out = {"pairs": len(P), "responding": round(float(resp.mean()), 3)}
    for k, m in (("near", d <= NEAR), ("mid", (d > NEAR) & (d <= MID)), ("far", d > MID)):
        out[k] = round(float(g[m].mean()), 3)
        out[f"{k}_share"] = round(float((g[m] >= 0.1).mean()), 3)
    return out


def real_evoked() -> dict:
    rec = FD.load_record(FD.FS["fs369"], "fs369")
    ev = FD.stim_events(rec["st"])
    keep = np.abs(rec["amp"]) <= ART_UV
    t, e = rec["t"][keep], rec["e"][keep]
    keys = ev["keys"]
    n_pulse = keys.index("nb_stim_pulse")
    dist, rows = pair_dist(FS_XY), []
    for g in range(4):
        loc = np.right_shift(ev["mask"], 8 * g) & 0xFF
        touch = np.flatnonzero(loc > 0)
        tt = ev["t"][touch]
        gap = np.r_[np.inf, np.diff(tt) / FD.MS]
        after = np.r_[np.diff(tt) / FD.MS, np.inf]
        one = (loc[touch] & (loc[touch] - 1)) == 0
        use = [j for j, i in enumerate(touch) if one[j] and ev["setting"][i] is not None and after[j] >= 100
               and REAL_GAP_MS[0] <= gap[j] < REAL_GAP_MS[1] and int(ev["setting"][i][n_pulse]) == 2]
        src = np.array([int(loc[touch[j]]).bit_length() - 1 for j in use])
        times = tt[use]
        if not len(times):
            continue
        G, SE, n = gain_map(reply_gains([t[e == 8 * g + r] for r in range(8)], times, FD.MS), src, 8)
        rows.append(replies(G, SE, n >= REAL_MIN_N, dist))
    live = [r for r in rows if r["responding"] >= 0.1]
    mean = lambda k: round(float(np.mean([r[k] for r in live])), 3)  # noqa: E731
    return {"source": "FinalSpark (fs369, confidential, finalspark.com, Jordan et al. 2024), two-pulse stimuli at gaps of "
                      "150-1500 ms, replies 14-60 ms after the pulse minus the 46 ms before; organoids with a responding "
                      "share of at least 0.1", "organoids_with_replies": len(live), "organoids_stimulated": len(rows),
            **{k: mean(k) for k in ("near", "near_share", "mid", "mid_share", "far", "far_share")}}


def quiet_labels(t_s: np.ndarray, ch: np.ndarray, dur: float, n_ch: int = 8) -> np.ndarray:
    import scipy.cluster.hierarchy as H
    import scipy.spatial.distance as SD

    c = counts_of(t_s, ch, dur, n_ch)
    live = np.flatnonzero(c.sum(1) / (c.shape[1] * BIN_S) > MIN_HZ)
    lab = np.full(n_ch, -1)
    if len(live) < 4:
        return lab
    with np.errstate(all="ignore"):
        M = np.nan_to_num(np.corrcoef(c[live]))
    gap = np.maximum(1 - M, 0)
    np.fill_diagonal(gap, 0)
    f = H.fcluster(H.linkage(SD.squareform((gap + gap.T) / 2, checks=False), "average"), t=MERGE, criterion="distance")
    for k, v in enumerate(np.unique(f)):
        if (f == v).sum() > 1:
            lab[live[f == v]] = k
    return lab


def real_organoids(quiet_h: float = 19.0):
    rec = FD.load_record(FD.FS["fs369"], "fs369")
    ev = FD.stim_events(rec["st"])
    keep = np.abs(rec["amp"]) <= ART_UV
    t, e = rec["t"][keep], rec["e"][keep]
    n_pulse = ev["keys"].index("nb_stim_pulse")
    a1, d1 = ev["keys"].index("a1"), ev["keys"].index("d1")
    for g in range(4):
        loc = np.right_shift(ev["mask"], 8 * g) & 0xFF
        touch = np.flatnonzero(loc > 0)
        tt = ev["t"][touch]
        hi = min(t[0] + int(quiet_h * 3600 * FD.S), tt[0] if len(tt) else t[-1])
        q = (t >= t[0]) & (t < hi) & (e >= 8 * g) & (e < 8 * g + 8)
        lab = quiet_labels((t[q] - t[0]) / FD.S, e[q] - 8 * g, (hi - t[0]) / FD.S)
        if len(np.unique(lab[lab >= 0])) < 2 or not len(tt):
            continue
        one = (loc[touch] & (loc[touch] - 1)) == 0
        sets = [ev["setting"][i] for i in touch]
        ok = one & np.array([x is not None and int(x[n_pulse]) == 2 for x in sets], bool)
        qs = np.array([x[a1] * x[d1] if x is not None else np.nan for x in sets], float)
        src = np.array([int(x).bit_length() - 1 for x in loc[touch]], int)
        yield stim_table([t[e == 8 * g + r] for r in range(8)], tt, FD.MS, src, ok, qs, one), lab


def real_group_replies(quiet_h: float = 19.0, bands=((150, 300), (300, 700), (700, 1500)), runs: bool = False,
                       charge: float | None = None, rest: bool = False) -> dict:
    out: dict[str, dict[str, list]] = {k: {f"{a}-{b}": [] for a, b in bands} for k in ("same", "cross")}
    by_run: dict[str, list] = {name: [] for name, _, _ in TRACE_BINS}
    n_run = dict.fromkeys(by_run, 0)
    by_rest: list[dict] = []
    used = 0
    for st, lab in real_organoids(quiet_h):
        r = organoid_replies(st, lab, bands, charge, rest)
        if r is None:
            continue
        used += 1
        for kind in ("same", "cross"):
            for b, v in r[kind].items():
                if v is not None:
                    out[kind][b].append(v)
        if runs:
            one, src, gap = st["one"], st["src"], st["gap"]
            pos = np.zeros(len(src), int)
            for j in range(1, len(src)):
                pos[j] = pos[j - 1] + 1 if gap[j] < 300 and one[j] and one[j - 1] and src[j] == src[j - 1] else 0
            for name, lo, up in TRACE_BINS:
                G, _, n = stim_gains(st, *bands[0], (pos >= lo) & (pos <= up))
                n_run[name] += int(n.sum())
                if (v := group_mean(G, n, lab, "same")) is not None:
                    by_run[name].append(v)
        if rest:
            by_rest.append(r["rest"])
    extra = {"same_by_run": {k: [round(min(v), 2), round(max(v), 2)] for k, v in by_run.items() if v},
             "stimuli_by_run": n_run} if runs else {}
    if rest:
        first = f"{REST_BINS[0][0]}-{REST_BINS[0][1]}"
        extra["same_by_rest"] = [{k: v | {"ratio": round(v["same"] / o[first]["same"], 2) if v["same"] is not None and o[first]["same"]
                                          else None, "same": None if v["same"] is None else round(v["same"], 2)}
                                  for k, v in o.items()} for o in by_rest]
    return {**extra, **({"charge_pc": charge} if charge is not None else {}), "source": "FinalSpark (fs369, confidential, finalspark.com, Jordan et al. 2024); groups from the first 19 h before any "
                      "stimulus, replies 14-60 ms after the pulse minus the 46 ms before, two-pulse stimuli; "
                      "mean over pairs, range over organoids", "organoids": used,
            **{k: {b: [round(min(v), 2), round(max(v), 2)] for b, v in d.items() if v} for k, d in out.items()}}


def real_replay(blocks: dict, cap: int | None = None) -> list[list]:
    import real_pathways as RP

    rec = FD.load_record(FD.FS["fs369"], "fs369")
    ev = FD.stim_events(rec["st"])
    idx = RP.find_mapping_session(ev)
    el = [int(int(ev["mask"][i]) & 0xFF).bit_length() - 1 for i in idx]
    q = charges(ev, idx)
    gap = np.r_[np.inf, np.diff(ev["t"][idx]) / FD.MS]
    out, seen, a = [], {}, 0
    for j in range(1, len(idx) + 1):
        if j < len(idx) and el[j] == el[a] and q[j] == q[a]:
            continue
        seen[(el[a], q[a])] = seen.get((el[a], q[a]), 0) + 1
        if seen[(el[a], q[a])] <= blocks.get(q[a], 0):
            out += [[el[i], q[i], None if not np.isfinite(gap[i]) else round(float(gap[i]))] for i in range(a, j if cap is None else min(j, a + cap))]
        a = j
    return out


IGNITE = dict(window_ms=(50.0, 300.0), single_window_ms=(50.0, 200.0), q=10, min_bursts=5, quiet_s=1800.0, lead_s=60.0,
              min_quiet_s=300.0, n_random=3000, rested_ms=5000.0, min_pulses=100, chunk_ms=1000.0,
              bins_ms=(14.0, 50.0, 100.0, 200.0, 300.0, 1000.0), neuron_bins_ms=(0.0, 14.0, 50.0, 100.0, 300.0, 1000.0))
ALL_ELECTRODES = (1 << 32) - 1


def charges(ev: dict, idx) -> list[int]:
    a1, d1 = ev["keys"].index("a1"), ev["keys"].index("d1")
    return [int(round(ev["setting"][i][a1] * ev["setting"][i][d1])) for i in idx]


def sweep_sessions(rec: dict, ev: dict) -> list[np.ndarray]:
    import real_pathways as RP

    out = []
    for a, b in FD.stim_sessions(ev["t"], RP.P["block_gap_s"]):
        idx = np.arange(a, b + 1)
        if (len(idx) >= IGNITE["min_pulses"] and (ev["mask"][idx] == ALL_ELECTRODES).all()
                and RP.delivery_ratio(rec["t"], ev["t"][idx]) >= RP.P["delivered_ratio"]):
            out.append(idx)
    return out


def real_sweep(per_charge: int) -> list[int]:
    rec = FD.load_record(FD.FS["fs369"], "fs369")
    ev = FD.stim_events(rec["st"])
    seen, out = {}, []
    for q in charges(ev, sweep_sessions(rec, ev)[0]):
        seen[q] = seen.get(q, 0) + 1
        if seen[q] <= per_charge:
            out.append(q)
    return out


def n_in(ts: np.ndarray, x: np.ndarray, a_ms: float, b_ms: float) -> np.ndarray:
    return np.searchsorted(ts, x + b_ms) - np.searchsorted(ts, x + a_ms)


def late_bursts(t_ms: np.ndarray, ch: np.ndarray, stim_ms: np.ndarray, quiet: tuple, window, seed: int = 0) -> dict | None:
    tq, cq, dur_s = quiet
    _, _, nb, _ = PDT.network_bursts(tq / 1000.0, cq, dur_s, 8)
    if len(nb) < IGNITE["min_bursts"]:
        return None
    starts = np.array([b[0] for b in nb]) * 1000.0
    thr = float(np.percentile(n_in(tq, starts, 0.0, window[1] - window[0]), IGNITE["q"]))
    rnd = np.sort(np.random.default_rng(seed).uniform(2000.0, dur_s * 1000.0 - 2000.0, IGNITE["n_random"]))
    x, e = np.asarray(stim_ms, float), IGNITE["bins_ms"]
    return {"threshold": thr, "random": round(float(np.mean(n_in(tq, rnd, *window) >= thr)), 4), "span_ms": window[1] - window[0],
            "late": n_in(t_ms, x, *window).tolist(), "bins": np.stack([n_in(t_ms, x, a, b) for a, b in zip(e[:-1], e[1:])], 1).tolist()}


def burst_rates(r: dict) -> np.ndarray:
    return np.array(r["bins"]).reshape(-1, len(IGNITE["bins_ms"]) - 1) / np.diff(IGNITE["bins_ms"]) / (max(r["threshold"], 1.0) / r["span_ms"])


def ignition_shares(r: dict, q: np.ndarray, gap: np.ndarray) -> dict:
    hit = np.array(r["late"]) >= r["threshold"]
    rested = gap >= IGNITE["rested_ms"]
    rate = burst_rates(r)
    cell = lambda s: [int(hit[s].sum()), int(s.sum())]  # noqa: E731
    prof = lambda s: [int(s.sum()), *rate[s].sum(0).round(3).tolist()] if s.any() else None  # noqa: E731
    return {"threshold": r["threshold"], "random": r["random"],
            "by_charge": {str(x): {"rested": cell(rested & (q == x)), "short": cell(~rested & (q == x)),
                                   "hit": prof(rested & (q == x) & hit), "miss": prof(rested & (q == x) & ~hit)}
                          for x in sorted(set(q.tolist()))}}


def neuron_reply(dev) -> list[list]:
    import torch

    c, R = dev.culture, dev.last_raster
    t, i = R.nonzero(as_tuple=True)
    keep = c.excitatory.to(R.device).bool()[i]
    ms, i = t[keep].float() * c.cfg.dt_ms, i[keep]
    e = torch.tensor(IGNITE["neuron_bins_ms"], device=R.device)
    nb, wells = len(e) - 1, c.cfg.wells
    w = i // c.n_per_well
    spikes = torch.bincount(w * nb + torch.bucketize(ms, e[1:-1], right=True), minlength=wells * nb).reshape(wells, nb)

    def fired(lo, hi):
        m = (ms >= lo) & (ms < hi)
        return torch.bincount(torch.unique(i[m]) // c.n_per_well, minlength=wells)

    early, late = fired(0.0, IGNITE["bins_ms"][1]), fired(IGNITE["window_ms"][0], IGNITE["window_ms"][1])
    return [[*spikes[k].tolist(), int(early[k]), int(late[k])] for k in range(wells)]


def quiet_before(ev: dict, first: int) -> tuple[int, int] | None:
    lead = int(IGNITE["lead_s"] * FD.S)
    hi = first - lead
    lo = hi - int(IGNITE["quiet_s"] * FD.S)
    prev = ev["t"][(ev["t"] >= lo - lead) & (ev["t"] < hi)]
    if len(prev):
        lo = int(prev.max()) + lead
    return (lo, hi) if hi - lo >= IGNITE["min_quiet_s"] * FD.S else None


def ignition_sessions() -> list[dict]:
    import real_pathways as RP

    rec = FD.load_record(FD.FS["fs369"], "fs369")
    keep = np.abs(rec["amp"]) <= ART_UV
    t, e = rec["t"][keep], rec["e"][keep]
    ev = FD.stim_events(rec["st"])
    out = []
    for kind, idx in [("all8", x) for x in sweep_sessions(rec, ev)] + [("single", RP.find_mapping_session(ev))]:
        tt, q = ev["t"][idx], np.array(charges(ev, idx))
        win = IGNITE["window_ms"] if kind == "all8" else IGNITE["single_window_ms"]
        gap = np.r_[np.inf, np.diff(tt) / FD.MS]
        sel = np.r_[np.diff(tt) / FD.MS, np.inf] >= win[1]
        span = quiet_before(ev, int(tt[0]))
        row = {"kind": kind, "hour": round(float(tt[0] - rec["t"][0]) / (3600 * FD.S), 1), "window_ms": list(win), "tt": tt, "q": q,
               "mask": ev["mask"][idx], "gap": gap, "sel": sel, "span": span, "organoids": []}
        for g in range(4):
            og = (e // 8) == g
            tg, eg = t[og], e[og] - 8 * g
            quiet = r = None
            if span is not None:
                wq = (tg >= span[0]) & (tg < span[1])
                quiet = ((tg[wq] - span[0]) / FD.MS, eg[wq], (span[1] - span[0]) / FD.S)
                r = late_bursts((tg - tt[0]) / FD.MS, eg, (tt[sel] - tt[0]) / FD.MS, quiet, win)
            row["organoids"].append({"t": tg, "e": eg, "quiet": quiet, "r": r})
        out.append(row)
    return out


def real_ignition() -> list[dict]:
    return [{"kind": s["kind"], "hour": s["hour"], "window_ms": s["window_ms"],
             "organoids": [None if o["r"] is None else ignition_shares(o["r"], s["q"][s["sel"]], s["gap"][s["sel"]])
                           for o in s["organoids"]]} for s in ignition_sessions()]


def deliver(dev, events: list, iz: dict, pz: dict, g, stem: str, phase: str) -> tuple:
    import torch

    c = dev.culture
    for _ in range(int(round(iz["pause_s"] * 1000 / IGNITE["chunk_ms"]))):
        dev.step(IGNITE["chunk_ms"])
    et, ec, st, neurons, dropped = [], [], [], [], dev.pulses_dropped
    for i, (els, q) in enumerate(events):
        if clv.stop_requested():
            raise clv.Stopped(f"{stem} at {phase} pulse {i}/{len(events)} (redone on resume)")
        st.append(float(c.t_ms))
        chans = np.array([8 * w + x for w in range(4) for x in els] * 2)
        n = len(chans) // 2
        dev.stimulate(chans, np.r_[np.zeros(n), np.full(n, pz["pulse_gap_ms"])], np.full(2 * n, q / F.MAX_PC))
        for k in range(int(round(iz["gap_ms"] / IGNITE["chunk_ms"]))):
            a = float(c.t_ms)
            b = dev.step(IGNITE["chunk_ms"])
            et.append(a + b.times_ms)
            ec.append(b.channels.astype(np.int16))
            if k == 0 and dev.last_raster is not None:
                neurons.append(neuron_reply(dev))
        if g.due():
            g.check(bool(torch.isfinite(c.v).all()), "culture.v has NaN/Inf")
            g.beat(i, len(events), phase=phase)
    g.check(dev.pulses_dropped == dropped, f"{dev.pulses_dropped - dropped} {phase} pulses dropped")
    T, CH = np.concatenate(et), np.concatenate(ec).astype(int)
    o = np.argsort(T, kind="stable")
    return T[o], CH[o], np.array(st), neurons


def ignite_well(t: np.ndarray, ch: np.ndarray, st: np.ndarray, q: np.ndarray, gap: np.ndarray, quiet: tuple, win) -> dict | None:
    r = late_bursts(t, ch, st, quiet, win)
    return None if r is None else ignition_shares(r, q, gap) | {"late": r["late"], "bins": r["bins"]}


def ignite_phases(iz: dict) -> tuple:
    return (("all8", [(list(range(8)), q) for q in iz["sweep"]], IGNITE["window_ms"]),
            ("single", [([k % 8], iz["single_pc"]) for k in range(iz["single_n"])], IGNITE["single_window_ms"]))


def run_ignite(dev, pz: dict, g, stem: str, quiet: tuple) -> dict:
    iz = pz["ignite"]
    tq, cq, dur = quiet
    o = np.argsort(tq, kind="stable")
    tq, cq = tq[o] * 1000.0, cq[o]
    out = {}
    for phase, events, win in ignite_phases(iz):
        T, CH, st, neurons = deliver(dev, events, iz, pz, g, stem, phase)
        q, gap = np.array([x[1] for x in events]), np.full(len(events), iz["gap_ms"])
        wells = []
        for w in range(4):
            m, mq = (CH >= 8 * w) & (CH < 8 * w + 8), (cq >= 8 * w) & (cq < 8 * w + 8)
            wells.append(ignite_well(T[m], CH[m] - 8 * w, st, q, gap, (tq[mq], cq[mq] - 8 * w, dur), win))
        out[phase] = {"window_ms": list(win), "wells": wells, "neurons": neurons, "n_exc": dev.culture.n_exc}
    return out


def replay_key(band, q) -> str:
    return f"{band[0]}-{band[1]}@{q:.0f}"


def replay_replies(d_by_well: list, st_e: np.ndarray, st_q: np.ndarray, gap: np.ndarray, after: np.ndarray, lab, dist) -> tuple[dict, dict]:
    by_group, counts = {}, {}
    for band in REPLAY_BANDS:
        for q in REPLAY_CHARGES:
            key = replay_key(band, q)
            sel = (gap >= band[0]) & (gap < band[1]) & (st_q == q) & (after >= 100)
            counts[key] = int(sel.sum())
            by_group[key] = []
            for w, d in enumerate(d_by_well):
                G, _, n = gain_map(d[sel], st_e[sel], 8)
                by_group[key].append(replies_by_group(G, lab[w], dist, n >= REAL_MIN_N))
    return by_group, counts


def run_replay(dev, pz: dict, tracer, g, stem: str):
    import torch

    c, events = dev.culture, pz["replay"]
    pause = int(round(pz["replay_pause_s"] * 1000 / REPLAY_CHUNK_MS))
    et, ec = [], []

    def advance(ms):
        at = float(c.t_ms)
        b = dev.step(ms)
        et.append(at + b.times_ms)
        ec.append(b.channels.astype(np.int16))

    for _ in range(pause):
        advance(REPLAY_CHUNK_MS)
    if tracer:
        tracer.tail_from(dev.last_raster)
    st_t = []
    for i, (e, q, _) in enumerate(events):
        if clv.stop_requested():
            raise clv.Stopped(f"{stem} at replay stimulus {i}/{len(events)} (redone on resume)")
        nxt = events[i + 1][2] if i + 1 < len(events) else pz["replay_tail_ms"]
        st_t.append(float(c.t_ms))
        dev.stimulate(np.array([8 * w + e for w in range(4)] * 2), np.array([0.0] * 4 + [pz["pulse_gap_ms"]] * 4),
                      np.full(8, q / F.MAX_PC))
        if tracer:
            tracer.before()
        k = max(1, math.ceil(nxt / REPLAY_CHUNK_MS))
        pieces = [math.floor(nxt / k)] * (k - 1)
        pieces.append(nxt - sum(pieces))
        advance(pieces[0])
        if tracer:
            tracer.after(pieces[0], e, i, f"replay@{q}", fresh=events[i][2] is None or events[i][2] >= 300)
        for x in pieces[1:]:
            advance(x)
        if len(pieces) > 1 and tracer:
            tracer.tail_from(dev.last_raster)
        if g.due():
            g.check(bool(torch.isfinite(c.v).all()), "culture.v has NaN/Inf")
            g.beat(i, len(events), phase="replay")
    T, CH = np.concatenate(et), np.concatenate(ec).astype(int)
    o = np.argsort(T, kind="stable")
    gap = np.array([np.inf if x[2] is None else x[2] for x in events], float)
    after = np.r_[gap[1:], pz["replay_tail_ms"]]
    return T[o], CH[o], np.array(st_t), np.array([x[0] for x in events]), np.array([x[1] for x in events]), gap, after


def map_key(m) -> str:
    return f"{m[0]:.0f}" if len(m) < 3 else f"{m[0]:.0f}@{round(m[2] * F.MAX_PC)}"


def proto_for(name: str, base: dict, pz: dict, trace: bool) -> dict:
    return pz | {"trace": True} if trace and params_for(name, base).get("groups", 1) > 1 else pz


def params_for(name: str, base: dict) -> dict:
    p = dict(base)
    for k, v in ALL_ARMS[name].items():
        p[k] = round(base[k] * v, 6) if k in ("k_pc", "w_inh", "w_exc") else v
    return p


def held_out_wires(d: np.ndarray, src: np.ndarray) -> dict:
    half = np.zeros(len(src), int)
    for s_ in range(8):
        half[np.flatnonzero(src == s_)[1::2]] = 1
    found, passed, own, cross = 0, 0, [], []
    for h in (0, 1):
        G, SE, _ = gain_map(d[half == h], src[half == h])
        q = D.choose_quad(G, SE)
        if q is None:
            continue
        found += 1
        t_, u = d[half != h], src[half != h]
        g = np.array([[t_[u == q["enc"][k]][:, q["dec"][o]].mean() for k in (0, 1)] for o in (0, 1)])
        o_, c_ = np.diag(g), np.abs(np.array([g[0, 1], g[1, 0]]))
        own.append(o_)
        cross.append(c_)
        passed += bool((o_ >= D.GATE["own_ratio"] * c_).all() and (c_ <= D.GATE["cross_max"]).all())
    return {"found": found, "passed": passed, "keeps": bool(found and passed == found),
            "own": round(float(np.mean(own)), 3) if own else None, "cross": round(float(np.mean(cross)), 3) if cross else None}


def electrode_groups(dev, radius_um: float = 60.0) -> np.ndarray:
    c = dev.culture
    n, k = c.cfg.n_neurons, dev.mea.channels_per_well
    pos, grp = c.pos.cpu().numpy(), c.group.cpu().numpy()
    out = np.full((c.cfg.wells, k), -1)
    for w in range(c.cfg.wells):
        p, g = pos[w * n:(w + 1) * n], grp[w * n:(w + 1) * n]
        for e in range(k):
            near = np.hypot(*(p[:, :2] - dev.mea.xy[k * w + e]).T) < radius_um
            if near.any():
                out[w, e] = np.bincount(g[near]).argmax()
    return out


def replies_by_group(G: np.ndarray, lab: np.ndarray, dist: np.ndarray, src_ok: np.ndarray | None = None) -> dict:
    out = {}
    for kind in ("same", "cross"):
        for band, m in (("near", dist <= NEAR), ("mid", (dist > NEAR) & (dist <= MID)), ("far", dist > MID)):
            ok = m & (lab[:, None] == lab[None, :] if kind == "same" else lab[:, None] != lab[None, :])
            ok &= ~np.eye(len(lab), dtype=bool) & (lab >= 0)[:, None] & (lab >= 0)[None, :]
            if src_ok is not None:
                ok &= src_ok[:, None]
            out[f"{kind}_{band}"] = [round(float(G[ok].sum()), 4), int(ok.sum())]
    return out


def direct_fired(dev, lab: np.ndarray, amp: float) -> list[list[list[int]]]:
    import torch

    c, m = dev.culture, dev.mea
    n, k = c.cfg.n_neurons, m.channels_per_well
    grp = c.group.cpu().numpy().reshape(c.cfg.wells, n)
    out = []
    for w in range(c.cfg.wells):
        amps = torch.zeros(m.n_channels, device=m.axon_dist3.device)
        amps[w * k:(w + 1) * k] = amp
        fired = m.axon_fired(amps)[w].cpu().numpy()
        out.append([[int((fired[e] & (grp[w] == lab[w, e])).sum()), int((fired[e] & (grp[w] != lab[w, e])).sum())]
                    if lab[w, e] >= 0 else None for e in range(k)])
    return out


def direct_reading(rows: list[dict]) -> dict | None:
    if not all("direct" in r for r in rows):
        return None
    pairs = np.array([e for r in rows for w in r["direct"] for e in w if e is not None])
    return {"electrodes": len(pairs), "own_median": float(np.median(pairs[:, 0])), "other_mean": round(float(pairs[:, 1].mean()), 2),
            "other_max": int(pairs[:, 1].max()), "with_other": int((pairs[:, 1] > 0).sum())}


TRACE_WINDOWS = ("pre", "direct", "early", "main", "late")
TRACE_FIELDS = ("electrode", "stim", "well", "group", "run", *(f"{w}_{p}" for w in TRACE_WINDOWS for p in ("E", "I", "other")),
                "fired_E", "fired_I", "x_E", "release_E", "adapt_E")
TRACE_BINS = (("first", 0, 0), ("second", 1, 1), ("3rd-5th", 2, 4), ("6th on", 5, 10**9))


class Trace:
    def __init__(self, dev, lab: np.ndarray, pulse_gap_ms: float):
        import torch

        c = dev.culture
        dev.keep_raster = True
        self.dev, self.c, self.lab, self.G = dev, c, lab, c.cfg.groups
        well = torch.arange(c.n, device=c.device) // c.cfg.n_neurons
        self.pop = (well * self.G + c.group.to(c.device).long()) * 2 + (~c.excitatory.bool()).long()
        self.P = c.cfg.wells * self.G * 2
        dt = c.cfg.dt_ms
        self.pulse_steps = [0, int(pulse_gap_ms / dt)]
        self.ends = [int(round(ms / dt)) for ms in (14.0, 60.0, 200.0)]
        self.pre_n = int(round(46.0 / dt))
        self.spans = {"pre": self.pre_n, "early": self.ends[0] - 2, "main": self.ends[1] - self.ends[0], "late": self.ends[2] - self.ends[1]}
        self.last, self.run, self.maps, self.tail = {}, {}, {}, None

    def _counts(self, raster):
        import torch

        t, i = raster.nonzero(as_tuple=True)
        win = torch.full((raster.shape[0],), 4, dtype=torch.long, device=raster.device)
        win[:self.ends[2]] = 3
        win[:self.ends[1]] = 2
        win[:self.ends[0]] = 1
        win[self.pulse_steps] = 0
        cnt = torch.bincount(win[t] * self.P + self.pop[i], minlength=5 * self.P).reshape(5, self.P)[:4]
        return cnt, torch.bincount(self.pop[i[t >= raster.shape[0] - self.pre_n]], minlength=self.P)

    def tail_from(self, raster) -> None:
        self.tail = self._counts(raster)[1]

    def before(self) -> None:
        import torch

        c = self.c
        rel = c.stp_uf if c.cfg.stf_tau_ms else torch.full_like(c.stp_x, c.cfg.stp_u)
        self.state = (c.stp_x.clone(), rel * c.stp_x, c.i_adapt.clone())

    def after(self, isi: float, s_: int, k: int, key: str | None = None, fresh: bool = False) -> None:
        if fresh:
            self.last = {}
        raster = self.dev.last_raster
        cnt, tail = self._counts(raster)
        fired = raster[0]
        fp = self.pop[fired].cpu().numpy()
        sums = [np.bincount(fp, weights=v[fired].double().cpu().numpy(), minlength=self.P) for v in self.state]
        nf = np.bincount(fp, minlength=self.P)
        cnt, pre = cnt.cpu().numpy(), self.tail.cpu().numpy()
        rows = self.maps.setdefault(key or f"{isi:.0f}", [])
        for w in range(self.c.cfg.wells):
            g = int(self.lab[w, s_])
            self.run[w] = self.run[w] + 1 if g >= 0 and self.last.get(w) == g else 0
            self.last[w] = g
            if g < 0:
                continue
            e, i = (w * self.G + g) * 2, (w * self.G + g) * 2 + 1
            other = [(w * self.G + h) * 2 + x for h in range(self.G) if h != g for x in (0, 1)]
            three = lambda v: [int(v[e]), int(v[i]), int(v[other].sum())]  # noqa: E731
            mean = [round(float(s[e] / nf[e]), 4) if nf[e] else None for s in sums]
            rows.append([s_, k, w, g, self.run[w], *three(pre), *(x for win in range(4) for x in three(cnt[win])),
                         int(nf[e]), int(nf[i]), *mean])
        self.tail = tail

    def result(self) -> dict:
        return {"spans": self.spans, "maps": self.maps}


def trace_reading(rows: list[dict]) -> dict | None:
    if not all("trace" in r for r in rows):
        return None
    ix = {k: i for i, k in enumerate(TRACE_FIELDS)}
    out = {}
    for isi in rows[0]["trace"]["maps"]:
        out[isi] = {}
        for name, lo, hi in TRACE_BINS:
            es = [(e, r["trace"]["spans"]) for r in rows for e in r["trace"]["maps"][isi] if lo <= e[ix["run"]] <= hi]
            if not es:
                continue
            rep = lambda w, p: round(float(np.mean([e[ix[f"{w}_{p}"]] - e[ix[f"pre_{p}"]] * sp[w] / sp["pre"] for e, sp in es])), 2)  # noqa: E731
            avg = lambda k: (round(float(np.mean(v)), 4) if (v := [e[ix[k]] for e, _ in es if e[ix[k]] is not None]) else None)  # noqa: E731
            out[isi][name] = {"n": len(es), **{f"{w}_{p}": rep(w, p) for w in ("early", "main", "late") for p in ("E", "I", "other")},
                              **{k: avg(k) for k in ("direct_E", "direct_I", "fired_E", "fired_I", "x_E", "release_E", "adapt_E")}}
    return out


def trace_verdict(arm: dict, soma: dict) -> str:
    a, s = arm["200"], soma["200"]
    first, first_s = a["first"]["main_E"], s["first"]["main_E"]
    if first_s <= 0:
        return "void"
    if first >= 0.5 * first_s:
        return "tires" if a["6th on"]["main_E"] <= first / 3 else "steady"
    return "held down" if a["first"]["early_E"] >= 0.5 * s["first"]["early_E"] else "too weak"


REPLAY_KEYS = ("spikes_quiet", "electrode_hz", "wells", "structure", "replies", "wires", "group_replies", "wire_kinds", "direct")


def replay_check(row: dict, stored: dict | None) -> dict | None:
    if stored is None:
        return None
    keys = [k for k in REPLAY_KEYS if k in row and k in stored]
    return {"same": all(row[k] == stored[k] for k in keys), "keys": keys}


def wire_kinds(G: np.ndarray, SE: np.ndarray, lab: np.ndarray) -> list[str] | None:
    q = D.choose_quad(G, SE)
    return None if q is None else ["same" if lab[q["enc"][k]] == lab[q["dec"][k]] else "cross" for k in (0, 1)]


def pooled_replies(rows: list[dict]) -> dict:
    keys = rows[0].keys()
    return {k: (round(sum(r[k][0] for r in rows) / n, 3) if (n := sum(r[k][1] for r in rows)) else None) for k in keys}


def job_run(job):
    import torch

    from biocompute.runguard import Guard

    name, params, seed, pz, model, out = job
    stem = job_key(name, {"params": params, "seed": seed, "proto": pz, "model": model})
    if clv.stop_requested():
        raise clv.Stopped(f"{stem} before start")
    t_wall, g = time.time(), Guard(f"{name}_s{seed}", out)
    dev = D.build(params, seed, model)
    c = dev.culture
    g.check(c.plasticity is None, "plasticity is on")
    w_ref = c.w.clone()
    xy = dev.mea.xy[:8].astype(float)
    dist = pair_dist(xy)
    row = {"name": name, "key": stem, "seed": seed, "params": params, "proto": pz, "rejected": None}
    grouped = c.cfg.groups > 1 and c.cfg.wells == 4
    lab = electrode_groups(dev) if grouped else None
    if grouped and dev.mea.axon_dist3 is not None:
        row["direct"] = direct_fired(dev, lab, pz["amp"])
    tracer = Trace(dev, lab, pz["pulse_gap_ms"]) if grouped and pz.get("trace") else None
    for _ in range(int(round(pz["warm_s"] * 10))):
        dev.step(100.0)
    n_q, t0_ms, ts, chs = int(round(pz["quiet_s"] * 10)), float(c.t_ms), [], []
    for i in range(n_q):
        if clv.stop_requested():
            raise clv.Stopped(f"{stem} at quiet step {i}/{n_q} (redone on resume)")
        a = float(c.t_ms)
        b = dev.step(100.0)
        ts.append((a - t0_ms + b.times_ms) / 1000.0)
        chs.append(b.channels.astype(np.int16))
        if i + 1 == int(round(pz["check_s"] * 10)):
            hz = sum(map(len, chs)) / pz["check_s"] / dev.n_channels
            if not F.REJECT_HZ[0] <= hz <= F.REJECT_HZ[1]:
                row["rejected"] = f"electrode rate {hz:.3g} Hz outside {F.REJECT_HZ} after {pz['check_s']} s"
                if pz.get("excess"):
                    row["check_hz"] = round(hz, 3)
                break
        if g.due():
            g.check(bool(torch.isfinite(c.v).all()), "culture.v has NaN/Inf")
            g.beat(i, n_q, phase="quiet")
    if row["rejected"] is None:
        t, ch = np.concatenate(ts), np.concatenate(chs).astype(int)
        row["spikes_quiet"] = int(len(t))
        row["electrode_hz"] = round(len(t) / pz["quiet_s"] / dev.n_channels, 3)
        row["wells"] = [F.well_measures((t, ch), None, w, pz["quiet_s"]) for w in range(4)]
        row["structure"] = [structure(counts_of(t[(ch >= 8 * w) & (ch < 8 * w + 8)], ch[(ch >= 8 * w) & (ch < 8 * w + 8)]
                                                - 8 * w, pz["quiet_s"]), dist) for w in range(4)]
        row["replies"] = {}
        row["wires"] = {}
        if grouped:
            row["group_replies"], row["wire_kinds"], row["electrode_groups"] = {}, {}, lab.tolist()
        if tracer:
            tracer.tail_from(dev.last_raster)
        for m in pz["maps"]:
            isi, stims, amp, key = m[0], m[1], (m[2] if len(m) > 2 else pz["amp"]), map_key(m)
            st_t, st_in, et, ec = [], [], [], []
            for s_ in range(8):
                for k in range(stims):
                    if clv.stop_requested():
                        raise clv.Stopped(f"{stem} at {isi} ms pulse {s_}/{k} (redone on resume)")
                    at = float(c.t_ms)
                    chans = np.array([8 * w + s_ for w in range(4)] * 2)
                    dev.stimulate(chans, np.array([0.0] * 4 + [pz["pulse_gap_ms"]] * 4), np.full(8, amp))
                    if tracer:
                        tracer.before()
                    b = dev.step(isi)
                    if tracer:
                        tracer.after(isi, s_, k, key)
                    st_t.append(at)
                    st_in.append(s_)
                    et.append(at + b.times_ms)
                    ec.append(b.channels.astype(np.int16))
                    if g.due():
                        g.check(bool(torch.isfinite(c.v).all()), "culture.v has NaN/Inf")
                        g.beat(s_, 8, phase=f"map {key} ms")
            T, CH, st_t, st_in = np.concatenate(et), np.concatenate(ec).astype(int), np.array(st_t), np.array(st_in)
            o = np.argsort(T, kind="stable")
            T, CH = T[o], CH[o]
            reps, wires, by_group, kinds = [], [], [], []
            for w in range(4):
                d = np.stack([D.evoked(T, CH, st_t, 8 * w + r) for r in range(8)], 1)
                G, SE, n = gain_map(d, st_in)
                reps.append(replies(G, SE, n >= 2, dist))
                wires.append(held_out_wires(d, st_in))
                if grouped:
                    by_group.append(replies_by_group(G, lab[w], dist))
                    kinds.append(wire_kinds(G, SE, lab[w]))
            row["replies"][key], row["wires"][key] = reps, wires
            if grouped:
                row["group_replies"][key], row["wire_kinds"][key] = by_group, kinds
            if pz.get("excess"):
                row.setdefault("evoked", {})[key] = [
                    {k: v for k, v in F.OS.map_measures(T, CH, st_t, st_in, list(range(8 * w, 8 * w + 8)), (t, ch, pz["quiet_s"])).items()
                     if k in EVOKED_KEYS} for w in range(4)]
        if pz.get("replay"):
            T, CH, st_t, st_e, st_q, gap, after = run_replay(dev, pz, tracer, g, stem)
            d_by_well = [np.stack([D.evoked(T, CH, st_t, 8 * w + r) for r in range(8)], 1) for w in range(4)]
            by_group, row["replay_counts"] = replay_replies(d_by_well, st_e, st_q, gap, after, lab, dist)
            row["group_replies"] |= by_group
            row.setdefault("evoked", {})["replay"] = [
                {k: v for k, v in F.OS.map_measures(T, CH, st_t, st_e, list(range(8 * w, 8 * w + 8)), (t, ch, pz["quiet_s"])).items()
                 if k in EVOKED_KEYS} for w in range(4)]
        if tracer:
            row["trace"] = tracer.result()
        if pz.get("ignite"):
            row["ignite"] = run_ignite(dev, pz, g, stem, (t, ch, pz["quiet_s"]))
    g.check(bool(torch.equal(c.w, w_ref)), "weights moved with plasticity off")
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
    p = out / "jobs" / f"{job_key(name, {'params': params, 'seed': seed, 'proto': pz, 'model': model})}.json"
    return json.loads(p.read_text()) if p.exists() else None


def spont_in_range(wells: list[dict], targets: dict) -> int:
    return int(sum(F.in_range(wells, targets).values()))


def arm_reading(rows: list[dict], base: dict | None, targets: dict, g=GATE) -> dict:
    if any(r.get("rejected") for r in rows):
        return {"rejected": [r["rejected"] for r in rows if r.get("rejected")], "passes": []}
    st = summary([s_ for r in rows for s_ in r["structure"]])
    reps = {k: [w for r in rows for w in r["replies"][k]] for k in rows[0]["replies"]}
    wires = {k: [w for r in rows for w in r["wires"][k]] for k in rows[0]["wires"]}
    avg = lambda xs, k: round(float(np.mean([x[k] for x in xs])), 3)  # noqa: E731
    ev = {k: {f: avg(v, f) for f in ("near", "mid", "far", "far_share", "responding")} for k, v in reps.items()}
    kw = {k: {"keeps": sum(x["keeps"] for x in v), "found_halves": sum(x["found"] for x in v),
              "own": avg([x for x in v if x["own"] is not None], "own") if any(x["own"] is not None for x in v) else None,
              "cross": avg([x for x in v if x["cross"] is not None], "cross") if any(x["cross"] is not None for x in v) else None}
          for k, v in wires.items()}
    hz = float(np.median([r["electrode_hz"] for r in rows]))
    wells = [w for r in rows for w in r["wells"]]
    out = {"structure": {k: v for k, v in st.items() if k != "by_distance"}, "by_distance": st["by_distance"], "replies": ev,
           "wires": kw, "electrode_hz": round(hz, 3), "spont_in_range": spont_in_range(wells, targets)}
    fast = ev["200"]
    ok = {"groups": st["with_two_or_more"] >= g["grouped_min"] and st["one_whole"] <= g["whole_max"]
          and (st["within"] or 0.0) >= g["within_min"] and st["between"] is not None and st["between"] <= g["between_max"],
          "replies": fast["near"] >= g["near_min"] and fast["far"] <= g["far_share"] * fast["near"],
          "wires": all(v["keeps"] >= g["wires_min"] for v in kw.values())}
    if base is not None:
        r = hz / max(base["electrode_hz"], 1e-9)
        ok["calm"] = (out["spont_in_range"] >= base["spont_in_range"] - g["spont_slack"]
                      and g["rate_ratio"][0] <= r <= g["rate_ratio"][1])
    out["checks"] = {k: bool(v) for k, v in ok.items()}
    out["passes"] = [k for k, v in ok.items() if v]
    return out


def run(out: Path, workers: int, smoke: bool, score_only: bool, arms: list[str], trace: bool = False,
        fresh: tuple[list[str], tuple[int, ...]] | None = None, ruled: bool = False) -> dict:
    plain = PROTO | SMOKE_PROTO if smoke else dict(PROTO)
    pz = plain | {"trace": True} if trace else plain
    model = dict(D.SMOKE_MODEL) if smoke else {}
    seeds = SEEDS[:1] if smoke else SEEDS
    f_arms, f_seeds = (fresh[0], fresh[1][:1] if smoke else fresh[1]) if fresh else ([], ())
    base = dict(D.candidates(False))[BASE]
    pairs = [(n, s_) for n in arms for s_ in seeds] + [(n, s_) for n in f_arms for s_ in f_seeds]
    jobs = {(n, s_): (n, params_for(n, base), s_, proto_for(n, base, plain, trace), model, out) for n, s_ in pairs}
    if not score_only:
        todo = [j for j in jobs.values() if load_row(j) is None]
        if todo:
            threads = max(1, min(4, (os.cpu_count() or 4) // max(workers, 1)))
            res = clv.pool_map(_job_safe, todo, min(workers, len(todo)), threads)
            stopped = [r["stopped"] for r in res if "stopped" in r]
            if stopped:
                print(json.dumps({"stopped": len(stopped), "first": stopped[0]}), flush=True)
                raise SystemExit(0)
    targets = json.loads(F.FIT_TARGETS.read_text())["real"]["fs369"]["targets"]
    rows = {n: [load_row(jobs[(n, s_)]) for s_ in seeds] for n in arms}
    done = {n: v for n, v in rows.items() if all(r is not None for r in v)}
    base_reading = arm_reading(done["base"], None, targets) if "base" in done else None
    readings = {n: arm_reading(v, base_reading, targets) for n, v in done.items()}
    if base_reading is not None:
        readings["base"] = arm_reading(done["base"], base_reading, targets)
    order = sorted((n for n in readings if "checks" in readings[n]), key=lambda n: -len(readings[n]["passes"]))
    real = {"spontaneous": real_spontaneous(), "evoked": real_evoked()} if not smoke else {}
    by_group = {n: r for n, v in done.items() if (r := group_reading(v))}
    direct = {n: r for n, v in done.items() if (r := direct_reading(v))}
    traced = {}
    if trace:
        traced["trace"] = {n: r for n, v in done.items() if (r := trace_reading(v))}
        traced["replay"] = {f"{n}_s{s_}": replay_check(rows[n][i], load_row((n, *jobs[(n, s_)][1:3], plain, *jobs[(n, s_)][4:])))
                            for n in done if "trace" in jobs[(n, seeds[0])][3] for i, s_ in enumerate(seeds)}
        soma = traced["trace"].get("g3_l0")
        traced["verdict"] = {n: trace_verdict(r, soma) for n, r in traced["trace"].items() if soma and n != "g3_l0"}
    res = {**traced, **({"group_readings": by_group} if by_group else {}), **({"direct": direct} if direct else {}), "proto": pz, "seeds": seeds, "gate": GATE,
           "arms": {n: ALL_ARMS[n] for n in arms}, "base": BASE, "real": real,
           "missing": sorted(set(arms) - set(done)), "readings": readings, "order": order,
           "wall_s": {n: [r["wall_s"] for r in v] for n, v in done.items()}}
    if ruled:
        res["rule"] = {n: group_rule(done[n], readings[n]) for n in by_group}
        res["spontaneous"] = {n: spont_medians(v) for n, v in done.items()}
    if fresh:
        f_rows = {n: [load_row(jobs[(n, s_)]) for s_ in f_seeds] for n in f_arms}
        f_done = {n: v for n, v in f_rows.items() if all(r is not None for r in v)}
        f_read = {n: arm_reading(v, base_reading, targets) for n, v in f_done.items()}
        f_trace = {n: r for n, v in f_done.items() if (r := trace_reading(v))}
        soma = traced.get("trace", {}).get("g3_l0")
        res["fresh"] = {"seeds": f_seeds, "readings": f_read,
                        "group_readings": {n: r for n, v in f_done.items() if (r := group_reading(v))},
                        "rule": {n: group_rule(v, f_read[n]) for n, v in f_done.items() if all("group_replies" in r for r in v)},
                        "spontaneous": {n: spont_medians(v) for n, v in f_done.items()},
                        "direct": {n: r for n, v in f_done.items() if (r := direct_reading(v))},
                        "trace": f_trace, "verdict": {n: trace_verdict(r, soma) for n, r in f_trace.items() if soma},
                        "missing": sorted(set(f_arms) - set(f_done)),
                        "wall_s": {n: [r["wall_s"] for r in v] for n, v in f_done.items()}}
    return res


def group_reading(rows: list[dict]) -> dict | None:
    if not all("group_replies" in r for r in rows):
        return None
    out = {}
    for isi in rows[0]["group_replies"]:
        wells = [w for r in rows for w in r["group_replies"][isi]]
        kinds = [k for r in rows for q in r["wire_kinds"].get(isi, []) if q for k in q]
        out[isi] = pooled_replies(wells) | {"wires_same_group": f"{kinds.count('same')}/{len(kinds)}"}
    return out


def group_rule(rows: list[dict], reading: dict, g=GROUP_RULE, keys=("200", "1000"), wire_key: str | None = None) -> dict:
    fast, slow = keys
    wk = wire_key or fast
    pooled = {}
    for isi in keys:
        s = {"same": [0.0, 0], "cross": [0.0, 0]}
        for r in rows:
            for w in r["group_replies"][isi]:
                for k, (v, n) in w.items():
                    s[k.split("_")[0]][0] += v
                    s[k.split("_")[0]][1] += n
        pooled[isi] = {k: v / n if n else None for k, (v, n) in s.items()}
    kinds = [k for r in rows for q in r["wire_kinds"][wk] if q for k in q]
    same, other = {k: v["same"] for k, v in pooled.items()}, {k: v["cross"] for k, v in pooled.items()}
    parts = {f"other_{fast}": other[fast] is not None and other[fast] <= g["other_max"],
             f"other_{slow}": other[slow] is not None and other[slow] <= g["other_max"],
             f"same_{fast}": same[fast] is not None and same[fast] >= g["same_min"],
             f"wires_{wk}": reading["wires"][wk]["keeps"] >= g["wires_min"],
             f"in_group_{wk}": bool(kinds) and kinds.count("same") / len(kinds) >= g["in_group_min"]}
    return {"same": same, "other": other, f"in_group_{wk}": f"{kinds.count('same')}/{len(kinds)}", "parts": parts, "met": sum(parts.values())}


def strength(rule: dict, real: dict, band=REAL_BAND, gaps=REAL_GAPS) -> dict:
    ratio = {isi: rule["same"][isi] / (sum(real["same"][gap]) / 2) for isi, gap in gaps.items()}
    return {"ratio": {k: round(v, 3) for k, v in ratio.items()}, "real": all(band[0] <= v <= band[1] for v in ratio.values())}


def spont_medians(rows: list[dict]) -> dict:
    med = lambda wells: {k: (None if (m := F.median_of(wells, k)) is None else round(float(m), 3)) for k in F.GATED}  # noqa: E731
    return {"pooled": med([w for r in rows for w in r["wells"]]), "by_seed": {str(r["seed"]): med(r["wells"]) for r in rows}}


def strict_replies(reading: dict, g=GATE) -> dict:
    return {k: bool(v["near"] >= g["near_min"] and abs(v["far"]) <= g["far_share"] * v["near"])
            for k, v in reading.get("replies", {}).items()}


def table(res: dict) -> str:
    lines = [f"{'arm':20s} passes  groups2+ whole within between | near far(200ms) share | keeps 200/1000 | Hz spont"]
    for n in res["order"]:
        r = res["readings"][n]
        s_, e2, w = r["structure"], r["replies"]["200"], r["wires"]
        f = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
        lines.append(f"{n:20s} {len(r['passes'])}/4     {s_['with_two_or_more']}/{s_['organoids']}    {s_['one_whole']}    "
                     f"{f(s_['within'])}  {f(s_['between'])}   | {e2['near']:.2f} {e2['far']:.2f} {e2['far_share']:.2f}   | "
                     f"{' / '.join(str(v['keeps']) for v in w.values())}        | {r['electrode_hz']:.2f} {r['spont_in_range']}")
    return "\n".join(lines)


def trace_table(res: dict) -> str:
    cols = ("n", "fired_E", "fired_I", "x_E", "adapt_E", "early_E", "early_I", "main_E", "main_I", "main_other", "late_E")
    lines = [json.dumps({"replay": res["replay"], "verdict": res["verdict"]})]
    for n, r in res["trace"].items():
        for isi, bins in r.items():
            lines.append(f"{n} {isi} ms  " + " ".join(f"{c:>10s}" for c in cols))
            for b, v in bins.items():
                lines.append(f"  {b:12s}" + " ".join(f"{'-' if v[c] is None else round(v[c], 2):>10}" for c in cols))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/structure_organoid")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--second", action="store_true")
    ap.add_argument("--third", action="store_true")
    ap.add_argument("--fourth", action="store_true")
    ap.add_argument("--fifth", action="store_true")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--recovery", action="store_true")
    ap.add_argument("--reach", action="store_true")
    ap.add_argument("--excitation", action="store_true")
    ap.add_argument("--excitation-fine", action="store_true")
    a = ap.parse_args()
    which = next((k for k in ("second", "third", "fourth", "fifth", "trace", "recovery", "reach", "excitation", "excitation_fine") if getattr(a, k)),
                 "first")
    grouped = which in ("third", "fourth", "fifth", "trace", "recovery", "reach", "excitation", "excitation_fine")
    trace = which in ("trace", "recovery", "reach", "excitation", "excitation_fine")
    import faulthandler

    faulthandler.register(signal.SIGUSR1)
    out = Path(a.out)
    arms = a.arms or SETS[which][0]
    if a.smoke:
        out, arms = out / "smoke", ["g3_l0" if trace else "base", SETS[which][1]]
        if not a.score_only:
            shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": a.smoke, "workers": a.workers}), flush=True)
    res = run(out, a.workers, a.smoke, a.score_only, arms, trace, FRESH.get(which), which in RULED)
    if a.second:
        res["strict_replies"] = {n: strict_replies(r) for n, r in res["readings"].items()}
    if grouped:
        res["real_group_replies"] = real_group_replies(runs=trace) if not a.smoke else {}
    if grouped and res["real_group_replies"]:
        for part in (res, res.get("fresh", {})):
            if "rule" in part:
                part["strength"] = {n: strength(r, res["real_group_replies"]) for n, r in part["rule"].items()}
    (out / SETS[which][2]).write_text(json.dumps(res, indent=1, default=str))
    print(table(res), flush=True)
    if a.second:
        print(json.dumps({"strict_replies": res["strict_replies"]}), flush=True)
    if grouped:
        print(json.dumps({"group_readings": res.get("group_readings", {}), "real": res["real_group_replies"]}, indent=1), flush=True)
    if trace:
        print(trace_table(res), flush=True)
    if "rule" in res:
        print(json.dumps({k: res.get(k) for k in ("rule", "strength", "spontaneous", "fresh")}, indent=1, default=str), flush=True)
    print(json.dumps({"real": res["real"], "missing": res["missing"], "order": res["order"][:6]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
