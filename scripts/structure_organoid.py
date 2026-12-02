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
ALL_ARMS = ARMS | SECOND | THIRD | FOURTH | FIFTH
FIRST_KEPT = ("base", "g3_l0", "g5_l0", "g3_l0_reach40_x2", "g5_l0_reach40")
SETS = {
    "first": (list(ARMS), "g5_l05_reach40_x2", "structure.json"),
    "second": ([*FIRST_KEPT, *SECOND], "g3_l01_reach55_x2", "structure2.json"),
    "third": (["base", "g3_l0", "g5_l0", *THIRD], "g3_l0_gap100", "structure3.json"),
    "fourth": (["base", "g3_l0_gap100", "g3_l0_gap100_inh70", "g3_l0_gap100_reach70", *FOURTH], "g3_l0_gap100_reach60_inh70", "structure4.json"),
    "fifth": (["base", "g3_l0", "g3_l0_gap100", "g3_l0_gap100_reach70_inh85", *FIFTH], "g3_l0_axon15", "structure5.json"),
}
GATE = dict(grouped_min=4, whole_max=2, within_min=0.57, between_max=0.23, near_min=0.3, far_share=0.1, spont_slack=1,
            rate_ratio=(0.5, 2.0), wires_min=4)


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
        d = np.zeros((len(times), 8))
        for r in range(8):
            s_ = t[e == 8 * g + r]
            at = lambda ms: np.searchsorted(s_, times + int(ms * FD.MS))  # noqa: E731,B023
            d[:, r] = at(60) - at(14) - (at(0) - at(-46))
        G, SE, n = gain_map(d, src, 8)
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


def real_group_replies(quiet_h: float = 19.0, bands=((150, 300), (300, 700), (700, 1500))) -> dict:
    rec = FD.load_record(FD.FS["fs369"], "fs369")
    ev = FD.stim_events(rec["st"])
    keep = np.abs(rec["amp"]) <= ART_UV
    t, e = rec["t"][keep], rec["e"][keep]
    n_pulse = ev["keys"].index("nb_stim_pulse")
    out: dict[str, dict[str, list]] = {k: {f"{a}-{b}": [] for a, b in bands} for k in ("same", "cross")}
    used, dist = 0, pair_dist(FS_XY)
    for g in range(4):
        loc = np.right_shift(ev["mask"], 8 * g) & 0xFF
        touch = np.flatnonzero(loc > 0)
        tt = ev["t"][touch]
        hi = min(t[0] + int(quiet_h * 3600 * FD.S), tt[0] if len(tt) else t[-1])
        q = (t >= t[0]) & (t < hi) & (e >= 8 * g) & (e < 8 * g + 8)
        lab = quiet_labels((t[q] - t[0]) / FD.S, e[q] - 8 * g, (hi - t[0]) / FD.S)
        if len(np.unique(lab[lab >= 0])) < 2 or not len(tt):
            continue
        gap = np.r_[np.inf, np.diff(tt) / FD.MS]
        after = np.r_[np.diff(tt) / FD.MS, np.inf]
        one = (loc[touch] & (loc[touch] - 1)) == 0
        def pulses(lo, up):
            use = [j for j, i in enumerate(touch) if one[j] and ev["setting"][i] is not None and after[j] >= 100
                   and lo <= gap[j] < up and int(ev["setting"][i][n_pulse]) == 2]
            src = np.array([int(loc[touch[j]]).bit_length() - 1 for j in use], int)
            times, d = tt[use], np.zeros((len(use), 8))
            for r in range(8):
                s_ = t[e == 8 * g + r]
                at = lambda ms: np.searchsorted(s_, times + int(ms * FD.MS))  # noqa: E731,B023
                d[:, r] = at(60) - at(14) - (at(0) - at(-46))
            return gain_map(d, src, 8)

        def group_mean(G, n, kind):
            m = (lab[:, None] == lab[None, :] if kind == "same" else lab[:, None] != lab[None, :])
            m &= (lab >= 0)[:, None] & (lab >= 0)[None, :] & ~np.eye(8, dtype=bool) & (n >= REAL_MIN_N)[:, None]
            return float(G[m].mean()) if m.any() else None

        G, SE, n = pulses(*REAL_GAP_MS)
        if replies(G, SE, n >= REAL_MIN_N, dist)["responding"] < 0.1:
            continue
        used += 1
        for a, b in bands:
            G, _, n = pulses(a, b)
            for kind in ("same", "cross"):
                if (v := group_mean(G, n, kind)) is not None:
                    out[kind][f"{a}-{b}"].append(v)
    return {"source": "FinalSpark (fs369, confidential, finalspark.com, Jordan et al. 2024); groups from the first 19 h before any "
                      "stimulus, replies 14-60 ms after the pulse minus the 46 ms before, two-pulse stimuli; "
                      "mean over pairs, range over organoids", "organoids": used,
            **{k: {b: [round(min(v), 2), round(max(v), 2)] for b, v in d.items() if v} for k, d in out.items()}}


def params_for(name: str, base: dict) -> dict:
    p = dict(base)
    for k, v in ALL_ARMS[name].items():
        p[k] = round(base[k] * v, 6) if k in ("k_pc", "w_inh") else v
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


def replies_by_group(G: np.ndarray, lab: np.ndarray, dist: np.ndarray) -> dict:
    out = {}
    for kind in ("same", "cross"):
        for band, m in (("near", dist <= NEAR), ("mid", (dist > NEAR) & (dist <= MID)), ("far", dist > MID)):
            ok = m & (lab[:, None] == lab[None, :] if kind == "same" else lab[:, None] != lab[None, :])
            ok &= ~np.eye(len(lab), dtype=bool) & (lab >= 0)[:, None] & (lab >= 0)[None, :]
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
        for isi, stims in pz["maps"]:
            st_t, st_in, et, ec = [], [], [], []
            for s_ in range(8):
                for k in range(stims):
                    if clv.stop_requested():
                        raise clv.Stopped(f"{stem} at {isi} ms pulse {s_}/{k} (redone on resume)")
                    at = float(c.t_ms)
                    chans = np.array([8 * w + s_ for w in range(4)] * 2)
                    dev.stimulate(chans, np.array([0.0] * 4 + [pz["pulse_gap_ms"]] * 4), np.full(8, pz["amp"]))
                    b = dev.step(isi)
                    st_t.append(at)
                    st_in.append(s_)
                    et.append(at + b.times_ms)
                    ec.append(b.channels.astype(np.int16))
                    if g.due():
                        g.check(bool(torch.isfinite(c.v).all()), "culture.v has NaN/Inf")
                        g.beat(s_, 8, phase=f"map {isi:.0f} ms")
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
            row["replies"][f"{isi:.0f}"], row["wires"][f"{isi:.0f}"] = reps, wires
            if grouped:
                row["group_replies"][f"{isi:.0f}"], row["wire_kinds"][f"{isi:.0f}"] = by_group, kinds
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


def run(out: Path, workers: int, smoke: bool, score_only: bool, arms: list[str]) -> dict:
    pz = PROTO | SMOKE_PROTO if smoke else dict(PROTO)
    model = dict(D.SMOKE_MODEL) if smoke else {}
    seeds = SEEDS[:1] if smoke else SEEDS
    base = dict(D.candidates(False))[BASE]
    jobs = {(n, s_): (n, params_for(n, base), s_, pz, model, out) for n in arms for s_ in seeds}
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
    return {**({"group_readings": by_group} if by_group else {}), **({"direct": direct} if direct else {}), "proto": pz, "seeds": seeds, "gate": GATE,
            "arms": {n: ALL_ARMS[n] for n in arms}, "base": BASE, "real": real,
            "missing": sorted(set(arms) - set(done)), "readings": readings, "order": order,
            "wall_s": {n: [r["wall_s"] for r in v] for n, v in done.items()}}


def group_reading(rows: list[dict]) -> dict | None:
    if not all("group_replies" in r for r in rows):
        return None
    out = {}
    for isi in rows[0]["group_replies"]:
        wells = [w for r in rows for w in r["group_replies"][isi]]
        kinds = [k for r in rows for q in r["wire_kinds"][isi] if q for k in q]
        out[isi] = pooled_replies(wells) | {"wires_same_group": f"{kinds.count('same')}/{len(kinds)}"}
    return out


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
    a = ap.parse_args()
    which = next((k for k in ("second", "third", "fourth", "fifth") if getattr(a, k)), "first")
    grouped = which in ("third", "fourth", "fifth")
    import faulthandler

    faulthandler.register(signal.SIGUSR1)
    out = Path(a.out)
    arms = a.arms or SETS[which][0]
    if a.smoke:
        out, arms = out / "smoke", ["base", SETS[which][1]]
        if not a.score_only:
            shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": a.smoke, "workers": a.workers}), flush=True)
    res = run(out, a.workers, a.smoke, a.score_only, arms)
    if a.second:
        res["strict_replies"] = {n: strict_replies(r) for n, r in res["readings"].items()}
    if grouped:
        res["real_group_replies"] = real_group_replies() if not a.smoke else {}
    (out / SETS[which][2]).write_text(json.dumps(res, indent=1, default=str))
    print(table(res), flush=True)
    if a.second:
        print(json.dumps({"strict_replies": res["strict_replies"]}), flush=True)
    if grouped:
        print(json.dumps({"group_readings": res.get("group_readings", {}), "real": res["real_group_replies"]}, indent=1), flush=True)
    print(json.dumps({"real": res["real"], "missing": res["missing"], "order": res["order"][:6]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
