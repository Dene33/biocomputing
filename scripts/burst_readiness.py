from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import burst_rise as BR  # noqa: E402
import drift_organoid as D  # noqa: E402
import finalspark_data as FD  # noqa: E402
import refit_grouped as G  # noqa: E402
import structure_organoid as S  # noqa: E402

from biocompute.runguard import job_key  # noqa: E402

ROOT = BR.ROOT
READY = dict(since_edges_s=(0.0, 10.5, 20.5, 40.5, 80.5, np.inf), k_max=4, reply_ms=300.0, ibi_q=(5, 10, 25, 50, 75),
             near_s=20.5, far_s=40.5, ratio_max=2 / 3, min_pulses=30)
EPISODE = dict(sigma_s=150.0, grid_s=1.0, surrogates=200, seed=31, min_bursts=10, q_hi=97.5, alpha=0.05, short_s=10.5,
               episode_gap_s=20.5, min_episode=3, hazard_edges_s=(0.0, 10.5, 20.5, 40.5, 80.5, np.inf), sigma_check_s=(60.0,))
SILENCE = dict(merge_s=0.5, edges_s=(0.5, 1.0, 2.0, 3.5, 5.0, 7.5, 10.5),
               checks=((0.0, (0.0, 0.5, 1.0, 2.0, 3.5, 5.0, 7.5, 10.5)), (1.0, (1.0, 2.0, 3.5, 5.0, 7.5, 10.5))),
               surrogates=200, seed=37, min_events=5, delayed_ratio=2 / 3, peak_from_s=1.0, q=(2.5, 97.5))
GROUPS = dict(merge_s=0.5, edges_s=SILENCE["edges_s"], window_s=(0.5, 3.5, 10.5), within_peak=1.5, between_min=1.5,
              partial_max=0.75, whole_min=0.9, fixed_min=0.8, varied_max=0.5, min_bursts=5, shuffles=200, seed=41,
              keeps=(0.36, 0.31), near_um=60.0, start_share=0.1, bin_ms=5.0, lead_ms=100.0, pairs=2000)
_ERF = np.frompyfunc(math.erf, 1, 1)


def since_last(pulse_ms: np.ndarray, hit: np.ndarray, spont_ms: np.ndarray) -> np.ndarray:
    ev = np.sort(np.r_[np.asarray(spont_ms, float), pulse_ms[hit]])
    j = np.searchsorted(ev, pulse_ms, "left")
    last = np.where(j > 0, ev[np.maximum(j - 1, 0)], -np.inf)
    return (pulse_ms - last) / 1000.0


def pulses_since_hit(hit: np.ndarray) -> np.ndarray:
    out, k = np.zeros(len(hit), int), 10**6
    for i, h in enumerate(hit):
        out[i] = k
        k = 1 if h else k + 1
    return out


def outside_replies(starts_ms: np.ndarray, pulse_ms: np.ndarray, reply_ms: float) -> np.ndarray:
    j = np.searchsorted(pulse_ms, starts_ms, "right") - 1
    after = np.where(j >= 0, starts_ms - pulse_ms[np.maximum(j, 0)], np.inf)
    return starts_ms[after > reply_ms]


def cell(q: np.ndarray, hit: np.ndarray, src: np.ndarray) -> np.ndarray:
    exp = np.zeros(len(hit))
    for s in np.unique(src):
        for x in np.unique(q[src == s]):
            m = (src == s) & (q == x)
            exp[m] = hit[m].mean()
    return exp


def binned(key: np.ndarray, hit: np.ndarray, exp: np.ndarray, edges) -> list[dict]:
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (key > lo) & (key <= hi)
        e = float(exp[m].sum())
        out.append({"from": lo, "to": hi, "pulses": int(m.sum()), "hits": int(hit[m].sum()),
                    "share": round(float(hit[m].mean()), 3) if m.any() else None,
                    "obs_over_exp": round(float(hit[m].sum()) / e, 3) if e > 0 else None})
    return out


def readiness(rows: list[dict], r=READY) -> dict:
    if not rows:
        return {"pulses": 0}
    q = np.concatenate([x["q"] for x in rows])
    hit = np.concatenate([x["hit"] for x in rows]).astype(bool)
    src = np.concatenate([np.full(len(x["hit"]), i) for i, x in enumerate(rows)])
    exp = cell(q, hit, src)
    out = {"pulses": int(len(hit)), "hits": int(hit.sum()), "sources": len(rows),
           "by_pulses_since_hit": binned(np.concatenate([pulses_since_hit(x["hit"].astype(bool)) for x in rows]).astype(float),
                                         hit, exp, [0.5 + k for k in range(r["k_max"])] + [np.inf])}
    if all("since_s" in x for x in rows):
        since = np.concatenate([x["since_s"] for x in rows])
        out["by_time_since_burst_s"] = binned(since, hit, exp, r["since_edges_s"])
        near, far = since <= r["near_s"], since > r["far_s"]
        en, ef = exp[near].sum(), exp[far].sum()
        oe_n = hit[near].sum() / en if en > 0 else None
        oe_f = hit[far].sum() / ef if ef > 0 else None
        ratio = oe_n / oe_f if oe_n is not None and oe_f else None
        out["near_far"] = {"near_pulses": int(near.sum()), "far_pulses": int(far.sum()),
                           "near_oe": None if oe_n is None else round(float(oe_n), 3),
                           "far_oe": None if oe_f is None else round(float(oe_f), 3),
                           "ratio": None if ratio is None else round(float(ratio), 3),
                           "slow_recovery": bool(ratio is not None and ratio <= r["ratio_max"]
                                                 and min(near.sum(), far.sum()) >= r["min_pulses"])}
    return out


def ibis(starts: list[np.ndarray], r=READY) -> dict:
    x = np.concatenate([np.diff(np.sort(s)) / 1000.0 for s in starts if len(s) > 1]) if starts else np.zeros(0)
    return {"n": int(len(x)), "quantiles_s": np.percentile(x, r["ibi_q"]).round(2).tolist() if len(x) else None,
            "share_under_10s": round(float((x < 10.0).mean()), 3) if len(x) else None,
            "share_under_20s": round(float((x < 20.0).mean()), 3) if len(x) else None,
            "cv": round(float(x.std() / x.mean()), 3) if len(x) else None}


def lv_terms(starts_s) -> np.ndarray:
    g = np.diff(np.sort(np.asarray(starts_s, float)))
    if len(g) < 2:
        return np.zeros(0)
    return 3.0 * ((g[:-1] - g[1:]) / (g[:-1] + g[1:])) ** 2


def drift_density(starts_s, dur_s: float, e=EPISODE) -> tuple:
    tg = np.arange(0.0, dur_s, e["grid_s"]) + e["grid_s"] / 2
    z = (tg[:, None] - np.asarray(starts_s, float)[None, :]) / e["sigma_s"]
    s2 = e["sigma_s"] * math.sqrt(2.0)
    mass = 0.5 * (_ERF((dur_s - tg) / s2) - _ERF(-tg / s2)).astype(float)
    return tg, np.exp(-0.5 * z ** 2).sum(1) / mass + 1e-12


def drift_surrogate(starts_s, ends_s, dur_s: float, rng, e=EPISODE, labels=None) -> tuple:
    st = np.asarray(starts_s, float)
    d = np.asarray(ends_s, float) - st
    tg, lam = drift_density(st, dur_s, e)
    cdf = np.cumsum(lam) / lam.sum()
    x = np.sort(np.interp(rng.random(len(st)), cdf, tg)) * (max(dur_s - d.sum(), 1e-9) / dur_s)
    k = rng.permutation(len(d))
    dd = d[k]
    s_new = x + np.r_[0.0, np.cumsum(dd)[:-1]]
    return (s_new, s_new + dd) if labels is None else (s_new, s_new + dd, np.asarray(labels)[k])


def hazard(recs: list, edges) -> tuple:
    edges = np.asarray(edges, float)
    ev, risk = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    for st, dur_s in recs:
        st = np.sort(np.asarray(st, float))
        if len(st) == 0:
            continue
        spans = np.r_[np.diff(st), dur_s - st[-1]]
        for i, g in enumerate(spans):
            risk += np.clip(np.minimum(edges[1:], g) - edges[:-1], 0.0, None)
            if i < len(st) - 1:
                ev[np.searchsorted(edges, g, "right") - 1] += 1
    return ev, risk


def spearman(a, b) -> float | None:
    from scipy.stats import rankdata

    ra, rb = rankdata(a), rankdata(b)
    if len(ra) < 3 or ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def unit_ranks(x) -> np.ndarray:
    from scipy.stats import rankdata

    return (rankdata(x) - 0.5) / len(x)


def sign_p(k: int, n: int) -> float | None:
    if n == 0:
        return None
    tail = sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2.0 * tail)


def burst_record(t_ms: np.ndarray, ch: np.ndarray, dur_s: float) -> dict:
    t = np.sort(np.asarray(t_ms, float))
    b = BR.ms_bursts(np.asarray(t_ms, float), ch, dur_s)
    st = np.array([x for x, _ in b]) / 1000.0
    en = np.array([y for _, y in b]) / 1000.0
    size = (np.searchsorted(t, en * 1000.0, "right") - np.searchsorted(t, st * 1000.0, "left")).astype(float)
    return {"st": st, "en": en, "size": size, "dur_s": float(dur_s)}


def episode_record(w: dict, quiet_s: float) -> dict:
    b = np.array(w["quiet_bursts"], float).reshape(-1, 3)
    return {"st": b[:, 0] / 1000.0, "en": b[:, 1] / 1000.0, "size": b[:, 2], "dur_s": float(quiet_s)}


def merge_record(rec: dict, silence_s: float) -> dict:
    st = rec["st"]
    if not silence_s or len(st) == 0:
        return rec
    head = np.flatnonzero(np.r_[True, st[1:] - rec["en"][:-1] >= silence_s])
    return {"st": st[head], "en": np.maximum.reduceat(rec["en"], head), "size": np.add.reduceat(rec["size"], head),
            "dur_s": rec["dur_s"]}


def silence_hazard(recs: list[dict], edges) -> tuple:
    edges = np.asarray(edges, float)
    ev, risk = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    for x in recs:
        st, en = np.asarray(x["st"], float), np.asarray(x["en"], float)
        if len(st) == 0:
            continue
        spans = np.r_[st[1:] - en[:-1], x["dur_s"] - en[-1]]
        for i, g in enumerate(spans):
            risk += np.clip(np.minimum(edges[1:], g) - edges[:-1], 0.0, None)
            if i < len(st) - 1 and edges[0] <= g < edges[-1]:
                ev[np.searchsorted(edges, g, "right") - 1] += 1
    return ev, risk


def silence_verdict(bins: list[dict], s=SILENCE) -> str:
    ok = [b for b in bins if b["bursts"] >= s["min_events"] and b["ratio"] is not None]
    if not ok:
        return "too few"
    peak = max(ok, key=lambda b: b["ratio"])
    if peak is bins[0]:
        return "immediate"
    first = bins[0]["ratio"]
    if peak["from"] >= s["peak_from_s"] and first is not None and first <= s["delayed_ratio"] * peak["ratio"]:
        return "delayed"
    return "flat"


def keep_parts(keep: dict | None, obs: list, cp: list, hazard, edges) -> None:
    if keep is None:
        return
    if "ev" not in keep:
        keep |= dict(zip(("ev", "risk"), map(np.array, zip(*(hazard([x], edges) for x in obs)))))
        keep["cev"], keep["crisk"] = np.zeros_like(keep["ev"]), np.zeros_like(keep["risk"])
    for i, c in enumerate(cp):
        n, rk = hazard([c], edges)
        keep["cev"][i] += n
        keep["crisk"][i] += rk


def silence_reading(recs: list[dict], src: int, merge_s: float, edges, s=SILENCE, e=EPISODE, keep: dict | None = None) -> dict:
    recs = [merge_record(x, merge_s) for x in recs if len(x["st"]) >= 3]
    if not recs:
        return {"recordings": 0, "verdict": "too few"}
    rng = np.random.default_rng([s["seed"], src, int(round(merge_s * 10))])
    ev, risk = silence_hazard(recs, edges)
    sev, srisk = [], []
    for _ in range(s["surrogates"]):
        cp = []
        for x in recs:
            a, z = drift_surrogate(x["st"], x["en"], x["dur_s"], rng, e)
            cp.append(merge_record({"st": a, "en": z, "size": np.ones(len(a)), "dur_s": x["dur_s"]}, merge_s))
        n, rk = silence_hazard(cp, edges)
        keep_parts(keep, recs, cp, silence_hazard, edges)
        sev.append(n)
        srisk.append(rk)
    sev, srisk = np.array(sev), np.array(srisk)
    base = sev.sum(0) / srisk.sum(0)
    each = np.divide(sev, srisk, out=np.full(sev.shape, np.nan), where=srisk > 0) / base
    band = np.nanpercentile(each, s["q"], axis=0)
    bins = [{"from": float(lo), "to": float(hi), "bursts": int(n), "risk_min": round(float(rk) / 60, 2),
             "per_min": round(float(n / rk * 60), 3) if rk > 0 else None,
             "ratio": round(float(n / rk / b0), 3) if rk > 0 and b0 > 0 else None,
             "drift_band": [round(float(v), 3) for v in bd]}
            for lo, hi, n, rk, b0, bd in zip(edges[:-1], edges[1:], ev, risk, base, band.T)]
    return {"recordings": len(recs), "merge_s": merge_s, "silences": int(sum(len(x["st"]) - 1 for x in recs)), "bins": bins,
            "verdict": silence_verdict(bins, s)}


def episodes_of(rec: dict, gap_s: float) -> list[dict]:
    st, en, size = rec["st"], rec["en"], rec["size"]
    if len(st) < 3:
        return []
    groups = np.split(np.arange(len(st)), np.flatnonzero(np.diff(st) > gap_s) + 1)
    return [{"n": len(g), "before": st[g[0]] - en[groups[k - 1][-1]], "after": st[groups[k + 1][0]] - en[g[-1]],
             "sizes": size[g]} for k, g in enumerate(groups) if 0 < k < len(groups) - 1]


def silences(rec: dict) -> tuple:
    st, en = rec["st"], rec["en"]
    return rec["size"][1:-1], st[1:-1] - en[:-2], st[2:] - en[1:-1], (en - st)[1:-1]


def drift_check(recs: list[dict], src: int, sigma_s: float, e=EPISODE) -> dict:
    ee = e | {"sigma_s": sigma_s}
    rng = np.random.default_rng([e["seed"], src, int(sigma_s)])
    short, ev = [], []
    for _ in range(e["surrogates"]):
        sims = [drift_surrogate(x["st"], x["en"], x["dur_s"], rng, ee)[0] for x in recs]
        short.append(float((np.concatenate([np.diff(s_) for s_ in sims]) < e["short_s"]).mean()))
        ev.append(hazard([(s_, x["dur_s"]) for s_, x in zip(sims, recs)], e["hazard_edges_s"]))
    n, rk = hazard([(x["st"], x["dur_s"]) for x in recs], e["hazard_edges_s"])
    sn, sr = np.mean([a for a, _ in ev], 0), np.mean([b for _, b in ev], 0)
    return {"sigma_s": sigma_s, "drift_short_median": round(float(np.median(short)), 3),
            "drift_short_q_hi": round(float(np.percentile(short, e["q_hi"])), 3),
            "hazard_ratio": [round(float((a / b) / (c / d)), 3) if b > 0 and c > 0 and d > 0 else None
                             for a, b, c, d in zip(n, rk, sn, sr)]}


def pooled_r(pairs: list) -> float | None:
    xs = [unit_ranks(a) for a, b in pairs if len(a) >= 3]
    ys = [unit_ranks(b) for a, b in pairs if len(a) >= 3]
    if not xs:
        return None
    x, y = np.concatenate(xs), np.concatenate(ys)
    return round(float(np.corrcoef(x, y)[0, 1]), 3) if x.std() > 0 and y.std() > 0 else None


def quant(x, q=(25, 50, 75)) -> list | None:
    x = np.asarray([v for v in x if v is not None], float)
    return np.percentile(x, q).round(3).tolist() if len(x) else None


def episode_summary(recs: list[dict], src: int, e=EPISODE) -> dict:
    recs = [x for x in recs if len(x["st"]) >= 3]
    if not recs:
        return {"recordings": 0}
    big = [i for i, x in enumerate(recs) if len(x["st"]) >= e["min_bursts"]]
    lv_real = float(np.concatenate([lv_terms(x["st"]) for x in recs]).mean())
    lv_own = {i: float(lv_terms(recs[i]["st"]).mean()) for i in big}
    rng = np.random.default_rng([e["seed"], src])
    sur_pool, sur_own, sur_cv, sur_ev, sur_short, sur_lag = [], {i: [] for i in big}, [], [], [], []
    for _ in range(e["surrogates"]):
        sims = [drift_surrogate(x["st"], x["en"], x["dur_s"], rng, e)[0] for x in recs]
        terms = [lv_terms(s_) for s_ in sims]
        sur_pool.append(float(np.concatenate(terms).mean()))
        for i in big:
            sur_own[i].append(float(terms[i].mean()))
        g = np.concatenate([np.diff(s_) for s_ in sims])
        sur_cv.append(float(g.std() / g.mean()))
        sur_short.append(float((g < e["short_s"]).mean()))
        sur_lag.append(pooled_r([(np.diff(s_)[:-1], np.diff(s_)[1:]) for s_ in sims]))
        sur_ev.append(hazard([(s_, x["dur_s"]) for s_, x in zip(sims, recs)], e["hazard_edges_s"]))
    sur_pool = np.array(sur_pool)
    gaps = np.concatenate([np.diff(x["st"]) for x in recs])
    ev, risk = hazard([(x["st"], x["dur_s"]) for x in recs], e["hazard_edges_s"])
    sev = np.mean([a for a, _ in sur_ev], 0)
    srisk = np.mean([b for _, b in sur_ev], 0)
    edges = e["hazard_edges_s"]
    haz = [{"from": lo, "to": hi, "bursts": int(n), "risk_min": round(float(rk) / 60, 1),
            "per_min": round(float(n / rk * 60), 3) if rk > 0 else None,
            "drift_per_min": round(float(sn / sr * 60), 3) if sr > 0 else None,
            "ratio": round(float((n / rk) / (sn / sr)), 3) if rk > 0 and sr > 0 and sn > 0 else None}
           for lo, hi, n, rk, sn, sr in zip(edges[:-1], edges[1:], ev, risk, sev, srisk)]
    tab = [(spearman(sz, gb), spearman(sz, ga)) for sz, gb, ga, _ in (silences(recs[i]) for i in big)]
    tab = [(b, a) for b, a in tab if b is not None and a is not None]
    k = sum(b > a for b, a in tab)
    old = [(spearman(recs[i]["size"][1:-1], np.diff(recs[i]["st"])[:-1]), spearman(recs[i]["size"][1:-1], np.diff(recs[i]["st"])[1:]))
           for i in big]
    old = [(b, a) for b, a in old if b is not None and a is not None]
    inner = [silences(x) for x in recs]
    eps = [episodes_of(x, e["episode_gap_s"]) for x in recs]
    trend = [spearman(np.arange(len(p["sizes"])), p["sizes"]) for ep in eps for p in ep if p["n"] >= e["min_episode"]]
    trend = [v for v in trend if v is not None]
    own = [lv_own[i] > np.percentile(sur_own[i], e["q_hi"]) for i in big]
    short = float((gaps < e["short_s"]).mean())
    lag = pooled_r([(np.diff(x["st"])[:-1], np.diff(x["st"])[1:]) for x in recs])
    sur_lag = [v for v in sur_lag if v is not None]
    return {"recordings": len(recs), "recordings_scored": len(big), "bursts": int(sum(len(x["st"]) for x in recs)),
            "gaps": int(len(gaps)),
            "short_gaps": {"under_s": e["short_s"], "real": round(short, 3), "drift_median": round(float(np.median(sur_short)), 3),
                           "drift_q_hi": round(float(np.percentile(sur_short, e["q_hi"])), 3),
                           "beyond_drift": bool(short > np.percentile(sur_short, e["q_hi"]))},
            "lv": {"real": round(lv_real, 3), "drift_median": round(float(np.median(sur_pool)), 3),
                   "drift_q_hi": round(float(np.percentile(sur_pool, e["q_hi"])), 3),
                   "above_drift": bool(lv_real > np.percentile(sur_pool, e["q_hi"])),
                   "per_recording": quant(lv_own.values()), "recordings_above_drift": int(np.sum(own))},
            "consecutive_gaps_r": {"real": lag, "drift_median": round(float(np.median(sur_lag)), 3) if sur_lag else None,
                                   "drift_q": quant(sur_lag, (2.5, 97.5))},
            "cv": {"real": round(float(gaps.std() / gaps.mean()), 3), "drift_median": round(float(np.median(sur_cv)), 3)},
            "hazard": haz,
            "size_vs_gap": {"recordings": len(tab), "r_before": quant([b for b, _ in tab]),
                            "r_after": quant([a for _, a in tab]), "before_above_after": int(k),
                            "sign_p": None if not tab else round(sign_p(k, len(tab)), 4),
                            "pooled_r_before": pooled_r([(a, b) for a, b, _, _ in inner]),
                            "pooled_r_after": pooled_r([(a, c) for a, _, c, _ in inner]),
                            "pooled_r_duration_before": pooled_r([(d, b) for _, b, _, d in inner]),
                            "pooled_r_duration_after": pooled_r([(d, c) for _, _, c, d in inner]),
                            "start_to_start": {"r_before": quant([b for b, _ in old]), "r_after": quant([a for _, a in old]),
                                               "before_above_after": int(sum(b > a for b, a in old))}},
            "drift_checks": [drift_check(recs, src, sg, e) for sg in e["sigma_check_s"]],
            "episodes": {"gap_s": e["episode_gap_s"], "n": int(sum(len(ep) for ep in eps)),
                         "bursts_per_episode": quant([p["n"] for ep in eps for p in ep], (25, 50, 75, 90)),
                         "pooled_r_bursts_before": pooled_r([(np.array([p["n"] for p in ep], float),
                                                              np.array([p["before"] for p in ep])) for ep in eps if ep]),
                         "pooled_r_bursts_after": pooled_r([(np.array([p["n"] for p in ep], float),
                                                             np.array([p["after"] for p in ep])) for ep in eps if ep]),
                         "size_trend": {"episodes": len(trend), "r": quant(trend),
                                        "share_falling": round(float(np.mean(np.array(trend) < 0)), 3) if trend else None}}}


def episode_verdict(x: dict, e=EPISODE) -> dict:
    if not x.get("recordings"):
        return {}
    t = x["size_vs_gap"]
    fatigue = bool(t["recordings"] and t["r_before"][1] > 0 and t["before_above_after"] > t["recordings"] / 2
                   and t["sign_p"] < e["alpha"])
    return {"beyond_drift": x["short_gaps"]["beyond_drift"], "burst_tied_fatigue": fatigue}


def real_quiet() -> dict:
    return {k: [burst_record(*x) for x in v] for k, v in BR.real_stretches().items()}


def model_quiet(npz: list[Path], quiet_s: float) -> list[dict]:
    out = []
    for p in npz:
        z = np.load(p)
        for w in range(4):
            mq = (z["quiet_ch"] >= 8 * w) & (z["quiet_ch"] < 8 * w + 8)
            out.append(burst_record(z["quiet_t_ms"][mq], z["quiet_ch"][mq] - 8 * w, quiet_s))
    return out


def episodes_main(out: Path, npz: list[Path], quiet_s: float):
    recs = real_quiet() | {"model": model_quiet(npz, quiet_s)}
    res = {"episode": {k: (list(v) if isinstance(v, tuple) else v) for k, v in EPISODE.items()}}
    for i, (k, v) in enumerate(recs.items()):
        res[k] = episode_summary(v, i)
        res[k]["verdict"] = episode_verdict(res[k])
    res["data"] = ("fs369 (FinalSpark, confidential, research use with citation): the quiet half hours before the 3 whole-array sweeps and "
                   "the hour-309 session, 4 organoids each; TU Munich organoids recorded on FinalSpark's Neuroplatform, Zenodo "
                   "10.5281/zenodo.22755004 (CC-BY 4.0); the model's burst_rise run, 10 quiet minutes, seeds 0-1, 4 wells each")
    (out / "episodes.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: {"short_gaps": res[k].get("short_gaps"), "size_vs_gap": res[k].get("size_vs_gap"), "verdict": res[k].get("verdict")}
                      for k in recs}, indent=1, default=str), flush=True)


def screen_quiet(paths: list[Path]) -> dict:
    arms = {}
    for p in paths:
        r = json.loads(p.read_text())
        if r["name"] != "episodes":
            continue
        for w in r["wells"]:
            arms.setdefault(f"{w['part']}@{w['scale']}", []).append(episode_record(w, r["proto"]["quiet_s"]))
    return dict(sorted(arms.items()))


def silence_main(out: Path, npz: list[Path], quiet_s: float, s=SILENCE):
    real = real_quiet()
    res = {"silence": {k: (list(v) if isinstance(v, tuple) else v) for k, v in s.items()}}
    res["real"] = {k: silence_reading(v, i, s["merge_s"], s["edges_s"]) for i, (k, v) in enumerate(real.items())}
    res["real_checks"] = {str(m): {k: silence_reading(v, i, m, ed) for i, (k, v) in enumerate(real.items())} for m, ed in s["checks"]}
    res["model_1x"] = silence_reading(model_quiet(npz, quiet_s), 9, s["merge_s"], s["edges_s"])
    arms = screen_quiet(sorted((ROOT / "outputs/group_screen_episodes/jobs").glob("*.json")))
    res["model_screen"] = {a: silence_reading(v, 10 + i, s["merge_s"], s["edges_s"]) for i, (a, v) in enumerate(arms.items())}
    res["data"] = ("fs369 (FinalSpark, confidential, research use with citation): the quiet half hours before the 3 whole-array sweeps and "
                   "the hour-309 session, 4 organoids each; TU Munich organoids recorded on FinalSpark's Neuroplatform, Zenodo "
                   "10.5281/zenodo.22755004 (CC-BY 4.0); the model's burst_rise run (electrode detector) and the episode screen's "
                   "quiet bursts (group detector)")
    (out / "silence.json").write_text(json.dumps(res, indent=1, default=str))
    show = lambda x: {"verdict": x["verdict"], "ratio": [b["ratio"] for b in x.get("bins", [])],  # noqa: E731
                      "bursts": [b["bursts"] for b in x.get("bins", [])]}
    print(json.dumps({"real": {k: show(v) for k, v in res["real"].items()},
                      "real_checks": {m: {k: show(v) for k, v in c.items()} for m, c in res["real_checks"].items()},
                      "model_1x": show(res["model_1x"]), "model_screen": {a: show(v) for a, v in res["model_screen"].items()}},
                     indent=1), flush=True)


def heads(st: np.ndarray, en: np.ndarray, merge_s: float) -> np.ndarray:
    return np.flatnonzero(np.r_[True, st[1:] - en[:-1] >= merge_s]) if len(st) else np.zeros(0, int)


def group_bursts(t_ms, ch, dur_s: float, lab: np.ndarray, merge_s: float) -> dict:
    t_ms, ch, lab = np.asarray(t_ms, float), np.asarray(ch, int), np.asarray(lab, int)
    pieces = BR.onsets(t_ms, ch, dur_s)
    st = np.array([p[0] for p in pieces], float) / 1000.0
    en = np.array([p[1] for p in pieces], float) / 1000.0
    h = heads(st, en, merge_s)
    by_ch = [np.sort(t_ms[ch == c]) for c in range(len(lab))]
    groups = np.unique(lab[lab >= 0])
    on_all, dom, size = [], [], []
    for a, b in zip(h, np.r_[h[1:], len(st)].astype(int)):
        on: dict[int, float] = {}
        for p in pieces[a:b]:
            for c, x in p[2].items():
                on[c] = min(x, on.get(c, np.inf))
        s_ms, e_ms = st[a] * 1000.0, en[a:b].max() * 1000.0
        n = np.array([np.searchsorted(x, e_ms, "right") - np.searchsorted(x, s_ms) for x in by_ch], float)
        best = max(((n[lab == g].sum(), int(g)) for g in groups), default=(0.0, -1))
        on_all.append(on)
        dom.append(best[1] if best[0] > 0 else -1)
        size.append(n.sum())
    return {"st": st[h], "en": np.maximum.reduceat(en, h) if len(h) else en, "size": np.array(size, float),
            "dur_s": float(dur_s), "lab": lab, "on": on_all, "dom": np.array(dom, int)}


def group_trains(recs: list[dict], dominant: bool = False) -> list[dict]:
    out = []
    for r in recs:
        part = [{int(r["lab"][c]) for c in on if r["lab"][c] >= 0} for on in r["on"]]
        for g in np.unique(r["lab"][r["lab"] >= 0]):
            k = r["dom"] == g if dominant else np.array([int(g) in p for p in part], bool)
            out.append({"st": r["st"][k], "en": r["en"][k], "size": r["size"][k], "dur_s": r["dur_s"]})
    return out


def follow_hazard(recs: list[dict], edges) -> tuple:
    edges = np.asarray(edges, float)
    ev, risk = np.zeros((2, len(edges) - 1)), np.zeros(len(edges) - 1)
    for x in recs:
        st, en, dom = x["st"], x["en"], x["dom"]
        if len(st) == 0:
            continue
        spans = np.r_[st[1:] - en[:-1], x["dur_s"] - en[-1]]
        for i, g in enumerate(spans):
            risk += np.clip(np.minimum(edges[1:], g) - edges[:-1], 0.0, None)
            if i < len(st) - 1 and edges[0] <= g < edges[-1] and dom[i] >= 0 and dom[i + 1] >= 0:
                ev[int(dom[i + 1] != dom[i]), np.searchsorted(edges, g, "right") - 1] += 1
    return ev, risk


def follow_reading(recs: list[dict], src: int, merge_s: float, edges, gz=GROUPS, s=SILENCE, e=EPISODE,
                   keep: dict | None = None) -> dict:
    recs = [x for x in recs if len(x["st"]) >= 3 and len(np.unique(x["dom"][x["dom"] >= 0])) >= 2]
    if not recs:
        return {"recordings": 0}
    rng = np.random.default_rng([gz["seed"], src, len(edges)])
    ev, risk = follow_hazard(recs, edges)
    sev, srisk = [], []
    for _ in range(gz["shuffles"]):
        cp = []
        for x in recs:
            a, z, d = drift_surrogate(x["st"], x["en"], x["dur_s"], rng, e, labels=x["dom"])
            h = heads(a, z, merge_s)
            cp.append({"st": a[h], "en": np.maximum.reduceat(z, h), "dom": d[h], "dur_s": x["dur_s"]})
        n, rk = follow_hazard(cp, edges)
        keep_parts(keep, recs, cp, follow_hazard, edges)
        sev.append(n)
        srisk.append(rk)
    sev, srisk = np.array(sev), np.array(srisk)[:, None, :]
    with np.errstate(all="ignore"):
        base = sev.sum(0) / srisk.sum(0)
        each = np.divide(sev, srisk, out=np.full(sev.shape, np.nan), where=srisk > 0) / base
    band = np.nanpercentile(each, s["q"], axis=0)
    out = {"recordings": len(recs), "silences": int(sum(len(x["st"]) - 1 for x in recs))}
    for j, name in enumerate(("same", "other")):
        out[name] = [{"from": float(lo), "to": float(hi), "bursts": int(n),
                      "ratio": round(float(n / rk / b0), 3) if rk > 0 and b0 > 0 else None,
                      "drift_band": [round(float(v), 3) for v in bd]}
                     for lo, hi, n, rk, b0, bd in zip(edges[:-1], edges[1:], ev[j], risk, base[j], band[:, j].T)]
    return out


def group_verdict(within: dict, window: dict, gz=GROUPS, s=SILENCE) -> dict:
    late = [b["ratio"] for b in within.get("bins", []) if b["from"] >= gz["window_s"][1] and b["bursts"] >= s["min_events"]
            and b["ratio"] is not None]
    peak = max(late, default=None)
    is_within = within.get("verdict") == "delayed" and peak is not None and peak >= gz["within_peak"]
    other = window["other"][-1]["ratio"] if window.get("recordings") else None
    is_between = other is not None and other >= gz["between_min"]
    names = {(True, False): "within", (False, True): "between", (True, True): "both", (False, False): "neither"}
    return {"within_peak": peak, "other_late": other, "verdict": names[(is_within, is_between)]}


def coverage_reading(recs: list[dict], src: int, gz=GROUPS) -> dict:
    rng = np.random.default_rng([gz["seed"], 100 + src])
    cov, sizes, top, chance = [], [], [], []
    for r in recs:
        lab = r["lab"]
        for g in np.unique(lab[lab >= 0]):
            mem = np.flatnonzero(lab == g)
            leads, opts = [], []
            for k in np.flatnonzero(r["dom"] == g):
                on = r["on"][k]
                j = [int(c) for c in mem if int(c) in on]
                cov.append(len(j) / len(mem))
                sizes.append(len(mem))
                if len(j) >= 2:
                    leads.append(min(j, key=on.get))
                    opts.append(j)
            if len(leads) >= gz["min_bursts"]:
                top.append(np.bincount(leads, minlength=len(lab)).max() / len(leads))
                chance.append(float(np.mean([np.bincount([o[rng.integers(len(o))] for o in opts], minlength=len(lab)).max()
                                             / len(opts) for _ in range(gz["shuffles"])])))
    if not cov:
        return {"bursts": 0}
    mc, mt = float(np.median(cov)), (float(np.median(top)) if top else None)
    return {"bursts": len(cov), "coverage": quant(cov), "whole_share": round(float(np.mean(np.array(cov) == 1.0)), 3),
            "group_size": quant(sizes), "groups_scored": len(top), "top_leader": quant(top), "top_leader_chance": quant(chance),
            "coverage_reading": "partial" if mc <= gz["partial_max"] else "whole" if mc >= gz["whole_min"] else "most",
            "start_reading": None if mt is None else "fixed" if mt >= gz["fixed_min"] else "varied" if mt <= gz["varied_max"]
            else "mixed"}


def true_labels(pos: np.ndarray, group: np.ndarray, xy: np.ndarray, near_um: float) -> np.ndarray:
    lab = np.full(len(xy), -1)
    for k, p in enumerate(xy):
        g = group[np.hypot(*(pos - p).T) <= near_um]
        if len(g):
            lab[k] = int(np.bincount(g).argmax())
    return lab


def neuron_starts(rec: dict, tw: np.ndarray, iw: np.ndarray, pos: np.ndarray, members_of, rng, gz=GROUPS) -> dict:
    cover, pair, centre_d, rand, spread = [], [], [], [], []
    for g in np.unique(rec["dom"][rec["dom"] >= 0]):
        mem = members_of(int(g))
        c = pos[mem].mean(0)
        rad = float(np.sqrt(((pos[mem] - c) ** 2).sum(1).mean()))
        a, b = rng.integers(mem.sum(), size=(2, gz["pairs"]))
        rand.append(float(np.median(np.hypot(*(pos[mem][a] - pos[mem][b]).T))) / rad)
        starts = []
        for k in np.flatnonzero(rec["dom"] == g):
            s_ms, e_ms = rec["st"][k] * 1000.0, rec["en"][k] * 1000.0
            sel = (tw >= s_ms - gz["lead_ms"]) & (tw < e_ms) & mem[iw]
            tt, ii = tw[sel], iw[sel]
            cover.append(len(np.unique(ii[tt >= s_ms])) / mem.sum())
            edges = np.arange(s_ms - gz["lead_ms"], e_ms + gz["bin_ms"], gz["bin_ms"])
            h = np.histogram(tt, bins=edges)[0]
            if not len(h) or h.max() == 0:
                continue
            first = edges[np.flatnonzero(h[:h.argmax() + 1] >= gz["start_share"] * h.max())[0]]
            pick = (tt >= first) & (tt < first + 2 * gz["bin_ms"])
            p0 = pos[ii[pick]]
            starts.append(p0.mean(0))
            spread.append(float(np.sqrt(((p0 - p0.mean(0)) ** 2).sum(1).mean())) / rad)
        starts = np.array(starts)
        centre_d += (np.hypot(*(starts - c).T) / rad).tolist() if len(starts) else []
        iu = np.triu_indices(len(starts), 1)
        pair += (np.hypot(*(starts[iu[0]] - starts[iu[1]]).T) / rad).tolist() if len(starts) > 1 else []
    return {"cover": cover, "pair": pair, "centre": centre_d, "random_pair": rand, "spread": spread}


def model_groups(npz: list[Path], quiet_s: float, gz=GROUPS) -> dict:
    labelled, truth, thinned, starts, agree = [], [], {k: [] for k in gz["keeps"]}, [], 0
    for si, p in enumerate(npz):
        z, r = np.load(p), np.load(ROOT / "outputs/replay_page/rise/rec" / f"{p.stem}.npz")
        dt, n, t0 = float(r["dt_ms"]), int(r["n_per_well"]), float(r["quiet_t0_ms"])
        tn, nid = r["t_step"] * dt - t0, r["neuron"]
        keep = (tn >= 0) & (tn < quiet_s * 1000.0)
        tn, nid = tn[keep], nid[keep]
        for w in range(4):
            m = (z["quiet_ch"] >= 8 * w) & (z["quiet_ch"] < 8 * w + 8)
            tq, cq = z["quiet_t_ms"][m], z["quiet_ch"][m] - 8 * w
            pos, grp, exc = r["pos"][w * n:(w + 1) * n, :2], r["group"][w * n:(w + 1) * n], r["exc"][w * n:(w + 1) * n].astype(bool)
            tl = true_labels(pos, grp, r["xy"][8 * w:8 * w + 8], gz["near_um"])
            ql = S.quiet_labels(tq / 1000.0, cq, quiet_s)
            agree += int(all(len({int(a) for a in tl[ql == v]}) == 1 for v in np.unique(ql[ql >= 0])))
            labelled.append(group_bursts(tq, cq, quiet_s, ql, gz["merge_s"]))
            rec = group_bursts(tq, cq, quiet_s, tl, gz["merge_s"])
            truth.append(rec)
            for kp in gz["keeps"]:
                th = np.random.default_rng([gz["seed"], si, w, int(round(kp * 100))]).random(len(tq)) < kp
                thinned[kp].append(group_bursts(tq[th], cq[th], quiet_s, tl, gz["merge_s"]))
            mw = (nid // n) == w
            starts.append(neuron_starts(rec, tn[mw], nid[mw] - w * n, pos, lambda g: exc & (grp == g),  # noqa: B023
                                        np.random.default_rng([gz["seed"], si, w])))
    pool = {k: sum((x[k] for x in starts), []) for k in ("cover", "pair", "centre", "random_pair", "spread")}
    return {"organoids": len(truth), "quiet_labels_match_groups": agree,
            "follow": follow_reading(truth, 9, gz["merge_s"], gz["window_s"]),
            "within": silence_reading(group_trains(truth), 9, gz["merge_s"], gz["edges_s"]),
            "coverage_quiet_labels": coverage_reading(labelled, 9), "coverage": coverage_reading(truth, 10),
            "coverage_thinned": {str(k): coverage_reading(v, 11 + i) for i, (k, v) in enumerate(thinned.items())},
            "neurons": {"group_cells_firing": quant(pool["cover"]), "start_pair_over_radius": quant(pool["pair"]),
                        "random_pair_over_radius": quant(pool["random_pair"]), "start_from_centre_over_radius": quant(pool["centre"]),
                        "start_spikes_spread_over_radius": quant(pool["spread"]),
                        "bursts": len(pool["cover"])}}


def groups_main(out: Path, npz: list[Path], quiet_s: float, gz=GROUPS):
    real = BR.real_stretches()
    res = {"groups": {k: (list(v) if isinstance(v, tuple) else v) for k, v in gz.items()}}
    for i, (name, raw) in enumerate(real.items()):
        recs = [group_bursts(t, c, dur, S.quiet_labels(t / 1000.0, c, dur), gz["merge_s"]) for t, c, dur in raw]
        n_groups = [len(np.unique(r["lab"][r["lab"] >= 0])) for r in recs]
        within = silence_reading(group_trains(recs), i, gz["merge_s"], gz["edges_s"])
        window = follow_reading(recs, i, gz["merge_s"], gz["window_s"])
        res[name] = {"recordings": len(recs), "with_groups": int(sum(g >= 1 for g in n_groups)),
                     "two_or_more": int(sum(g >= 2 for g in n_groups)), "bursts": int(sum(len(r["st"]) for r in recs)),
                     "unassigned": int(sum((r["dom"] < 0).sum() for r in recs)), "within": within,
                     "follow": follow_reading(recs, i, gz["merge_s"], gz["edges_s"]), "follow_window": window,
                     "verdict": group_verdict(within, window), "coverage": coverage_reading(recs, i),
                     "within_window": silence_reading(group_trains(recs), i, gz["merge_s"], gz["window_s"]),
                     "checks": {"dominant_only": silence_reading(group_trains(recs, True), i, gz["merge_s"], gz["edges_s"]),
                                "merge_1s": silence_reading(group_trains([group_bursts(t, c, dur, r["lab"], 1.0) for (t, c, dur), r
                                                                          in zip(raw, recs)]), i, 1.0, SILENCE["checks"][1][1])}}
    res["model_1x"] = model_groups(npz, quiet_s, gz)
    res["data"] = ("fs369 (FinalSpark, confidential, research use with citation): the quiet half hours before the 3 whole-array sweeps and "
                   "the hour-309 session, 4 organoids each; TU Munich organoids recorded on FinalSpark's Neuroplatform, Zenodo "
                   "10.5281/zenodo.22755004 (CC-BY 4.0); the model's burst_rise run (seeds 0-1, 10 quiet minutes, electrode detector) "
                   "and its neuron recording from replay_page.py (checked spike for spike against it)")
    (out / "groups.json").write_text(json.dumps(res, indent=1, default=str))
    pick = lambda x: {k: x[k] for k in ("coverage", "whole_share", "top_leader", "top_leader_chance", "coverage_reading",  # noqa: E731
                                        "start_reading") if k in x}
    print(json.dumps({k: {"verdict": res[k]["verdict"], "within": [b["ratio"] for b in res[k]["within"].get("bins", [])],
                          "other": [b["ratio"] for b in res[k]["follow"].get("other", [])],
                          "same": [b["ratio"] for b in res[k]["follow"].get("same", [])], "coverage": pick(res[k]["coverage"])}
                      for k in real} | {"model": {"coverage": pick(res["model_1x"]["coverage"]), "neurons": res["model_1x"]["neurons"]}},
                     indent=1, default=str), flush=True)


def real_side(r=READY) -> dict:
    ev, orgs, sess = BR.fs369_data()
    rows, starts = [], []
    for kind, idx, tt, span, hour in sess:
        if span is None:
            continue
        q = np.array(S.charges(ev, idx))
        for tg, eg in orgs:
            tq, cq, dur_s = BR.quiet_of(tg, eg, span)
            quiet_b = np.array([s for s, _ in BR.ms_bursts(tq, cq, dur_s)])
            starts.append(quiet_b)
            if kind != "all8":
                continue
            pulse = (tt - tt[0]) / FD.MS
            lr = S.late_bursts((tg - tt[0]) / FD.MS, eg, pulse, (tq, cq, dur_s), S.IGNITE["window_ms"])
            if lr is None:
                continue
            hit = np.array(lr["late"]) >= lr["threshold"]
            w = (tg >= span[0]) & (tg <= tt[-1] + 10 * FD.S)
            t_all, c_all = (tg[w] - tt[0]) / FD.MS, eg[w]
            sb = np.array([s for s, _ in BR.ms_bursts(t_all - t_all.min(), c_all, float(np.ptp(t_all)) / 1000.0)]) + t_all.min()
            spont = outside_replies(sb, pulse, r["reply_ms"])
            rows.append({"q": q, "hit": hit, "since_s": since_last(pulse, hit, spont)})
    tum = [np.array([s for s, _ in BR.ms_bursts(t, e, dur)]) for t, e, dur in BR.tum_records()]
    return {"fs369": readiness(rows), "ibi_fs369": ibis(starts), "ibi_tum": ibis(tum)}


def model_side(npz: list[Path], quiet_s: float, pause_s: float, r=READY) -> dict:
    rows, starts = [], []
    for p in npz:
        z = np.load(p)
        st, q = z["stim_ms"], z["charges"]
        q0 = float(st[0]) - (quiet_s + pause_s) * 1000.0
        for w in range(4):
            mq = (z["quiet_ch"] >= 8 * w) & (z["quiet_ch"] < 8 * w + 8)
            tq, cq = z["quiet_t_ms"][mq], z["quiet_ch"][mq] - 8 * w
            ms = (z["sweep_ch"] >= 8 * w) & (z["sweep_ch"] < 8 * w + 8)
            ts, cs = z["sweep_t_ms"][ms], z["sweep_ch"][ms] - 8 * w
            starts.append(np.array([s for s, _ in BR.ms_bursts(tq, cq, quiet_s)]))
            lr = S.late_bursts(ts - st[0], cs, st - st[0], (tq, cq, quiet_s), S.IGNITE["window_ms"])
            if lr is None:
                continue
            hit = np.array(lr["late"]) >= lr["threshold"]
            t_all = np.r_[tq + q0, ts]
            c_all = np.r_[cq, cs]
            o = np.argsort(t_all, kind="stable")
            t_all, c_all = t_all[o], c_all[o]
            sb = np.array([s for s, _ in BR.ms_bursts(t_all - t_all[0], c_all, float(np.ptp(t_all)) / 1000.0)]) + t_all[0]
            spont = outside_replies(sb, st, r["reply_ms"])
            rows.append({"q": q, "hit": hit, "since_s": since_last(st, hit, spont)})
    return {"burst_rise_run": readiness(rows), "ibi": ibis(starts)}


def ignite_side(paths: list[Path]) -> dict:
    rows = []
    for p in paths:
        row = json.loads(p.read_text())
        q = np.array(row["proto"]["ignite"]["sweep"])
        for w in row["ignite"]["all8"]["wells"]:
            if w is not None:
                rows.append({"q": q, "hit": np.array(w["late"]) >= w["threshold"]})
    return readiness(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/burst_readiness")
    ap.add_argument("--episodes", action="store_true")
    ap.add_argument("--silence", action="store_true")
    ap.add_argument("--groups", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rz = BR.RUN
    sweep = [x for x in S.real_sweep(rz["per_charge"]) if x in BR.CHARGES]
    params = G.pretest_params(G.IGNITE_ARM, dict(D.candidates(False))[S.BASE])
    pz = {k: G.PROTO[k] for k in BR.PROTO_KEYS}
    key = lambda s_: job_key("rise", {"params": params, "seed": s_, "proto": pz, "run": rz, "sweep": sweep, "model": {}})  # noqa: E731
    npz = [ROOT / "outputs/burst_rise/jobs" / f"{key(s_)}.npz" for s_ in BR.SEEDS]
    missing = [str(p) for p in npz if not p.exists()]
    if missing:
        raise SystemExit(f"run burst_rise.py first: {missing}")
    if a.episodes:
        return episodes_main(out, npz, pz["quiet_s"])
    if a.silence:
        return silence_main(out, npz, pz["quiet_s"])
    if a.groups:
        return groups_main(out, npz, pz["quiet_s"])
    ignite = sorted((ROOT / "outputs/refit_grouped/jobs").glob(f"ignite_{G.IGNITE_ARM}_*.json"))
    real = real_side()
    model = model_side(npz, pz["quiet_s"], rz["pause_s"])
    res = {"ready": {k: (list(v) if isinstance(v, tuple) else v) for k, v in READY.items()}, "real": real, "model": model,
           "model_ignite_sweep": ignite_side(ignite), "ignite_rows": len(ignite),
           "data": "fs369 (FinalSpark, confidential, research use with citation): the 3 whole-array sweeps and the quiet half hours "
                   "before them and before the hour-309 session; TU Munich organoids recorded on FinalSpark's Neuroplatform, Zenodo "
                   "10.5281/zenodo.22755004 (CC-BY 4.0); the model's burst_rise run (seeds 0-1) and F-ignite's sweeps (seeds 0-3)"}
    (out / "readiness.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"real": real["fs369"].get("near_far"), "model": model["burst_rise_run"].get("near_far"),
                      "ibi": {k: v["quantiles_s"] for k, v in (("fs369", real["ibi_fs369"]), ("tum", real["ibi_tum"]),
                                                              ("model", model["ibi"]))}}, indent=1, default=str), flush=True)


if __name__ == "__main__":
    main()
