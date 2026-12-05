from __future__ import annotations

import argparse
import json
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
