from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import burst_rise as BR  # noqa: E402
import cluster_screen as C  # noqa: E402
import locality_screen as L  # noqa: E402
import public_data_targets as PDT  # noqa: E402
import structure_organoid as S  # noqa: E402
import twin_card as TC  # noqa: E402

ROOT = BR.ROOT
FOOT = dict(active_hz=0.1, edge_pct=0.30, covered_pct=0.40, p=0.01, shuffles=20000, seed=23, rings_um=(150.0, 260.0))
RINGS = ("centre", "middle", "end")
RULE = {
    "rings": "electrodes by distance from the centre of the 8: centre 100 um (2), middle 224 um (4), end 300 um (2)",
    "rank": "in each recording, each electrode's spike rate as a percentile among its 8 (0 lowest, 1 highest, ties shared); "
            "with no effect of position every ring averages 0.5",
    "test": "shuffle which electrode sits where, one shuffle per organoid applied to all its recordings, 20,000 times; p is the "
            "share of shuffles with the end electrodes at or below the observed mean",
    "answer": "edge if the end electrodes' mean percentile is at most 0.30 with p < 0.01 in both fs369 and TU Munich; covered "
              "if it is at least 0.40 in both; else mixed",
    "report": "each ring's mean percentile, share of electrodes above 0.1 Hz, median rate against the organoid's median "
              "electrode; recordings whose quietest electrode is an end one; the model's control as a check of the measure",
    "caveat": "TU Munich kept only recordings with at least 7 active electrodes; fs369's 16 stretches are its 4 organoids "
              "seen 4 times",
}


def ring_of(xy: np.ndarray, f=FOOT) -> np.ndarray:
    d = np.hypot(*(xy - xy.mean(0)).T)
    return np.digitize(d, f["rings_um"])


def percentiles(rates: np.ndarray) -> np.ndarray:
    order = np.argsort(np.argsort(rates, kind="stable"), kind="stable").astype(float)
    for v in np.unique(rates):
        m = rates == v
        order[m] = order[m].mean()
    return order / (len(rates) - 1)


def rates_of(t_ms: np.ndarray, ch: np.ndarray, dur_s: float, n: int = 8) -> np.ndarray:
    return np.bincount(np.asarray(ch, int), minlength=n)[:n] / dur_s


def summary(recs: list[tuple], ring: np.ndarray, f=FOOT) -> dict:
    pct = np.array([percentiles(r) for _, r in recs])
    rel = np.array([r / np.median(r) if np.median(r) > 0 else np.full(len(r), np.nan) for _, r in recs])
    act = np.array([r >= f["active_hz"] for _, r in recs])
    units = sorted({u for u, _ in recs})
    idx = np.array([units.index(u) for u, _ in recs])
    end = ring == 2
    obs = float(pct[:, end].mean())
    rng = np.random.default_rng(f["seed"])
    hits = 0
    for _ in range(f["shuffles"]):
        perm = np.array([rng.permutation(len(ring)) for _ in units])
        hits += pct[np.arange(len(recs))[:, None], perm[idx]][:, end].mean() <= obs + 1e-12
    quietest = [int(np.argmin(r)) for _, r in recs if np.ptp(r) > 0]
    return {"recordings": len(recs), "organoids": len(units),
            "rings": {RINGS[k]: {"electrodes": int((ring == k).sum()), "mean_percentile": round(float(pct[:, ring == k].mean()), 3),
                                 "active": round(float(act[:, ring == k].mean()), 3),
                                 "median_rate_vs_organoid": round(float(np.nanmedian(rel[:, ring == k])), 3)}
                      for k in range(len(RINGS))},
            "end_p": round(hits / f["shuffles"], 4),
            "quietest_is_end": [int(sum(end[q] for q in quietest)), len(quietest)]}


def answer(res: dict, f=FOOT) -> str:
    ends = [res[d]["rings"]["end"]["mean_percentile"] for d in ("fs369", "tum")]
    if all(e <= f["edge_pct"] for e in ends) and all(res[d]["end_p"] < f["p"] for d in ("fs369", "tum")):
        return "edge"
    if all(e >= f["covered_pct"] for e in ends):
        return "covered"
    return "mixed"


def real_recs() -> dict:
    st = BR.real_stretches()
    fs = [(f"fs369:{i % 4}", rates_of(*x)) for i, x in enumerate(st["fs369"])]
    names = [p.stem for p in sorted(PDT.fetch_tum(ROOT / "outputs/public_data/raw").glob("fs*-org*.mat"))]
    if len(names) != len(st["tum"]):
        raise SystemExit("GUARD FAIL: TU Munich files and records do not line up")
    for _, ch, _ in st["fs369"] + st["tum"]:
        if len(ch) and int(np.max(ch)) > 7:
            raise SystemExit("GUARD FAIL: a recording has an electrode index above 7")
    return {"fs369": fs, "tum": [(f"tum:{n}", rates_of(*x)) for n, x in zip(names, st["tum"])]}


def model_recs(quiet_s: float) -> list[tuple]:
    ctl = [j for j in L.setup(False, C.LOCALITY)[0] if j[0][0] == "control"]
    out = []
    for j in ctl:
        z = np.load(C.LOCALITY / "jobs" / f"{L.stem(j)}.npz")
        for w in range(4):
            t, ch = TC.organoid_spikes(z, "quiet", w, True)
            out.append((f"{L.stem(j)}:{w}", rates_of(t, ch, quiet_s)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/footprint_check")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    real_ring, model_ring = ring_of(S.FS_XY), ring_of(BR.model_xy())
    if sorted(np.bincount(real_ring).tolist()) != [2, 2, 4] or sorted(np.bincount(model_ring).tolist()) != [2, 2, 4]:
        raise SystemExit("GUARD FAIL: the rings are not 2 / 4 / 2 electrodes")
    pz = L.protocol(False)[0]
    recs = real_recs()
    res = {"question": "Do real organoids cover the two end electrodes (300 um from the centre of the 8) as well as the inner six, "
                       "or are the ends at the tissue's edge?", "rule": RULE, "thresholds": FOOT}
    res |= {d: summary(r, real_ring) for d, r in recs.items()}
    res["model_control"] = summary(model_recs(float(pz["quiet_s"])), model_ring)
    res["answer"] = answer(res)
    res["data"] = ("fs369 (FinalSpark, confidential, research use with citation): the quiet stretches before its sessions, 4 "
                   "organoids; TU Munich organoids recorded on FinalSpark's Neuroplatform, Zenodo 10.5281/zenodo.22755004 "
                   "(CC-BY 4.0), 45 recordings; the model: F-locality's control, 10 quiet minutes, the 3 ms rule; pooled "
                   "values only")
    (out / "footprint.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("fs369", "tum", "model_control", "answer")} | {"s": round(time.time() - t0, 1)}, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
