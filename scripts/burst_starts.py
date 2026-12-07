from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import burst_rise as BR  # noqa: E402
import public_data_targets as PDT  # noqa: E402

ROOT = BR.ROOT
MODEL = ROOT / "outputs/locality_screen"
START = dict(pre_ms=(-400.0, -100.0), base_ms=(-2300.0, -1300.0), clear_s=2.5, min_events=5, local_x=2.0, model_x=2.0,
             everywhere_x=1.25, gather_x=1.5)
KEYS = ("lead_pre", "lead_base", "other_pre", "other_base")


def starts(t_ms: np.ndarray, ch: np.ndarray, dur_s: float, st=START) -> dict:
    t_ms, ch = np.asarray(t_ms, float), np.asarray(ch, int)
    by_ch = {c: np.sort(t_ms[ch == c]) for c in range(8)}

    def n(c, a, b):
        return int(np.searchsorted(by_ch[c], b) - np.searchsorted(by_ch[c], a))

    big = BR.onsets(t_ms, ch, dur_s)
    every = [cs for _, _, cs in PDT.network_bursts(t_ms / 1000.0, ch, dur_s, 8, min_channels=1)[2]]
    small = [cs for cs in every if len(cs) < 3]
    (p0, p1), (b0, b1) = st["pre_ms"], st["base_ms"]
    scale = (p1 - p0) / (b1 - b0)
    sums, leads, clean, last = dict.fromkeys(KEYS, 0.0), [], 0, -np.inf
    for s, e, on in big:
        lead = min(on, key=on.get)
        a = on[lead]
        leads.append(lead)
        if a - last >= st["clear_s"] * 1000.0 and a + b0 >= 0.0:
            clean += 1
            sums["lead_pre"] += n(lead, a + p0, a + p1)
            sums["lead_base"] += n(lead, a + b0, a + b1) * scale
            for c in on:
                if c != lead:
                    sums["other_pre"] += n(c, a + p0, a + p1)
                    sums["other_base"] += n(c, a + b0, a + b1) * scale
        last = e
    inside = np.zeros(len(t_ms), bool)
    for s, e, _ in big:
        inside |= (t_ms >= s) & (t_ms <= e)
    out_spk = np.bincount(ch[~inside], minlength=8)[:8].astype(float)
    top = int(np.bincount(leads, minlength=8).argmax()) if leads else None
    member = np.bincount([c for cs in small for c in cs], minlength=8)[:8].astype(float)
    gather = (member[top] / member.sum()) / (out_spk[top] / out_spk.sum()) if top is not None and member.sum() and out_spk[top] else None
    return sums | {"bursts": len(big), "clean": clean, "small": len(small), "minutes": dur_s / 60.0, "gather": gather,
                   "top_leads": leads.count(top) / len(leads) if leads else None,
                   "sizes": np.bincount([len(cs) for cs in every], minlength=9)[1:9].tolist()}


def summary(rows: list[dict], st=START) -> dict:
    tot = {k: sum(r[k] for r in rows) for k in KEYS}
    lead_x = tot["lead_pre"] / tot["lead_base"] if tot["lead_base"] else None
    other_x = tot["other_pre"] / tot["other_base"] if tot["other_base"] else None
    ok = [r for r in rows if r["bursts"] >= st["min_events"]]
    med = lambda xs: round(float(np.median(xs)), 3) if xs else None  # noqa: E731
    return {"recordings": len(rows), "bursts": sum(r["bursts"] for r in rows), "clean_bursts": sum(r["clean"] for r in rows),
            "lead_x_baseline": None if lead_x is None else round(lead_x, 3), "other_x_baseline": None if other_x is None else round(other_x, 3),
            "locality": round(lead_x / other_x, 3) if lead_x and other_x else None,
            "small_per_burst": med([r["small"] / r["bursts"] for r in ok]),
            "small_per_min": med([r["small"] / r["minutes"] for r in rows]),
            "gather": med([r["gather"] for r in ok if r["gather"] is not None and r["small"] >= st["min_events"]]),
            "top_leads": med([r["top_leads"] for r in ok]),
            "per_min_by_electrodes": [round(sum(r["sizes"][k] for r in rows) / sum(r["minutes"] for r in rows), 3) for k in range(8)]}


def reading(res: dict, st=START) -> dict:
    m = res["model"]["locality"]
    out = {}
    for k in ("fs369", "tum"):
        r = res[k]["locality"]
        x = round(r / m, 2) if r and m else None
        out[k] = {"locality": r, "x_model": x, "site": bool(r and x and r >= st["local_x"] and x >= st["model_x"]),
                  "everywhere": bool(x is not None and x < st["everywhere_x"]),
                  "gather": bool(res[k]["gather"] and res[k]["gather"] >= st["gather_x"])}
    ans = ("starts at a site" if all(v["site"] for v in out.values()) else
           "starts everywhere" if all(v["everywhere"] for v in out.values()) else "mixed")
    return out | {"answer": ans, "small_events_gather_at_the_leader": all(v["gather"] for v in out.values())}


def arm_npz(arm: str) -> list[Path]:
    return [p for p in sorted((MODEL / "jobs").glob(f"{arm}_*.npz"))
            if not p.name.endswith(".single.npz") and json.loads(p.with_suffix(".json").read_text())["name"] == arm]


def model_rows(npz: list[Path], quiet_s: float) -> list[dict]:
    rows = []
    for p in npz:
        z = np.load(p)
        for w in range(4):
            m = (z["quiet_ch"] >= 8 * w) & (z["quiet_ch"] < 8 * w + 8)
            rows.append(starts(*BR.dead_time(z["quiet_t_ms"][m], z["quiet_ch"][m] - 8 * w), quiet_s))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/burst_starts")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lr = json.loads((MODEL / "locality.json").read_text())
    quiet_s, npz = float(lr["proto"]["quiet_s"]), arm_npz("control")
    real = {k: summary([starts(t, ch, dur) for t, ch, dur in v]) for k, v in BR.real_stretches().items()}
    res = {"rule": START, **real, "model": summary(model_rows(npz, quiet_s)), "model_runs": [p.stem for p in npz],
           "locality_arms": {a: summary(model_rows(arm_npz(a), quiet_s)) for a in lr["arms"] if a != "control"},
           "added_after_the_first_reading": "events per minute by the number of electrodes they reach (per_min_by_electrodes) "
                                            "and the locality arms",
           "data": "fs369 (FinalSpark, confidential, research use with citation): the quiet half hours before the 3 whole-array "
                   "sweeps and the hour-309 session; TU Munich organoids recorded on FinalSpark's Neuroplatform, Zenodo "
                   "10.5281/zenodo.22755004 (CC-BY 4.0); the model: F-locality's control, 10 quiet minutes, the 3 ms rule; "
                   "pooled values only"}
    res["reading"] = reading(res)
    (out / "starts.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("fs369", "tum", "model", "reading")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
