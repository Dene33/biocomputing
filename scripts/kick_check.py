from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import burst_rise as BR  # noqa: E402
import cluster_screen as C  # noqa: E402
import drift_organoid as D  # noqa: E402
import fit_organoid as F  # noqa: E402
import locality_screen as L  # noqa: E402
import structure_organoid as S  # noqa: E402
import twin_card as TC  # noqa: E402

ROOT = BR.ROOT
CLUSTERS = ROOT / "outputs/cluster_screen"
KICK = dict(match=1.25, cover=0.5, same=0.10, less=-0.15, readable=2, small_pc=(80, 160), early_bin=0)
TESTED = ("clump50", "clump80")
KINDS = ("all8", "single")
RULE = {
    "kick": "excitatory neurons a pulse fires directly (the axon reach rule at its charge): for a whole-organoid pulse all 8 "
            "electrodes of the organoid together, for a single pulse its one electrode",
    "cells": "whole-organoid pulses: one cell per organoid and charge (20 pulses); single pulses: one cell per organoid and "
             "electrode (10 pulses); set off as the card counts it (the 3 ms rule, a burst-sized reply in the window)",
    "match": "a clump cell is matched by the control cells of the same kind whose kick is within a factor 1.25 (zero only "
             "with zero); its expected set-off is their pooled share; gap = (set off - expected) over the matched pulses",
    "readable": "an arm and kind is read if at least half its pulses are matched",
    "answer": "kick if every read clump arm and kind has |gap| <= 0.10; clustering if every one has gap <= -0.15; not "
              "comparable if fewer than 2 are read; else mixed",
    "report": "kicks by charge and by electrode, set-off by kick, unmatched pulses below or above the control's kicks, the "
              "largest kick into one group as a check, the sub-group arm's gap, replies already high 14-50 ms after the pulse",
}


def jobs() -> list[tuple[str, tuple, Path]]:
    picks = json.loads((CLUSTERS / "pilot.json").read_text())["picks"]
    ctl = [j for j in L.setup(False, C.LOCALITY)[0] if j[0][0] == "control"]
    main = C.main_jobs(False, CLUSTERS, picks)
    return ([("control", j, C.LOCALITY / "jobs" / L.stem(j)) for j in ctl]
            + [(j[0][0], j, CLUSTERS / "jobs" / C.stem(j)) for j in main])


def kicks(dev, charges: list[int], single_pc: float) -> dict:
    c, m = dev.culture, dev.mea
    n, wells = c.cfg.n_neurons, c.cfg.wells
    exc = c.excitatory.reshape(wells, n).to(m.axon_dist3.device).bool()
    grp = c.group.reshape(wells, n).to(m.axon_dist3.device)
    groups = int(grp.max().item()) + 1

    def fired(q):
        return m.axon_fired(torch.full((m.n_channels,), q / F.MAX_PC, device=m.axon_dist3.device)) & exc[:, None, :]

    def by_group(f):
        return torch.stack([(f & (grp == g)).sum(-1) for g in range(groups)], -1).max(-1).values

    all8, top8 = {}, {}
    for q in charges:
        f = fired(q).any(1)
        all8[q], top8[q] = f.sum(-1).cpu().tolist(), by_group(f).cpu().tolist()
    f = fired(single_pc)
    return {"all8": all8, "all8_top_group": top8, "single": f.sum(-1).cpu().tolist(),
            "single_top_group": torch.stack([by_group(f[:, e]) for e in range(f.shape[1])], 1).cpu().tolist()}


def pulses(z, zs, quiet_s: float, w: int, k=KICK) -> dict:
    quiet = (*TC.organoid_spikes(z, "quiet", w, True), quiet_s)
    out = {}
    for kind, x, part, pre, win in (("all8", z, "sweep", "", S.IGNITE["window_ms"]),
                                    ("single", zs, "single", "single_", S.IGNITE["single_window_ms"])):
        r = S.late_bursts(*TC.organoid_spikes(x, part, w, True), x[f"{pre}stim_ms"], quiet, win)
        if r is None:
            out[kind] = None
            continue
        e = S.IGNITE["bins_ms"]
        span = e[k["early_bin"] + 1] - e[k["early_bin"]]
        early = np.array(r["bins"])[:, k["early_bin"]] >= r["threshold"] * span / r["span_ms"]
        out[kind] = {"hit": np.array(r["late"]) >= r["threshold"], "early": early, "q": np.asarray(x[f"{pre}charges"]).astype(int)}
    return out


def cells_of(kick: dict, p: dict, w: int, kind: str, top: bool = False) -> list[tuple]:
    if p[kind] is None:
        return []
    hit, early, q = p[kind]["hit"], p[kind]["early"], p[kind]["q"]
    if kind == "all8":
        kk = kick["all8_top_group" if top else "all8"]
        return [(kk[int(c)][w], int(hit[q == c].sum()), int((q == c).sum()), int(early[q == c].sum()), int(c)) for c in np.unique(q)]
    kk = kick["single_top_group" if top else "single"][w]
    e = np.arange(len(hit)) % 8
    return [(kk[x], int(hit[e == x].sum()), int((e == x).sum()), int(early[e == x].sum()), x) for x in range(8) if (e == x).any()]


def near(a: float, b: float, f: float) -> bool:
    return a == b if 0 in (a, b) else max(a / b, b / a) <= f


def matched(cells: list[tuple], ref: list[tuple], k=KICK) -> dict:
    h = n = e = below = above = hb = ha = 0.0
    lo, hi = min(r[0] for r in ref), max(r[0] for r in ref)
    for kick, hits, cnt, *_ in cells:
        m = [(rh, rn) for rk, rh, rn, *_ in ref if near(kick, rk, k["match"])]
        if m:
            h, n, e = h + hits, n + cnt, e + cnt * sum(a for a, _ in m) / sum(b for _, b in m)
        elif kick < lo:
            below, hb = below + cnt, hb + hits
        elif kick > hi:
            above, ha = above + cnt, ha + hits
    total = sum(c[2] for c in cells)
    return {"pulses": int(total), "coverage": round(n / total, 3) if total else 0.0,
            "set_off": round(h / n, 3) if n else None, "expected": round(e / n, 3) if n else None,
            "gap": round((h - e) / n, 3) if n else None,
            "below_control": [int(below), round(hb / below, 3) if below else None],
            "above_control": [int(above), round(ha / above, 3) if above else None]}


def answer(gaps: dict, k=KICK) -> dict:
    read = {a: g["gap"] for a, g in gaps.items() if g["coverage"] >= k["cover"] and g["gap"] is not None}
    if len(read) < k["readable"]:
        verdict = "not comparable"
    elif all(abs(g) <= k["same"] for g in read.values()):
        verdict = "kick"
    elif all(g <= k["less"] for g in read.values()):
        verdict = "clustering"
    else:
        verdict = "mixed"
    return {"answer": verdict, "read": read}


def by_kick(cells: list[tuple]) -> list[dict]:
    if not cells:
        return []
    edges = [0, 1] + [2 ** i for i in range(1, 12)]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        s = [c for c in cells if a <= c[0] < b]
        n = sum(c[2] for c in s)
        if n:
            out.append({"kick": [a, b], "pulses": n, "set_off": round(sum(c[1] for c in s) / n, 3),
                        "early": round(sum(c[3] for c in s) / n, 3)})
    return out


def share(cells: list[tuple], col: int, pick=lambda c: True) -> float | None:
    s = [c for c in cells if pick(c)]
    n = sum(c[2] for c in s)
    return round(sum(c[col] for c in s) / n, 3) if n else None


def collect(todo: list, quiet_s: float, iz: dict, sweep: list[int], pz: dict, rz: dict) -> dict:
    arms = {}
    for arm, job, p in todo:
        t = time.time()
        dev = D.build(job[0][1], job[0][2], job[0][6])
        lab = S.electrode_groups(dev)
        saved = json.loads(p.with_suffix(".json").read_text())["direct"]
        if S.direct_fired(dev, lab, pz["amp"]) != saved:
            raise SystemExit(f"GUARD FAIL: {p.stem} rebuilt network does not fire the neurons its run saved")
        kick = kicks(dev, sorted(set(sweep)), iz["single_pc"])
        del dev, lab
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        z, zs = np.load(p.with_suffix(".npz")), np.load(p.with_name(f"{p.name}.single.npz"))
        if len(zs["single_stim_ms"]) != iz["single_n"] or set(zs["single_charges"].tolist()) != {iz["single_pc"]}:
            raise SystemExit(f"GUARD FAIL: {p.stem} single pulses are not the protocol's")
        card = TC.run_pulses(z, zs, quiet_s, (rz["gap_ms"], iz["gap_ms"]), True)
        a = arms.setdefault(arm, {"runs": [], "cells": {k: [] for k in ("all8", "single", "all8_top", "single_top")},
                                  "kick_by_charge": {}, "kick_single": []})
        a["runs"].append(p.stem)
        for w in range(4):
            pw = pulses(z, zs, quiet_s, w)
            for kind in KINDS:
                cs = cells_of(kick, pw, w, kind)
                a["cells"][kind] += cs
                a["cells"][f"{kind}_top"] += cells_of(kick, pw, w, kind, top=True)
                mine = (share(cs, 1, lambda c: KICK["small_pc"][0] <= c[4] <= KICK["small_pc"][1]) if kind == "all8"
                        else share(cs, 1))
                theirs = card[w].get("small_all8" if kind == "all8" else "single")
                if (mine is None) != (theirs is None) or (mine is not None and abs(mine - round(theirs, 3)) > 1e-9):
                    raise SystemExit(f"GUARD FAIL: {p.stem} organoid {w} {kind}: {mine} against the card's {theirs}")
            for q in kick["all8"]:
                a["kick_by_charge"].setdefault(str(q), []).append(kick["all8"][q][w])
            a["kick_single"] += kick["single"][w]
        print(json.dumps({"arm": arm, "run": p.stem, "s": round(time.time() - t, 1)}), flush=True)
    return arms


def summary(arms: dict) -> dict:
    ctl = arms["control"]["cells"]
    gaps = {f"{a}/{k}": matched(arms[a]["cells"][k], ctl[k]) for a in TESTED if a in arms for k in KINDS}
    top = {f"{a}/{k}": matched(arms[a]["cells"][f"{k}_top"], ctl[f"{k}_top"]) for a in TESTED if a in arms for k in KINDS}
    small = lambda c: KICK["small_pc"][0] <= c[4] <= KICK["small_pc"][1]  # noqa: E731
    out = {"gaps": gaps, "reading": answer(gaps), "check_top_group": {"gaps": top, "reading": answer(top)},
           "sub_groups": {k: matched(arms["modules"]["cells"][k], ctl[k]) for k in KINDS} if "modules" in arms else None,
           "arms": {}}
    for a, v in arms.items():
        c8 = [c for c in v["cells"]["all8"] if small(c)]
        out["arms"][a] = {
            "runs": v["runs"],
            "kick_by_charge_median": {q: float(np.median(x)) for q, x in sorted(v["kick_by_charge"].items(), key=lambda x: int(x[0]))},
            "kick_single": {"min": int(min(v["kick_single"])), "median": float(np.median(v["kick_single"])),
                            "max": int(max(v["kick_single"])), "zero": int(sum(x == 0 for x in v["kick_single"])),
                            "electrodes": len(v["kick_single"])},
            "small_all8": {"set_off": share(c8, 1), "early": share(c8, 3), "kick_median": float(np.median([c[0] for c in c8]))},
            "all8": {"set_off": share(v["cells"]["all8"], 1), "early": share(v["cells"]["all8"], 3)},
            "single": {"set_off": share(v["cells"]["single"], 1), "early": share(v["cells"]["single"], 3)},
            "set_off_by_kick": {k: by_kick(v["cells"][k]) for k in KINDS},
        }
    if "modules" in arms:
        out["sub_groups_kicks_equal_control"] = arms["modules"]["kick_by_charge"] == arms["control"]["kick_by_charge"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/kick_check")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = Path(a.out) / "smoke" if a.smoke else Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pz, rz, iz, sweep, _ = L.protocol(False)
    quiet_s = float(pz["quiet_s"])
    todo = jobs()[:1] if a.smoke else jobs()
    print(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": a.smoke, "runs": len(todo)}), flush=True)
    arms = collect(todo, quiet_s, iz, sweep, pz, rz)
    res = {"question": "Do the clump arms go off less often than the control for the same direct kick, or is their lower "
                       "set-off only a smaller kick?", "rule": RULE, "thresholds": KICK} | (
        summary(arms) if not a.smoke else {"arms": {k: {"runs": v["runs"]} for k, v in arms.items()}})
    res["data"] = ("the model only: F-locality's control and F-clusters' arms (seeds 0-1, 8 organoids each), networks rebuilt "
                   "as run and checked against the neurons each run saved as fired; pulses scored as the card scores them")
    (out / "kick.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res.get(k) for k in ("reading", "check_top_group", "sub_groups_kicks_equal_control")}, indent=1, default=str), flush=True)


if __name__ == "__main__":
    main()
