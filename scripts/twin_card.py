from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import burst_readiness as BRD  # noqa: E402
import burst_rise as BR  # noqa: E402
import group_screen as GS  # noqa: E402
import public_data_targets as PDT  # noqa: E402
import structure_organoid as S  # noqa: E402

ROOT = BR.ROOT
OUT = ROOT / "outputs/twin_card"
CARD = dict(window_s=600.0, min_bursts=5, q=(5.0, 50.0, 95.0), boots=2000, seed=43, short_s=10.5, small_pc=(80, 160),
            large_pc=(300, 450), small_kick=0.01, big_kicks=(0.04, 0.08), min_events=5, reply_pc=400,
            reply_bands=((150, 300), (700, 1500)), rested_ms=5000, widen=S.REAL_BAND, wires_min=S.GROUP_RULE["wires_min"] / 8)
FEATURES = (
    ("rate_hz", "organoid", "quiet", "must", "Electrode firing rate, median electrode (Hz)"),
    ("bursts_min", "organoid", "quiet", "must", "Bursts per minute"),
    ("burst_ms", "organoid", "quiet", "must", "Burst length, median (ms)"),
    ("ibi_cv", "organoid", "quiet", "second", "Irregularity of the gaps between bursts (CV)"),
    ("in_bursts", "organoid", "quiet", "second", "Share of spikes inside bursts"),
    ("rise_ms", "organoid", "quiet", "must", "Build-up from 10% to 90% of the peak (ms)"),
    ("join_ms", "organoid", "quiet", "must", "Electrodes join over (ms)"),
    ("burst_hz", "organoid", "quiet", "must", "Spikes per second at an electrode inside a burst"),
    ("within", "organoid", "quiet", "must", "Correlation within an electrode group"),
    ("between", "organoid", "quiet", "must", "Correlation between electrode groups"),
    ("short_gaps", "organoid", "quiet", "second", "Share of silences ending within 10.5 s"),
    ("local_share", "organoid", "quiet", "must", "Share of events that stay on one or two electrodes"),
    ("local1_min", "organoid", "quiet", "second", "Events on one electrode only, per minute"),
    ("local2_min", "organoid", "quiet", "second", "Events on two electrodes only, per minute"),
    ("dip", "organoid", "pooled", "second", "A group's own next burst 0.5-3.5 s later (x chance)"),
    ("return", "organoid", "pooled", "second", "A group's own next burst 3.5-10.5 s later (x chance)"),
    ("handoff", "organoid", "pooled", "second", "Another group's burst 0.5-3.5 s later (x chance)"),
    ("small_all8", "organoid", "pulse", "must", "Whole-organoid pulses of 80-160 pC that set it off"),
    ("large_all8", "organoid", "pulse", "must", "Whole-organoid pulses of 300-450 pC that set it off"),
    ("trend", "organoid", "pulse", "must", "Bigger pulses minus smaller pulses (share)"),
    ("single", "organoid", "pulse", "must", "Rested single-electrode pulses of 400 pC that set it off"),
    ("same_fast", "organoid", "reply", "must", "Same-group reply to a 400 pC pulse 150-300 ms after the last (spikes per pair)"),
    ("same_slow", "organoid", "reply", "must", "Same-group reply to a 400 pC pulse 700-1500 ms after the last (spikes per pair)"),
    ("other_fast", "organoid", "reply", "must", "Other-group reply to a 400 pC pulse 150-300 ms after the last (spikes per pair)"),
    ("other_slow", "organoid", "reply", "must", "Other-group reply to a 400 pC pulse 700-1500 ms after the last (spikes per pair)"),
    ("rest_ratio", "organoid", "reply", "must", "Same-group reply after a rest of 5 s or more over the reply within 300 ms"),
    ("wires", "organoid", "reply", "must", "Organoids whose best two-in two-out wire holds on held-out pulses (share)"),
    ("g_bursts_min", "group", "quiet", "screen", "One group: bursts per minute"),
    ("g_burst_ms", "group", "quiet", "screen", "One group: burst length, median (ms)"),
    ("g_dip", "group", "pooled", "screen", "One group: own next burst 0.5-3.5 s later (x chance)"),
    ("g_return", "group", "pooled", "screen", "One group: own next burst 3.5-10.5 s later (x chance)"),
    ("g_small", "group", "kick", "screen", "One group: 1% kicks that set it off (real: small pulses)"),
    ("g_trend", "group", "kick", "screen", "One group: 4-8% kicks minus 1% kicks (real: pulse trend)"),
)
RULE = dict(datasets=("fs369", "tum"), quiet_misses=1, pulse_misses=0, reply_misses=0, pulse_unit="organoid",
            others="reported; a row that moves from inside to outside is flagged", screens="choose what to try; passes count at organoid level")
PROMOTE = {"return": "must once every pulse and shape row passes"}
REAL = dict(dead_time="FinalSpark's detector: a spike within 3 ms of the last on its electrode kept about half the time",
            window="600 s windows, recordings of at least 600 s",
            pulses="fs369's sweep (80-450 pC, 20 per charge, 10 s apart) and rested 400 pC single pulses, F-ignite's reply rule",
            replies="fs369's mapping-session rule: 400 pC two-pulse single-electrode stimuli, spikes 14-60 ms after minus the 46 ms "
                    "before, groups from the quiet stretch, gaps 150-300 / 700-1500 ms, rested = 5 s or more since the group's last")
SOURCE = {"base": dict(REAL), "f_ignite": REAL | dict(dead_time="none: F-ignite kept no raw spikes to apply it to"),
          "stored_arms": REAL | dict(dead_time="none: measured while running, no raw spikes kept"),
          "screens": dict(dead_time="no electrodes: bursts of the neuron population", window="the whole quiet stretch",
                          pulses="kicks straight to randomly chosen cells")}
COMPARE = {"quiet": ("dead_time", "window"), "pooled": ("dead_time",), "pulse": ("dead_time", "pulses"), "kick": ("pulses",),
           "reply": ("dead_time", "replies")}
NOTES = ("fs369's whole-organoid pulse sweeps are days 1-9; the model is fitted to day 13, the day of the single pulses",
         "a model electrode hears every spike of ~30-37 neurons within 50 um, a FinalSpark electrode mostly faint cells near "
         "threshold (finding electrode-model): a difference in the model, not in how it is measured, so the 3 ms rule does not remove it")
NOT_SCORED = (("runaway", "Repeated pulses do not let one input take over (needs plasticity runs, F4)"),
              ("reply_shape", "Early reply (14-50 ms) growing with pulse size and activity holding 0.3-1 s after a set-off "
                              "(the group screens checked fixed marks; no real band on the card yet)"),
              ("learning", "Learning and computation with Asimov (not measurable on the data we hold)"))
STORED = (("structure_organoid", "F-structure tests"), ("refit_grouped", "F-excitation / pre-tests"))
SCREENS = (("group", "group_screen/group_screen.json", "F-group-screen"), ("slow", "group_screen_slow/slow_screen.json", "F-slow-screen"),
           ("episodes", "group_screen_episodes/episode_screen.json", "F-episode-screen"),
           ("adapt", "group_screen_adapt/adapt_screen.json", "F-adapt-silence"),
           ("combo", "group_screen_combo/combo_screen.json", "F-combo-silence"))
SWEPT = ("group", "slow")
IGNITE = ROOT / "outputs/refit_grouped/ignite.json"
BASE_RUN = ROOT / "outputs/locality_screen"


def med(x) -> float | None:
    x = [v for v in x if v is not None]
    return float(np.median(x)) if x else None


def measures(t_ms, ch, dur_s: float, dist: np.ndarray, c=CARD) -> dict:
    t_ms, ch = np.asarray(t_ms, float), np.asarray(ch, int)
    w = min(c["window_s"], dur_s)
    stats = []
    for k in range(max(1, int(dur_s // w))):
        m = (t_ms >= k * w * 1000.0) & (t_ms < (k + 1) * w * 1000.0)
        stats.append(PDT.spike_stats(t_ms[m] / 1000.0 - k * w, ch[m], w, 8))
    out = {a: med(s.get(b) for s in stats) for a, b in (("rate_hz", "rate_hz_median"), ("bursts_min", "burst_rate_per_min"),
                                                       ("burst_ms", "burst_duration_ms_median"), ("ibi_cv", "ibi_cv"),
                                                       ("in_bursts", "spikes_in_bursts"))}
    r = BR.rise(BR.cum_times(t_ms), BR.ms_bursts(t_ms, ch, dur_s))
    out["rise_ms"] = med(r["rise_10_90_ms"]) if r["n"] >= c["min_bursts"] else None
    sp = BR.spread(t_ms, ch, dur_s, dist)
    out["join_ms"] = med(sp["spans"]) if len(sp["spans"]) >= c["min_bursts"] else None
    out["burst_hz"] = BR.in_burst_hz([sp])
    st = S.structure(S.counts_of(t_ms / 1000.0, ch, dur_s), dist) or {}
    out["within"], out["between"] = st.get("within"), st.get("between")
    rec = BRD.merge_record(BRD.burst_record(t_ms, ch, dur_s), BRD.GROUPS["merge_s"])
    gaps = rec["st"][1:] - rec["en"][:-1]
    out["short_gaps"] = float(np.mean(gaps < c["short_s"])) if len(gaps) >= c["min_bursts"] else None
    return out | local_events(t_ms, ch, dur_s, c)


def local_events(t_ms, ch, dur_s: float, c=CARD) -> dict:
    t_ms, ch = np.asarray(t_ms, float), np.asarray(ch, int)
    w = min(c["window_s"], dur_s)
    rows = []
    for k in range(max(1, int(dur_s // w))):
        m = (t_ms >= k * w * 1000.0) & (t_ms < (k + 1) * w * 1000.0)
        sizes = [len(cs) for *_, cs in PDT.network_bursts(t_ms[m] / 1000.0 - k * w, ch[m], w, 8, min_channels=1)[2]]
        n1, n2 = sizes.count(1), sizes.count(2)
        rows.append({"local1_min": n1 / (w / 60.0), "local2_min": n2 / (w / 60.0),
                     "local_share": (n1 + n2) / len(sizes) if sizes else None})
    return {k: med(r[k] for r in rows) for k in ("local1_min", "local2_min", "local_share")}


def organoid_reply_rows(st: dict, lab: np.ndarray, c=CARD) -> dict | None:
    r = S.organoid_replies(st, lab, c["reply_bands"], c["reply_pc"], rest=True)
    if r is None:
        return None
    (f0, f1), (s0, s1) = c["reply_bands"]
    first, rested = r["rest"][f"{S.REST_BINS[0][0]}-{S.REST_BINS[0][1]}"]["same"], [
        v["same"] for (lo, _), v in zip(S.REST_BINS, r["rest"].values()) if lo >= c["rested_ms"]]
    wire = S.held_out_wires(*S.stim_rows(st, *S.REAL_GAP_MS, qc=c["reply_pc"]))
    return {"same_fast": r["same"][f"{f0}-{f1}"], "same_slow": r["same"][f"{s0}-{s1}"],
            "other_fast": r["cross"][f"{f0}-{f1}"], "other_slow": r["cross"][f"{s0}-{s1}"],
            "rest_ratio": rested[0] / first if first is not None and first > 0 and rested and rested[0] is not None else None,
            "wires": float(wire["keeps"]), "wire_own": wire["own"], "wire_cross": wire["cross"]}


UPPER_ONLY = ("other_fast", "other_slow")
MEAN_ROWS = ("wires",)


def in_band(x: float, b: dict) -> bool:
    return (b["p5"] is None or b["p5"] <= x) and x <= b["p95"]


def reply_band(x, c=CARD, upper_only: bool = False) -> dict | None:
    x = [v for v in x if v is not None]
    if not x:
        return None
    lo, hi = min(x), max(x)
    out = {"p5": None if upper_only else round(lo * c["widen"][0], 3), "median": round((lo + hi) / 2, 3),
           "p95": round(hi * c["widen"][1], 3), "n": len(x), "organoid_range_widened": list(c["widen"])}
    return out | ({"upper_only": True} if upper_only else {})


def real_replies(c=CARD) -> list[dict]:
    return [r for st, lab in S.real_organoids() if (r := organoid_reply_rows(st, lab, c)) is not None]


def model_replies(stims: list[tuple], quiet: tuple, c=CARD, tail_ms: float = 1000.0) -> dict | None:
    bounds = sorted((float(np.min(x[2])), float(np.max(x[2]))) for x in stims if len(x[2]))
    if any(b[0] - a[1] < 100.0 for a, b in zip(bounds, bounds[1:])):
        raise ValueError("overlapping stimulus segments")
    t, ch, st_ms, st_e, st_q = (np.concatenate([np.asarray(x[k], float) for x in stims]) for k in range(5))
    o = np.argsort(st_ms, kind="stable")
    by_ch = [np.sort(t[ch == r]) for r in range(8)]
    ok = np.ones(len(o), bool)
    table = S.stim_table(by_ch, st_ms[o], 1.0, st_e[o].astype(int), ok, st_q[o], tail=tail_ms)
    return organoid_reply_rows(table, S.quiet_labels(quiet[0] / 1000.0, quiet[1], quiet[2]), c)


def band(x, c=CARD) -> dict | None:
    x = [v for v in x if v is not None]
    if len(x) < 3:
        return None
    lo, mid, hi = np.percentile(x, c["q"])
    return {"p5": round(float(lo), 3), "median": round(float(mid), 3), "p95": round(float(hi), 3), "n": len(x)}


def boot_band(keep: dict, rng, j: int, other: bool = False, c=CARD) -> dict | None:
    ev, risk, cev, crisk = (np.asarray(keep[k], float) for k in ("ev", "risk", "cev", "crisk"))
    if other:
        ev, cev = ev[:, 1], cev[:, 1]
    idx = rng.integers(len(ev), size=(c["boots"], len(ev)))
    with np.errstate(all="ignore"):
        r = (ev[idx][..., j].sum(1) / risk[idx][..., j].sum(1)) / (cev[idx][..., j].sum(1) / crisk[idx][..., j].sum(1))
    r = r[np.isfinite(r)]
    if not len(r):
        return None
    lo, mid, hi = np.percentile(r, c["q"])
    return {"p5": round(float(lo), 3), "median": round(float(mid), 3), "p95": round(float(hi), 3), "n": len(ev)}


def ratio_of(b: dict, c=CARD) -> float | None:
    return b["ratio"] if b.get("ratio") is not None and b["bursts"] >= c["min_events"] else None


def pooled(recs: list[dict], src: int, keeps: dict | None = None) -> dict:
    gz = BRD.GROUPS
    kw, kf = ({}, {}) if keeps is None else (keeps.setdefault("within", {}), keeps.setdefault("follow", {}))
    w = BRD.silence_reading(BRD.group_trains(recs), src, gz["merge_s"], gz["window_s"], keep=kw if keeps is not None else None)
    f = BRD.follow_reading(recs, src, gz["merge_s"], gz["window_s"], keep=kf if keeps is not None else None)
    bins = w.get("bins") or [{}, {}]
    oth = f["other"][0] if f.get("recordings") else {}
    return {"dip": ratio_of(bins[0]) if bins[0] else None, "return": ratio_of(bins[1]) if bins[1] else None,
            "handoff": ratio_of(oth) if oth else None,
            "events": {"dip": bins[0].get("bursts", 0), "return": bins[1].get("bursts", 0), "handoff": oth.get("bursts", 0)}}


def group_quiet(recs: list[dict], c=CARD) -> tuple[list, list]:
    per_min, lengths = [], []
    for x in recs:
        dur = x["dur_s"]
        per_min.append(len(x["st"]) / dur * 60.0)
        if len(x["st"]) >= c["min_bursts"]:
            lengths.append(float(np.median(x["en"] - x["st"])) * 1000.0)
    return per_min, lengths


def real_pulses(c=CARD) -> dict:
    days, single = [], []
    for s in S.ignition_sessions():
        sel = s["sel"]
        q, gap = s["q"][sel], s["gap"][sel]
        for o in s["organoids"]:
            if o["r"] is None:
                continue
            hit = np.array(o["r"]["late"]) >= o["r"]["threshold"]
            if s["kind"] == "all8":
                a = hit[(q >= c["small_pc"][0]) & (q <= c["small_pc"][1])]
                b = hit[(q >= c["large_pc"][0]) & (q <= c["large_pc"][1])]
                if len(a) and len(b):
                    days.append({"small_all8": float(a.mean()), "large_all8": float(b.mean()), "trend": float(b.mean() - a.mean())})
            else:
                k = gap >= S.IGNITE["rested_ms"]
                single += [float(hit[k].mean())] if k.any() else []
    return {"days": days, "single": single}


def well_pulses(w8: dict | None, w1: dict | None, c=CARD) -> dict:
    out = {}
    if w8:
        cells = {int(q): v["rested"] for q, v in w8["by_charge"].items()}
        share = lambda lo, hi: (sum(v[0] for q, v in cells.items() if lo <= q <= hi)  # noqa: E731
                                / sum(v[1] for q, v in cells.items() if lo <= q <= hi))
        a, b = share(*c["small_pc"]), share(*c["large_pc"])
        out = {"small_all8": a, "large_all8": b, "trend": b - a}
    if w1:
        h = [v["rested"] for v in w1["by_charge"].values()]
        out["single"] = sum(x[0] for x in h) / sum(x[1] for x in h)
    return out


def model_pulses() -> list[dict]:
    seeds, rows = json.loads(IGNITE.read_text())["seeds"], []
    for f in sorted((IGNITE.parent / "jobs").glob("ignite_*.json")):
        r = json.loads(f.read_text())
        if r["seed"] in seeds:
            rows += [well_pulses(a, b) for a, b in zip(r["ignite"]["all8"]["wells"], r["ignite"]["single"]["wells"])]
    return [x for x in rows if x]


def single_band() -> dict:
    rd = json.loads(IGNITE.read_text())["reading"]["single"]
    hits, n, share = rd["real_all"]
    return {"p5": 0.0, "median": share, "p95": rd["real_upper95"], "n": n, "pooled_pulses": True} if hits == 0 else None


MUST_KINDS = ("quiet", "pulse", "reply")


def must_rows(kind: str) -> list[str]:
    return [f for f, lv, k, t, _ in FEATURES if lv == "organoid" and t == "must" and k == kind]


def verdict(cells: dict, r=RULE) -> dict:
    missed = {k: [f for f in must_rows(k) if cells.get(f, {}).get("in") is False] for k in MUST_KINDS}
    unread = [f for k in MUST_KINDS for f in must_rows(k) if "in" not in cells.get(f, {})]
    fits = all(len(missed[k]) <= r[f"{k}_misses"] for k in MUST_KINDS)
    return {"pass": fits and not unread, "passes_read_rows": fits,
            "inside": sum(cells.get(f, {}).get("in") is True for k in MUST_KINDS for f in must_rows(k)),
            "of": sum(len(must_rows(k)) for k in MUST_KINDS), "missed": missed, "unread": unread}


def real_check(groups: dict, bands: dict) -> dict:
    out = {}
    for name, rows in groups.items():
        kind = name.split("_")[0]
        fs = [f for f in must_rows(kind) if any(x.get(f) is not None for x in rows)]
        full = [x for x in rows if all(x.get(f) is not None for f in fs)]
        missed = [verdict({f: {"in": in_band(x[f], bands[f])} for f in fs})["missed"][kind] for x in full]
        out[name] = [sum(len(m) <= RULE[f"{kind}_misses"] for m in missed), len(full)]
    return out


def real_side(c=CARD) -> tuple[dict, dict, dict]:
    dist = S.pair_dist(S.FS_XY)
    per = {k: [] for k, *_ in FEATURES}
    pts, keeps, groups = {}, {}, {"g_bursts_min": [], "g_burst_ms": []}
    quiet_rows = []
    short = {}
    for i, (name, raw) in enumerate(BR.real_stretches().items()):
        rows = [measures(t, ch, dur, dist) for t, ch, dur in raw if dur >= c["window_s"]]
        short[name] = sum(dur < c["window_s"] for _, _, dur in raw)
        quiet_rows += rows
        recs = [BRD.group_bursts(t, ch, dur, S.quiet_labels(t / 1000.0, ch, dur), BRD.GROUPS["merge_s"]) for t, ch, dur in raw]
        k = {}
        pts[name] = {f: v for f, v in pooled(recs, i, k).items() if f != "events"} | {f: med(r[f] for r in rows) for f in rows[0]}
        for f in rows[0]:
            per[f] += [r[f] for r in rows]
        for part in ("within", "follow"):
            for key, v in k[part].items():
                keeps.setdefault(part, {}).setdefault(key, []).extend(list(v))
        pm, ln = group_quiet(BRD.group_trains(recs))
        groups["g_bursts_min"] += pm
        groups["g_burst_ms"] += ln
        pts[name] |= {"g_bursts_min": med(pm), "g_burst_ms": med(ln)}
    rp = real_pulses(c)
    rr = real_replies(c)
    pl = {f: [d[f] for d in rp["days"]] for f in ("small_all8", "large_all8", "trend")}
    rng = np.random.default_rng(c["seed"])
    bands = {f: band(per[f]) for f in per if per[f]} | {f: band(v) for f, v in groups.items()} | {f: band(v) for f, v in pl.items()}
    bands |= {"dip": boot_band(keeps["within"], rng, 0), "return": boot_band(keeps["within"], rng, 1),
              "handoff": boot_band(keeps["follow"], rng, 0, other=True)}
    bands["single"] = single_band()
    bands |= {"g_dip": bands["dip"], "g_return": bands["return"], "g_small": bands["small_all8"], "g_trend": bands["trend"]}
    bands |= {f: reply_band([r[f] for r in rr], upper_only=f in UPPER_ONLY) for f in must_rows("reply") if f != "wires"}
    bands["wires"] = {"p5": c["wires_min"], "median": med(r["wires"] for r in rr), "p95": 1.0, "n": len(rr),
                      "from": "the group screens' wires_min of 4 in 8 organoids"}
    pts["fs369"] |= {f: med(v) for f, v in pl.items()} | {"single": med(rp["single"])} | {f: med(r[f] for r in rr) for f in must_rows("reply")}
    check = real_check({"quiet": quiet_rows, "pulse_all8": rp["days"], "pulse_single": [{"single": v} for v in rp["single"]],
                        "reply": rr}, bands)
    return bands, pts, check | {"shorter_than_a_window_left_out": short}


def differs(tag: dict, kind: str) -> list[str]:
    return [f"{k}: {tag.get(k)} (real: {REAL[k]})" for k in COMPARE[kind] if tag.get(k) != REAL[k]]


def score(values: list[dict], bands: dict, tag: dict = REAL) -> dict:
    out = {}
    for f, _, kind, *_ in FEATURES:
        x = [v[f] for v in values if v.get(f) is not None]
        b = bands.get(f)
        if not x:
            continue
        m = float(np.mean(x) if f in MEAN_ROWS else np.median(x))
        cell = {"value": round(m, 3), "n": len(x)}
        diff = differs(tag, kind)
        if diff:
            cell["not_comparable"] = diff
        elif b:
            cell |= {"in": in_band(m, b), "inside": int(sum(in_band(v, b) for v in x))}
        out[f] = cell
    return out


def organoid_spikes(z, part: str, w: int, rule: bool) -> tuple:
    m = (z[f"{part}_ch"] >= 8 * w) & (z[f"{part}_ch"] < 8 * w + 8)
    t, ch = z[f"{part}_t_ms"][m], z[f"{part}_ch"][m] - 8 * w
    return BR.dead_time(t, ch) if rule else (t, ch)


def base_model(npz: list[Path], quiet_s: float, rule_on: bool = True) -> tuple[list[dict], list[dict], dict]:
    dist, rule, raw, recs = S.pair_dist(BR.model_xy()), [], [], []
    for p in npz:
        z = np.load(p)
        for w in range(4):
            raw.append(measures(*organoid_spikes(z, "quiet", w, False), quiet_s, dist))
            t, ch = organoid_spikes(z, "quiet", w, rule_on)
            rule.append(measures(t, ch, quiet_s, dist))
            recs.append(BRD.group_bursts(t, ch, quiet_s, S.quiet_labels(t / 1000.0, ch, quiet_s), BRD.GROUPS["merge_s"]))
    return rule, raw, pooled(recs, 9)


def run_pulses(z, zs, quiet_s: float, gaps: tuple, rule: bool) -> list[dict]:
    out = []
    for w in range(4):
        quiet = (*organoid_spikes(z, "quiet", w, rule), quiet_s)
        cells = [S.ignite_well(*organoid_spikes(x, part, w, rule), x[f"{pre}stim_ms"], x[f"{pre}charges"], np.full(len(x[f"{pre}stim_ms"]), gap),
                               quiet, win)
                 for x, part, pre, gap, win in ((z, "sweep", "", gaps[0], S.IGNITE["window_ms"]),
                                                (zs, "single", "single_", gaps[1], S.IGNITE["single_window_ms"]))]
        out.append(well_pulses(*cells))
    return out


def run_replies(z, zs, zr, quiet_s: float, rule: bool, tail_ms: float) -> list[dict]:
    out = []
    single_e = zs["single_e"] if "single_e" in zs else np.arange(len(zs["single_stim_ms"])) % 8
    for w in range(4):
        quiet = (*organoid_spikes(z, "quiet", w, rule), quiet_s)
        stims = [(*organoid_spikes(zs, "single", w, rule), zs["single_stim_ms"], single_e, zs["single_charges"])]
        if zr is not None:
            stims.append((*organoid_spikes(zr, "replay", w, rule), zr["replay_stim_ms"], zr["replay_e"], zr["replay_q"]))
        out.append(model_replies(stims, quiet, tail_ms=tail_ms) or {"wires": 0.0})
    return out


def model_card(npz: list[Path], singles: list[Path], quiet_s: float, gaps: tuple, bands: dict, replays: list[Path] | None = None,
               native: bool = False, tail_ms: float = 1000.0) -> dict:
    rule, raw, pool = base_model(npz, quiet_s, not native)
    pulses = {k: [x for p, q in zip(npz, singles) for x in run_pulses(np.load(p), np.load(q), quiet_s, gaps, k == "rule" and not native)
                  if x] for k in ("raw", "rule")}
    reps = [x for p, q, r in zip(npz, singles, replays) for x in run_replies(np.load(p), np.load(q), np.load(r), quiet_s, not native, tail_ms)
            if x] if replays else []
    cells = (score(rule, bands) | score(pulses["rule"], bands) | score(reps, bands)
             | score([{k: v for k, v in pool.items() if k != "events" and v is not None}], bands))
    quiet_rows = [f for f, lv, kind, *_ in FEATURES if lv == "organoid" and kind == "quiet"]
    pulse_rows = must_rows("pulse")
    return {"score": cells, "verdict": verdict(cells), "pooled_events": pool["events"],
            "raw_and_rule": {f: [med(r[f] for r in raw), med(r[f] for r in rule)] for f in quiet_rows}
                            | {f: [med(r.get(f) for r in pulses["raw"]), med(r.get(f) for r in pulses["rule"])] for f in pulse_rows}}


def pulse_check(npz: list[Path], quiet_s: float) -> dict:
    out = {}
    for name, rule in (("raw", False), ("rule", True)):
        hits = {}
        for p in npz:
            z = np.load(p)
            q, t0 = z["charges"], float(z["sweep_start_ms"])
            for w in range(4):
                ts, cs = organoid_spikes(z, "sweep", w, rule)
                r = S.late_bursts(ts - t0, cs, z["stim_ms"] - t0, (*organoid_spikes(z, "quiet", w, rule), quiet_s), S.IGNITE["window_ms"])
                if r is None:
                    continue
                hit = np.array(r["late"]) >= r["threshold"]
                for c in np.unique(q):
                    hits.setdefault(str(int(c)), []).append(float(hit[q == c].mean()))
        out[name] = {c: {"median_organoid": round(med(v), 3), "organoids": len(v)} for c, v in sorted(hits.items(), key=lambda x: int(x[0]))}
    return out


def stored_runs() -> dict:
    runs = {}
    for d, what in STORED:
        for f in sorted((ROOT / "outputs" / d / "jobs").glob("*.json")):
            r = json.loads(f.read_text())
            if not r.get("wells"):
                continue
            st = r.get("structure") or [{}] * len(r["wells"])
            rows = runs.setdefault(f"{d}:{r['name']}", {"source": what, "rows": []})["rows"]
            for w, s_ in zip(r["wells"], st):
                rows.append({"rate_hz": w.get("rate_hz_median"), "bursts_min": w.get("burst_rate_per_min"),
                             "burst_ms": w.get("burst_duration_ms_median"), "ibi_cv": w.get("ibi_cv"),
                             "in_bursts": w.get("spikes_in_bursts"), "within": (s_ or {}).get("within"),
                             "between": (s_ or {}).get("between")})
    return runs


def kick_cells(kr: dict, part: str, arm: str | None = None, c=CARD) -> dict:
    kr = {"arms": {a: v for a, v in kr["arms"].items() if arm in (None, a)}}
    small = GS.kick_share(kr, part, c["small_kick"])
    big = [GS.kick_share(kr, part, k) for k in c["big_kicks"]]
    if small is None or any(b is None for b in big):
        return {}
    return {"g_small": small[2], "g_trend": sum(b[0] for b in big) / sum(b[1] for b in big) - small[2]}


def screen_arm(x: dict) -> dict:
    b = x.get("window", {}).get("bins") or [{}, {}]
    return {"g_bursts_min": x.get("bursts_per_min"), "g_burst_ms": x.get("burst_ms"), "g_dip": ratio_of(b[0]) if b[0] else None,
            "g_return": ratio_of(b[1]) if b[1] else None}


def screen_runs() -> dict:
    out = {}
    for name, path, what in SCREENS:
        res = json.loads((ROOT / "outputs" / path).read_text())
        rd = res.get("reading", {})
        kr = rd.get("kicks") if name == "combo" else None if name == "adapt" else rd
        arms = rd.get("arms") if name in ("adapt", "combo") else None
        if name == "episodes":
            rows = [json.loads(f.read_text()) for f in sorted((ROOT / "outputs" / Path(path).parent / "jobs").glob("*.json"))]
            arms = GS.arm_readings([r for r in rows if r["name"] == name], res["proto"]["quiet_s"], BRD.GROUPS["merge_s"],
                                   BRD.GROUPS["window_s"])
        for part in res["parts"]:
            cell = screen_arm(arms[part]) if arms and part in arms else {}
            units = [a for a in kr["arms"] if a.split("@")[0] == part] if name in SWEPT else [None]
            for a in units:
                v = cell | (kick_cells(kr, part, a) if kr else {})
                if a:
                    v["spont_per_min_unmerged"] = med(kr["arms"][a].get("spont_per_min", []))
                out[f"{name}:{a or part}"] = {"source": what, "values": {k: x for k, x in v.items() if x is not None}}
    return out


def table(bands: dict, pts: dict, base: dict, stored: dict, screens: dict, events: dict, fig: dict) -> list[dict]:
    rows = []
    for f, level, kind, tier, label in FEATURES:
        b = bands.get(f)
        row = {"feature": f, "label": label, "level": level, "kind": kind, "tier": tier, "promote": PROMOTE.get(f), "real": b,
               "fs369": None if pts["fs369"].get(f) is None else round(pts["fs369"][f], 3),
               "tum": None if pts["tum"].get(f) is None else round(pts["tum"][f], 3)}
        if level == "organoid":
            row["base"] = base.get(f) or ({"value": None, "too_few_bursts": events[f]} if f in events else None)
            if f in fig:
                row["f_ignite"] = fig[f]
            arms = [v["score"][f]["value"] for v in stored.values() if f in v["score"]]
            row["past_arms"] = {"arms": len(arms), "median": round(float(np.median(arms)), 3),
                                "not_comparable": differs(SOURCE["stored_arms"], kind)} if arms else None
        else:
            cells = {k: v["values"].get(f) for k, v in screens.items() if v["values"].get(f) is not None}
            row["screens"] = {k: {"value": round(x, 3), "proxy_in": bool(b and b["p5"] <= x <= b["p95"])} for k, x in cells.items()}
            row["not_comparable"] = differs(SOURCE["screens"], kind)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bands, pts, check = real_side()
    lr = json.loads((BASE_RUN / "locality.json").read_text())
    npz = [p for p in sorted((BASE_RUN / "jobs").glob("control_*.npz")) if not p.name.endswith(".single.npz")]
    quiet_s = float(lr["proto"]["quiet_s"])
    bc = model_card(npz, [p.with_name(f"{p.stem}.single.npz") for p in npz], quiet_s, (lr["run"]["gap_ms"], lr["single"]["gap_ms"]), bands)
    base, events = bc["score"], bc["pooled_events"]
    fig = score(model_pulses(), bands, SOURCE["f_ignite"])
    stored = {k: v | {"score": score(v.pop("rows"), bands, SOURCE["stored_arms"])} for k, v in stored_runs().items()}
    checks = {"raw_and_rule": bc["raw_and_rule"], "pulses_raw_and_rule_by_charge": pulse_check(npz, quiet_s)}
    screens = screen_runs()
    rows = table(bands, pts, base, stored, screens, events, fig)
    res = {"card": {k: (list(v) if isinstance(v, tuple) else v) for k, v in CARD.items()},
           "rule": RULE | {"must": {k: must_rows(k) for k in ("quiet", "pulse")}, "promote": PROMOTE},
           "method": {"real": REAL, "sources": SOURCE, "compared": COMPARE, "notes": list(NOTES), "checks": checks},
           "real_passing": check, "features": rows,
           "not_scored": [{"feature": k, "why": v} for k, v in NOT_SCORED],
           "base_model": {"runs": [p.stem for p in npz], "source": "F-locality's control: quiet and pulses from one run, raw spikes kept",
                          "f_ignite_seeds": json.loads(IGNITE.read_text())["seeds"], "score": base, "verdict": verdict(base)},
           "stored_arms": {k: {"source": v["source"], "score": v["score"]} for k, v in stored.items()},
           "screens": screens,
           "data": "fs369 (FinalSpark, confidential, research use with citation): the quiet half hours before the 3 whole-array "
                   "sweeps and the hour-309 session, and its pulse sessions (F-ignite); TU Munich organoids recorded on FinalSpark's "
                   "Neuroplatform, Zenodo 10.5281/zenodo.22755004 (CC-BY 4.0); only pooled bands are kept, no per-organoid values"}
    (out / "card.json").write_text(json.dumps(res, indent=1, default=str))
    show = []
    for r in rows:
        b = r["real"]
        cell = r.get("base") or {}
        show.append(f"{r['feature']:13s} {r['tier']:6s} real {b and [b['p5'], b['median'], b['p95']]}  fs369 {r['fs369']} "
                    f"tum {r['tum']}  base {cell.get('value')} {'IN' if cell.get('in') else 'out' if 'in' in cell else ''}"
                    f"{' NOT COMPARABLE' if cell.get('not_comparable') else ''}  arms {(r.get('past_arms') or {}).get('median')}"
                    f"{'  f_ignite ' + str(r['f_ignite']['value']) if r.get('f_ignite') else ''}")
    print("\n".join(show), flush=True)
    print(f"real passing {check}\nbase {res['base_model']['verdict']}\nchecks {json.dumps(checks)}", flush=True)


if __name__ == "__main__":
    main()
