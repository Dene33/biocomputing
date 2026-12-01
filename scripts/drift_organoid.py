from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import sys
import time
from itertools import permutations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import closed_loop_vestibular as clv  # noqa: E402
import fit_organoid as F  # noqa: E402

from biocompute.runguard import job_key  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIT = ROOT / "outputs/fit_organoid/fit.json"
REFIT = ROOT / "outputs/refit_organoid/refit.json"
MODELS = ("r059_04", "gen3_002", "gen3_014")
RULES = ("pair", "triplet", "reversed")
OFF = 0.4
SPACE = (
    ("rule", 0.0, 1.0, False),
    ("stdp_scale", 0.03, 1.0, True),
    ("multiplicative", 0.0, 1.0, False),
    ("bcm_tau_ms", 1e4, 6e5, True),
    ("scaling_eta", 1e-5, 1e-3, True),
    ("het_beta", 1e-5, 1e-1, True),
    ("ti_delta", 1e-5, 1e-3, True),
    ("ih_eta", 1e-5, 1e-3, True),
    ("istdp_eta", 1e-3, 1e-1, True),
    ("fast_a", 1e-3, 1e-1, True),
)
SWITCHED = ("bcm_tau_ms", "scaling_eta", "het_beta", "ti_delta", "ih_eta", "istdp_eta", "fast_a")
BASE = {"pair": dict(a_plus=0.01, a_minus=0.012, tau_plus_ms=20.0, tau_minus_ms=20.0),
        "triplet": dict(a_plus=6.5e-3, a_minus=7.1e-3, tau_plus_ms=16.8, tau_minus_ms=33.7, triplet_tau_ms=114.0),
        "reversed": dict(a_plus=0.0042, a_minus=0.0052, tau_plus_ms=33.7, tau_minus_ms=80.0, reversed=True)}
OFF_ARM = {"rule": "off"}
W_MAX_INH = 30.0
FLOOR_HZ = 0.1
STIM = dict(amp=1.0, pulse_gap_ms=10.0, slot_ms=500.0, map_stims=38, map_isi_ms=200.0)
PHASE = dict(warm_s=30.0, rest_s=600.0, task_s=600.0, long_task_s=3600.0, spont_s=1200.0, block_s=300.0,
             minute_s=60.0)
SMOKE_PHASE = dict(warm_s=1.0, rest_s=2.0, task_s=60.0, long_task_s=60.0, spont_s=20.0, block_s=5.0, minute_s=7.5)
SMOKE_STIM = dict(map_stims=3)
SMOKE_MODEL = dict(n_neurons=400, synapses_per_neuron=30, device="cpu")
WIN = dict(post=(14.0, 60.0), pre=(-46.0, 0.0))
RESP = dict(min_gain=0.1, se=3.0)
BAND = (2 / 3, 1.5)
BLOCK_MIN = 10
GATE = dict(moved_max=1, own_ratio=2.0, cross_max=1.0, keep_own=0.5, organoids_min=5, share_min=0.6)
T1 = dict(frac_ratio=2.0, abs_ratio=1.5, signed_max=0.3, site_ratio=2.0, p=0.05, floor=0.05, min_persisting=5)
CFP = dict(bin_ms=1.0, max_ms=1000.0, peak_ms=500.0, smooth=5, sd_k=4.0, min_triggers=20)
RUNAWAY = 10.0
RUNAWAY_LOSS = 100.0
STAGES = dict(screen=256, gens=3, per_gen=32, elite=8, sigmas=(0.12, 0.07, 0.04), confirm=3, seeds=(0, 1))
SMOKE = dict(screen=2, gens=1, per_gen=2, elite=1, sigmas=(0.1,), confirm=1, seeds=(0,))
BUDGET_H = 48.0


def arm_of(u) -> dict:
    out = {}
    for x, (name, lo, hi, log) in zip(np.asarray(u, float), SPACE, strict=True):
        if name == "rule":
            out[name] = RULES[min(int(x * len(RULES)), len(RULES) - 1)]
        elif name == "multiplicative":
            out[name] = bool(x >= 0.5)
        elif name in SWITCHED:
            y = (x - OFF) / (1.0 - OFF)
            out[name] = 0.0 if x < OFF else round(math.exp(math.log(lo) + y * (math.log(hi) - math.log(lo))), 8)
        else:
            v = math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo))) if log else lo + x * (hi - lo)
            out[name] = round(float(v), 6)
    if out["rule"] == "reversed":
        out["multiplicative"], out["bcm_tau_ms"] = False, 0.0
    else:
        out["fast_a"] = 0.0
    return out


def make_rules(arm: dict, culture, targets):
    from biocompute.culture.plasticity import (
        STDP,
        Chain,
        Heterosynaptic,
        IntrinsicHomeostasis,
        SynapticScaling,
        TransmitterInduced,
    )

    if arm["rule"] == "off":
        return None
    base = dict(BASE[arm["rule"]])
    k = arm["stdp_scale"] * (culture.cfg.w_exc / culture.cfg.w_max if arm["rule"] == "reversed" else 1.0)
    base["a_plus"], base["a_minus"] = base["a_plus"] * k, base["a_minus"] * k
    rules = [STDP(**base, multiplicative=arm["multiplicative"], bcm_tau_ms=arm["bcm_tau_ms"], fast_a=arm["fast_a"],
                  istdp_eta=arm["istdp_eta"], istdp_ie_only=bool(arm["istdp_eta"]),
                  w_max_inh=W_MAX_INH if arm["istdp_eta"] else None)]
    if arm["het_beta"]:
        rules.append(Heterosynaptic(beta=arm["het_beta"]))
    if arm["ti_delta"]:
        rules.append(TransmitterInduced(delta=arm["ti_delta"]))
    if arm["scaling_eta"]:
        rules.append(SynapticScaling(eta=arm["scaling_eta"]))
    if arm["ih_eta"]:
        rules.append(IntrinsicHomeostasis(eta=arm["ih_eta"]))
    for r in rules:
        if hasattr(r, "set_targets"):
            r.set_targets(culture, targets)
    return Chain(*rules)


def evoked(T: np.ndarray, CH: np.ndarray, times: np.ndarray, ch: int) -> np.ndarray:
    tc = T[CH == ch]
    post = np.searchsorted(tc, times + WIN["post"][1]) - np.searchsorted(tc, times + WIN["post"][0])
    pre = np.searchsorted(tc, times + WIN["pre"][1]) - np.searchsorted(tc, times + WIN["pre"][0])
    return (post - pre).astype(float)


def minute_gains(T, CH, times, ks, dec, t_start, minute_ms, minutes) -> np.ndarray:
    m = ((times - t_start) // minute_ms).astype(int)
    g = np.full((minutes, 2, 2), np.nan)
    for o in range(2):
        d = evoked(T, CH, times, dec[o])
        for k in range(2):
            for mi in range(minutes):
                sel = (ks == k) & (m == mi)
                if sel.any():
                    g[mi, o, k] = d[sel].mean()
    return g


def map_gains(T, CH, times, src, chans) -> tuple[np.ndarray, np.ndarray]:
    G, SE = np.zeros((8, 8)), np.zeros((8, 8))
    for r in range(8):
        d = evoked(T, CH, times, chans[r])
        for s_ in range(8):
            x = d[src == s_]
            G[s_, r] = x.mean()
            SE[s_, r] = x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else math.inf
    return G, SE


def choose_quad(G: np.ndarray, SE: np.ndarray, g=GATE) -> dict | None:
    resp = (G >= RESP["min_gain"]) & (G > RESP["se"] * SE)
    np.fill_diagonal(resp, False)
    best, score = None, -math.inf
    for i1, i2 in permutations(range(8), 2):
        rest = [x for x in range(8) if x not in (i1, i2)]
        for o1, o2 in permutations(rest, 2):
            if not (resp[i1, o1] and resp[i2, o2]):
                continue
            own, cross = (G[i1, o1], G[i2, o2]), (abs(G[i2, o1]), abs(G[i1, o2]))
            if min(own) < g["own_ratio"] * max(cross) or max(cross) > g["cross_max"]:
                continue
            sc = min(own) - max(cross)
            if sc > score:
                best, score = {"enc": [i1, i2], "dec": [o1, o2], "own": [round(float(x), 3) for x in own],
                               "cross": [round(float(x), 3) for x in cross]}, sc
    return best


def block_rates(a: dict) -> np.ndarray:
    r = np.asarray(a["rate_ratio_60s"], float)
    return np.array([b.mean() for b in np.array_split(r, max(1, len(r) // BLOCK_MIN))])


def in_band_mask(rates: np.ndarray) -> np.ndarray:
    return (rates >= BAND[0]) & (rates <= BAND[1])


def organoid_reading(a: dict, o: dict, g=GATE) -> dict:
    rates, blocks = np.asarray(a["rate_ratio_60s"], float), block_rates(a)
    ga, go = np.asarray(a["gain_60s"], float), np.asarray(o["gain_60s"], float)
    last_a, last_o = ga[-3:].mean(0), go[-3:].mean(0)
    se = np.sqrt(np.nanstd(ga[1:], 0, ddof=1) ** 2 / 3 + np.nanstd(go[1:], 0, ddof=1) ** 2 / 3)
    moved = int((np.abs(last_a - last_o) > 2 * se).sum())
    own, cross = np.diag(last_a), np.array([last_a[0, 1], last_a[1, 0]])
    in_band = bool(in_band_mask(blocks).all()) and not a.get("runaway")
    separate = bool(all(own[k] >= g["own_ratio"] * abs(cross[k]) and abs(cross[k]) <= g["cross_max"] for k in (0, 1)))
    kept = bool(all(own[k] >= g["keep_own"] * np.diag(last_o)[k] for k in (0, 1)))
    return {"in_band": in_band, "blocks": np.round(blocks, 3).tolist(), "minutes_in_band": int(in_band_mask(rates).sum()),
            "moved": moved, "separate": separate, "kept": kept,
            "pass": in_band and moved <= g["moved_max"] and separate and kept,
            "own_end": np.round(own, 3).tolist(), "cross_end": np.round(cross, 3).tolist()}


def eligible(off_org: dict, quad: dict | None) -> bool:
    if quad is None or off_org is None or off_org.get("runaway"):
        return False
    r = organoid_reading(off_org, off_org)
    return r["in_band"] and r["separate"]


def organoid_loss(a: dict, o: dict, g=GATE) -> float:
    rates = np.clip(block_rates(a), 1e-3, None)
    calm = np.maximum(0.0, np.log(rates / BAND[1])) ** 2 + np.maximum(0.0, np.log(BAND[0] / rates)) ** 2
    ga, go = np.asarray(a["gain_60s"], float), np.asarray(o["gain_60s"], float)
    last_a, last_o = ga[-3:].mean(0), go[-3:].mean(0)
    se = np.sqrt(np.nanstd(ga[1:], 0, ddof=1) ** 2 / 3 + np.nanstd(go[1:], 0, ddof=1) ** 2 / 3) + 1e-6
    move = np.maximum(0.0, np.abs(last_a - last_o) / se - 2.0) ** 2
    own, cross = np.diag(last_a), np.abs(np.array([last_a[0, 1], last_a[1, 0]]))
    take = np.maximum(0.0, g["own_ratio"] * cross - own) ** 2 + np.maximum(0.0, cross - g["cross_max"]) ** 2
    keep = np.maximum(0.0, np.log(g["keep_own"] * np.maximum(np.diag(last_o), 1e-3) / np.maximum(own, 1e-3))) ** 2
    return float(calm.mean() + move.mean() + take.sum() + keep.sum())


def arm_summary(rows: dict, offs: dict, maps: dict, g=GATE) -> dict:
    per, losses, n_ok, n_el = {}, [], 0, 0
    for seed, row in rows.items():
        if row is None:
            return {"tested": False}
        for w in range(4):
            q, o = maps[seed]["quads"][w], offs[seed]["organoids"][w]
            if not eligible(o, q):
                continue
            n_el += 1
            if row.get("runaway"):
                per[f"{seed}:{w}"] = {"pass": False, "runaway": True}
                losses.append(RUNAWAY_LOSS)
                continue
            r = organoid_reading(row["organoids"][w], o, g)
            per[f"{seed}:{w}"] = r
            n_ok += r["pass"]
            losses.append(organoid_loss(row["organoids"][w], o, g))
    loss = float(np.mean(losses)) if losses else math.inf
    passed = n_el > 0 and n_ok >= g["organoids_min"] and n_ok / n_el >= g["share_min"]
    return {"tested": True, "eligible": n_el, "passing": n_ok, "pass": bool(passed), "loss": round(loss, 4),
            "organoids": per}


def t3_ratio(org: dict) -> float | None:
    g = np.asarray(org.get("gain_60s", []), float)
    if g.ndim != 3 or len(g) < 3:
        return None
    first, rest = np.diag(g[0]), np.nanmean(np.stack([np.diag(x) for x in g[1:]]), 0)
    ok = rest > 0
    return round(float(np.mean(first[ok] / rest[ok])), 3) if ok.any() else None


def t3_report(rows: dict, offs: dict, maps: dict) -> float | None:
    v = [t3_ratio(rows[s_]["organoids"][w]) for s_ in rows for w in range(4)
         if rows[s_] is not None and not rows[s_].get("runaway")
         and eligible(offs[s_]["organoids"][w], maps[s_]["quads"][w])]
    v = [x for x in v if x is not None]
    return round(float(np.median(v)), 3) if v else None


def cfp_strength(t_i: np.ndarray, t_j: np.ndarray, c=CFP) -> tuple[float, bool]:
    if len(t_i) < c["min_triggers"]:
        return 0.0, False
    lo = np.searchsorted(t_j, t_i, side="right")
    hi = np.searchsorted(t_j, t_i + c["max_ms"], side="right")
    lags = np.concatenate([t_j[a:b] - t for a, b, t in zip(lo, hi, t_i)]) if len(t_i) else np.zeros(0)
    nb = int(c["max_ms"] / c["bin_ms"])
    h = np.histogram(lags, bins=nb, range=(0.0, c["max_ms"]))[0] / len(t_i)
    sm = np.convolve(h, np.ones(c["smooth"]) / c["smooth"], mode="same")
    k = int(c["peak_ms"] / c["bin_ms"])
    base, sd = sm[k:].mean(), sm[k:].std()
    m = float(sm[:k].max() - base)
    return m, bool(m > c["sd_k"] * sd and m > 0)


def block_strengths(T, CH, chans, t0, t1) -> tuple[np.ndarray, np.ndarray]:
    sp = [T[(CH == ch) & (T >= t0) & (T < t1)] for ch in chans]
    M, P = np.zeros(56), np.zeros(56, bool)
    for n, (i, j) in enumerate(permutations(range(8), 2)):
        M[n], P[n] = cfp_strength(sp[i], sp[j])
    return M, P


def connectivity_change(M: np.ndarray, P: np.ndarray, site: np.ndarray, t=T1) -> dict | None:
    from scipy import stats

    persist = P.all(0)
    if persist.sum() < t["min_persisting"]:
        return None
    nb = M.shape[0] // 2
    before, after = M[:nb][:, persist], M[nb:][:, persist]
    p = stats.ttest_ind(before, after, axis=0).pvalue
    changed = p < t["p"]
    rel = after.mean(0) / np.maximum(before.mean(0), 1e-9) - 1.0
    s = site[persist]
    frac_site = changed[s].mean() if s.any() else np.nan
    frac_rest = changed[~s].mean() if (~s).any() else np.nan
    return {"persisting": int(persist.sum()), "frac_changed": float(changed.mean()), "abs_change": float(np.abs(rel).mean()),
            "signed_change": float(rel.mean()), "frac_site": float(frac_site), "frac_rest": float(frac_rest)}


def t1_reading(stim: list[dict], unstim: list[dict], t=T1) -> dict:
    s = [x for x in stim if x is not None]
    u = [x for x in unstim if x is not None]
    if not s or not u:
        return {"tested": False, "pass": False}
    mean = lambda rows, k: float(np.nanmean([r[k] for r in rows]))  # noqa: E731
    fr = mean(s, "frac_changed") / max(mean(u, "frac_changed"), t["floor"])
    ar = mean(s, "abs_change") / max(mean(u, "abs_change"), t["floor"])
    signed = mean(s, "signed_change")
    site_vals = [r["frac_site"] for r in s if math.isfinite(r["frac_site"])]
    site = float(np.mean(site_vals)) / max(mean(s, "frac_rest"), t["floor"]) if site_vals else math.nan
    site_ok = not math.isfinite(site) or site <= t["site_ratio"]
    ok = fr <= t["frac_ratio"] and ar <= t["abs_ratio"] and abs(signed) <= t["signed_max"] and site_ok
    return {"tested": True, "pass": bool(ok), "frac_ratio": round(fr, 3), "abs_ratio": round(ar, 3),
            "signed_change": round(signed, 3), "site_ratio": None if not math.isfinite(site) else round(site, 3),
            "organoids": [len(s), len(u)]}


def stem_of(job) -> str:
    kind, name, seed, arm, params, ph, st, model, _ = job
    return job_key(f"{kind}_{name}_s{seed}", {"arm": arm, "params": params, "phase": ph, "stim": st, "model": model})


def path_of(out: Path, job) -> Path:
    return out / ("maps" if job[0] == "map" else "jobs") / f"{stem_of(job)}.json"


def rest_path(out: Path, job) -> Path:
    return path_of(out, job).with_suffix(".rest.npy")


def build(params: dict, seed: int, model: dict):
    from biocompute.culture.network import make_config
    from biocompute.device import SimulatedBiocomputer
    from biocompute.mea.electrodes import make_mea_config

    culture, mea = F.configs_of(params)
    return SimulatedBiocomputer(make_config("fs_organoid", seed=seed, **(culture | model)),
                                make_mea_config("fs8", seed=seed, **mea))


def run_steps(dev, ms_total, step_ms, g, stem, label, T, CH, stim=None, pulses=None):
    c = dev.culture
    n = int(round(ms_total / step_ms))
    for i in range(n):
        if clv.stop_requested():
            raise clv.Stopped(f"{stem} in {label} at {i}/{n} (redone on resume)")
        t0 = float(c.t_ms)
        if stim is not None:
            chans, times, amps, k = stim(i)
            dev.stimulate(chans, times, amps)
            pulses.append((t0, k))
        b = dev.step(step_ms)
        T.append(t0 + b.times_ms)
        CH.append(b.channels.astype(np.int16))
        if g.due():
            import torch

            g.check(bool(torch.isfinite(c.v).all() and torch.isfinite(c.w).all()), "culture state has NaN/Inf")
            g.check(float(c.w.min()) >= 0.0, "negative weight")
            g.beat(i, n, phase=label)


def drift_job(job):
    import torch

    from biocompute.runguard import Guard

    kind, name, seed, arm, params, ph, st, model, out = job
    stem = stem_of(job)
    if clv.stop_requested():
        raise clv.Stopped(f"{stem} before start")
    t_wall = time.time()
    g = Guard(f"{kind}_{name}_s{seed}", out)
    dev = build(params, seed, model)
    c = dev.culture
    T, CH = [], []
    run_steps(dev, ph["warm_s"] * 1000, 100.0, g, stem, "warm", [], [])
    row = {"kind": kind, "name": name, "key": stem, "seed": seed, "arm": arm}
    if kind == "map":
        counts, det = np.zeros(c.n), np.zeros(dev.n_channels)
        n_rest = int(round(ph["rest_s"] * 10))
        for i in range(n_rest):
            if clv.stop_requested():
                raise clv.Stopped(f"{stem} in rest at {i}/{n_rest} (redone on resume)")
            b = dev.step(100.0)
            det += np.bincount(b.channels, minlength=dev.n_channels)
            counts += dev.oracle_counts
            if g.due():
                g.check(bool(torch.isfinite(c.v).all()), "culture state has NaN/Inf")
                g.beat(i, n_rest, phase="rest")
        rest_hz = det / ph["rest_s"]
        row["rest_hz_per_organoid"] = [float(rest_hz[8 * w:8 * w + 8].mean()) for w in range(4)]
        rest_path(out, job).parent.mkdir(parents=True, exist_ok=True)
        np.save(rest_path(out, job), counts / ph["rest_s"])
        pulses = []

        def stim(i):
            e = (i // st["map_stims"]) % 8
            chans = np.array([8 * w + e for w in range(4)] * 2)
            return chans, np.array([0.0] * 4 + [st["pulse_gap_ms"]] * 4), np.full(8, st["amp"]), e

        run_steps(dev, 8 * st["map_stims"] * st["map_isi_ms"], st["map_isi_ms"], g, stem, "map", T, CH, stim, pulses)
        TT, CC = np.concatenate(T), np.concatenate(CH).astype(int)
        times, src = np.array([p[0] for p in pulses]), np.array([p[1] for p in pulses])
        row["quads"], row["maps"] = [], []
        for w in range(4):
            G, SE = map_gains(TT, CC, times, src, [8 * w + r for r in range(8)])
            row["quads"].append(choose_quad(G, SE))
            row["maps"].append(np.round(G, 3).tolist())
    else:
        mj = ("map", "map", seed, OFF_ARM, params, ph, st, model, out)
        mp = json.loads(path_of(out, mj).read_text())
        org_rest = mp["rest_hz_per_organoid"]
        row["rest_hz_per_organoid"] = org_rest
        targets = np.maximum(np.load(rest_path(out, mj)), FLOOR_HZ)
        quads = [q or {"enc": [0, 1], "dec": [2, 3]} for q in mp["quads"]]
        c.plasticity = make_rules(arm, c, torch.as_tensor(targets, dtype=torch.float32))
        w_ee0 = float(c.w[c.syn_exc & c.excitatory[c.post]].mean())

        def stim(i):
            k = i % 2
            chans = np.array([8 * w + quads[w]["enc"][k] for w in range(4)] * 2)
            return chans, np.array([0.0] * 4 + [st["pulse_gap_ms"]] * 4), np.full(8, st["amp"]), k

        long = kind in ("long", "unstim")
        task_s = ph["long_task_s"] if long else ph["task_s"]
        if long:
            run_steps(dev, ph["spont_s"] * 1000, 100.0, g, stem, "spont_before", T, CH)
        t_task = float(c.t_ms)
        pulses = []
        minute_ms = ph["minute_s"] * 1000
        minutes = int(round(task_s / ph["minute_s"]))
        for mi in range(minutes):
            if kind == "unstim":
                run_steps(dev, minute_ms, 100.0, g, stem, f"quiet_m{mi}", T, CH)
            else:
                run_steps(dev, minute_ms, st["slot_ms"], g, stem, f"task_m{mi}", T, CH,
                          lambda i, m=mi: stim(m * int(round(minute_ms / st["slot_ms"])) + i), pulses)
            last = np.concatenate([x for x in CH[-int(round(minute_ms / (100.0 if kind == "unstim" else st["slot_ms"]))):]])
            hz = len(last) / ph["minute_s"] / dev.n_channels
            if hz > RUNAWAY * max(float(np.mean(org_rest)), 1e-3):
                row["runaway"] = f"electrode rate {hz:.3g} Hz > {RUNAWAY}x rest in minute {mi + 1}"
                break
        if long and not row.get("runaway"):
            run_steps(dev, ph["spont_s"] * 1000, 100.0, g, stem, "spont_after", T, CH)
        TT, CC = np.concatenate(T), np.concatenate(CH).astype(int)
        times = np.array([p[0] for p in pulses])
        ks = np.array([p[1] for p in pulses], int)
        row["organoids"] = []
        for w in range(4):
            chans = list(range(8 * w, 8 * w + 8))
            sel = (CC >= 8 * w) & (CC < 8 * w + 8)
            m = ((TT[sel] - t_task) // minute_ms).astype(int)
            per_min = np.bincount(m[(m >= 0) & (m < minutes)], minlength=minutes) / ph["minute_s"] / 8
            org = {"rate_ratio_60s": np.round(per_min / max(org_rest[w], 1e-6), 3).tolist(), "quad": quads[w]}
            if kind != "unstim" and len(times):
                dec = [8 * w + quads[w]["dec"][k] for k in (0, 1)]
                org["gain_60s"] = np.round(minute_gains(TT, CC, times, ks, dec, t_task, minute_ms, minutes), 3).tolist()
            if long and not row.get("runaway"):
                nb = int(round(ph["spont_s"] / ph["block_s"]))
                t_after = t_task + task_s * 1000
                edges = [(t_task - ph["spont_s"] * 1000 + b * ph["block_s"] * 1000) for b in range(nb)] + [
                    (t_after + b * ph["block_s"] * 1000) for b in range(nb)]
                MS, PS = zip(*[block_strengths(TT, CC, chans, a, a + ph["block_s"] * 1000) for a in edges])
                site = np.array([i in quads[w]["enc"] or j in quads[w]["enc"] for i, j in permutations(range(8), 2)])
                org["connectivity"] = connectivity_change(np.array(MS), np.array(PS), site)
            row["organoids"].append(org)
        row["w_ee_vs_start"] = round(float(c.w[c.syn_exc & c.excitatory[c.post]].mean()) / w_ee0, 4)
    row["wall_s"] = round(time.time() - t_wall, 1)
    p = path_of(out, job)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.with_suffix(".tmp").write_text(json.dumps(row))
    p.with_suffix(".tmp").replace(p)
    g.beat(1, 1, force=True, wall_s=row["wall_s"])
    on_gpu = c.device.type == "cuda"
    del dev, c
    if on_gpu:
        torch.cuda.empty_cache()
    return row


def _drift_safe(job):
    try:
        return drift_job(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def load(out: Path, job) -> dict | None:
    p = path_of(out, job)
    if not p.exists():
        return None
    row = json.loads(p.read_text())
    for o in row.get("organoids", []):
        o["runaway"] = bool(row.get("runaway"))
    return row


def run_jobs(jobs, out, workers, budget) -> None:
    todo = [j for j in jobs if load(out, j) is None]
    if todo:
        threads = max(1, min(4, (os.cpu_count() or 4) // max(workers, 1)))
        res = clv.pool_map(_drift_safe, todo, min(workers, len(todo)), threads)
        stopped = [r["stopped"] for r in res if "stopped" in r]
        if stopped:
            budget.tick()
            print(json.dumps({"stopped": len(stopped), "first": stopped[0]}), flush=True)
            raise SystemExit(0)
    budget.tick()


def candidates(smoke: bool) -> list[tuple[str, dict]]:
    if smoke:
        return [("smoke", F.params_of(np.full(len(F.SPACE), 0.5)))]
    fit = json.loads(FIT.read_text())
    if not fit.get("pass"):
        raise SystemExit("F3 has not passed: track F ends there, as pre-registered")
    by = {c["name"]: c["params"] for f in (fit, json.loads(REFIT.read_text())) for c in f["confirmed"]}
    return [(n, by[n]) for n in MODELS]


def model_check(maps: dict, offs: dict) -> dict:
    orgs = {}
    for s_ in maps:
        for w in range(4):
            q, o = maps[s_]["quads"][w], offs[s_]["organoids"][w]
            r = organoid_reading(o, o) if q else None
            orgs[f"{s_}:{w}"] = {"rest_hz": round(maps[s_]["rest_hz_per_organoid"][w], 3), "quad": q,
                                 "rate_ratio_60s": o["rate_ratio_60s"], "eligible": eligible(o, q),
                                 **({k: r[k] for k in ("in_band", "blocks", "minutes_in_band", "separate", "own_end",
                                                       "cross_end")} if r else {})}
    return {"quads": sum(v["quad"] is not None for v in orgs.values()),
            "in_band": sum(bool(v.get("in_band")) for v in orgs.values()),
            "eligible": sum(v["eligible"] for v in orgs.values()), "organoids": orgs}


def choose_model(checks: dict, g=GATE) -> str | None:
    return next((n for n, c in checks.items() if c["eligible"] >= g["organoids_min"]), None)


def check(out: Path, workers: int, smoke: bool, score_only: bool, budget, seeds, ph, st, model) -> tuple[dict, dict]:
    cands = candidates(smoke)
    J = lambda kind, name, seed, p: (kind, name, seed, OFF_ARM, p, ph, st, model, out)  # noqa: E731
    if not score_only:
        run_jobs([J("map", "map", s_, p) for _, p in cands for s_ in seeds], out, workers, budget)
        run_jobs([J("arm", "off", s_, p) for _, p in cands for s_ in seeds], out, workers, budget)
    checks = {}
    for n, p in cands:
        maps = {s_: load(out, J("map", "map", s_, p)) for s_ in seeds}
        offs = {s_: load(out, J("arm", "off", s_, p)) for s_ in seeds}
        if any(v is None for v in list(maps.values()) + list(offs.values())):
            raise SystemExit(f"map or off arm missing for {n}")
        checks[n] = model_check(maps, offs)
    return checks, dict(cands)


def search(out: Path, workers: int, smoke: bool, score_only: bool, check_only: bool = False) -> dict:
    stg = SMOKE if smoke else STAGES
    ph = PHASE | SMOKE_PHASE if smoke else dict(PHASE)
    st = STIM | SMOKE_STIM if smoke else dict(STIM)
    model = SMOKE_MODEL if smoke else {}
    budget = F.Budget(out / "budget.json", BUDGET_H)
    seeds = stg["seeds"]
    checks, by = check(out, workers, smoke, score_only, budget, seeds, ph, st, model)
    name = choose_model(checks)
    (out / "check.json").write_text(json.dumps({"order": list(checks), "chosen": name, "models": checks}, indent=1))
    if check_only:
        return {"chosen_model": name, "models": checks}
    if name is None and not smoke:
        return {"tested": False, "reason": "no model has enough eligible organoids", "models": checks, "pass": False}
    name = name or next(iter(checks))
    params = by[name]
    J = lambda kind, name, seed, arm: (kind, name, seed, arm, params, ph, st, model, out)  # noqa: E731
    maps = {s_: load(out, J("map", "map", s_, OFF_ARM)) for s_ in seeds}
    offs = {s_: load(out, J("arm", "off", s_, OFF_ARM)) for s_ in seeds}
    from scipy.stats import qmc

    pts = qmc.Sobol(len(SPACE), scramble=True, seed=0).random(stg["screen"])
    names = [f"screen_{i:04d}" for i in range(len(pts))]
    s0 = seeds[0]
    if not score_only:
        run_jobs([J("arm", n, s0, arm_of(u)) for n, u in zip(names, pts)], out, workers, budget)
    summ = [arm_summary({s0: load(out, J("arm", n, s0, arm_of(u)))}, offs, maps) for n, u in zip(names, pts)]
    losses = [s_.get("loss", math.inf) if s_["tested"] else math.inf for s_ in summ]
    gens_run = 0
    for gi in range(stg["gens"]):
        if not score_only and budget.tick() > BUDGET_H * 0.7:
            break
        new = F.refine(pts, np.array(losses), stg["per_gen"], stg["elite"], stg["sigmas"][gi], seed=2000 + gi)
        gnames = [f"gen{gi}_{i:03d}" for i in range(len(new))]
        if not score_only:
            run_jobs([J("arm", n, s0, arm_of(u)) for n, u in zip(gnames, new)], out, workers, budget)
        gs = [arm_summary({s0: load(out, J("arm", n, s0, arm_of(u)))}, offs, maps) for n, u in zip(gnames, new)]
        if not all(x["tested"] for x in gs):
            break
        pts, names, summ = np.vstack([pts, new]), names + gnames, summ + gs
        losses += [x["loss"] for x in gs]
        gens_run += 1
    order = [i for i in np.argsort(losses, kind="stable") if np.isfinite(losses[i])]
    if smoke and not order:
        order = [int(np.argsort(losses, kind="stable")[0])]
    best, seen = [], set()
    for i in order:
        key = json.dumps(arm_of(pts[i]), sort_keys=True)
        if key not in seen:
            seen.add(key)
            best.append(i)
        if len(best) == stg["confirm"]:
            break
    if not score_only:
        run_jobs([J("arm", names[i], s_, arm_of(pts[i])) for i in best for s_ in seeds[1:]], out, workers, budget)
    confirmed = []
    for i in best:
        arm = arm_of(pts[i])
        rows = {s_: load(out, J("arm", names[i], s_, arm)) for s_ in seeds}
        confirmed.append({"name": names[i], "arm": arm, "screen_loss": losses[i], **arm_summary(rows, offs, maps)})
    chosen = min(confirmed, key=lambda r: r.get("loss", math.inf)) if confirmed else None
    long_res = None
    if chosen is not None and (chosen.get("pass") or smoke):
        arm = chosen["arm"]
        if not score_only:
            run_jobs([J(k, chosen["name"], s_, arm) for s_ in seeds for k in ("long", "unstim")], out, workers, budget)
        lrows = {s_: load(out, J("long", chosen["name"], s_, arm)) for s_ in seeds}
        urows = {s_: load(out, J("unstim", chosen["name"], s_, arm)) for s_ in seeds}
        if all(v is not None for v in list(lrows.values()) + list(urows.values())):
            hour = arm_summary(lrows, offs, maps)
            el = [(s_, w) for s_ in seeds for w in range(4) if eligible(offs[s_]["organoids"][w], maps[s_]["quads"][w])]
            t1 = t1_reading([lrows[s_]["organoids"][w].get("connectivity") for s_, w in el if not lrows[s_].get("runaway")],
                            [urows[s_]["organoids"][w].get("connectivity") for s_, w in el])
            long_res = {"hour": hour, "t1": t1}
    passed = bool(chosen and chosen.get("pass") and long_res and long_res["hour"]["pass"] and long_res["t1"]["pass"])
    t3 = {"off": t3_report(offs, offs, maps)}
    if chosen is not None:
        t3["chosen"] = t3_report({s_: load(out, J("arm", chosen["name"], s_, chosen["arm"])) for s_ in seeds}, offs, maps)
    return {"stages": stg, "phase": ph, "stim": st, "space": SPACE, "model": name, "params": params, "evaluated": len(summ),
            "runaway": sum(1 for x in summ if any(v.get("runaway") for v in x.get("organoids", {}).values())),
            "generations_run": gens_run, "budget_hours_used": round(budget.used_s / 3600, 2),
            "eligible_per_seed": {s_: sum(eligible(offs[s_]["organoids"][w], maps[s_]["quads"][w]) for w in range(4))
                                  for s_ in seeds},
            "best_screen_losses": [round(losses[i], 4) for i in order[:10]], "confirmed": confirmed,
            "chosen": chosen, "long": long_res, "t3_first_minute_vs_rest": t3, "pass": passed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/drift_organoid")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    import faulthandler

    faulthandler.register(signal.SIGUSR1)
    out = Path(a.out)
    if a.smoke:
        out = out / "smoke"
        if not a.score_only:
            shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": a.smoke, "workers": a.workers}), flush=True)
    res = search(out, a.workers, a.smoke, a.score_only, a.check)
    if a.check:
        print(json.dumps({"chosen_model": res["chosen_model"],
                          **{n: {k: c[k] for k in ("quads", "in_band", "eligible")} for n, c in res["models"].items()}},
                         indent=1), flush=True)
        return
    (out / "drift.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("space", "confirmed")}, indent=1, default=str),
          flush=True)


if __name__ == "__main__":
    main()
