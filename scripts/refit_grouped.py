from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import closed_loop_vestibular as clv  # noqa: E402
import drift_organoid as D  # noqa: E402
import fit_organoid as F  # noqa: E402
import refit_organoid as R  # noqa: E402
import structure_organoid as S  # noqa: E402

FIXED = {"groups": 3, "group_link": 0.0, "stim_mode": "axon", "axon_reach_um": 12.0, "stp_tau_rec_ms": 300.0}
SPACE = (
    ("w_exc", 1.657, 2.319, False),
    ("w_inh", -16.727, -8.921, False),
    ("nmda_ratio", 0.0, 0.8, False),
    ("background_rate_hz", 0.5, 8.0, True),
    ("background_w", 6.0, 24.0, True),
    ("noise_std", 0.25, 5.0, False),
    ("stp_u", 0.25, 0.8, False),
    ("stf_tau_ms", 0.0, 1000.0, False),
    ("adapt_inc", 0.0, 3.0, False),
    ("tau_adapt_ms", 300.0, 5000.0, True),
    ("tau_nmda_ms", 50.0, 400.0, True),
)
DEFAULTS = {"background_w": 12.0, "tau_nmda_ms": 100.0}
CHARGES = {"main": 400, "low": 200, "high": 800}
WIRE = S.map_key((200.0, 38))
FAST, SLOW = S.replay_key((150, 300), 400), S.replay_key((700, 1500), 400)
LOW, HIGH = S.replay_key((150, 300), 200), S.replay_key((150, 300), 800)
GAPS = {FAST: "150-300", SLOW: "700-1500"}
REPLAY = dict(blocks={400: 3, 200: 1, 800: 1}, cap=None)
SMOKE_REPLAY = dict(blocks={400: 1, 200: 1, 800: 1}, cap=3)
PROTO = dict(S.PROTO, maps=((200.0, 38),), amp=1.0, excess=True, trace=True, replay_pause_s=10.0, replay_tail_ms=1000.0)
SMOKE_PROTO = dict(S.SMOKE_PROTO, maps=((200.0, 4),), replay_pause_s=1.0)
MEASURES = R.SPONT + (f"same_{FAST}", f"same_{SLOW}", f"cross_{FAST}", f"cross_{SLOW}", "excess_pct", "electrode_rate")
REPLY_SHIFT = 0.1
OTHER_MAX = 0.1
SEARCH_SEEDS = (0, 1, 2, 3, 4)
SCREEN_SEED = 31
CONTROL = "g3_l0_axon12_rec300"
PRETEST = {"exc100": (CONTROL, {}, {}), "exc95": (f"{CONTROL}_exc95", {}, {}), "exc90": (f"{CONTROL}_exc90", {}, {}),
           "exc90_nmda45": (f"{CONTROL}_exc90", {"nmda_ratio": 0.45}, {}),
           "exc90_bg2": (f"{CONTROL}_exc90", {}, {"background_rate_hz": 2.0}),
           "exc90_tnmda300": (f"{CONTROL}_exc90", {"tau_nmda_ms": 300.0}, {})}
STORED = ("exc100", "exc95", "exc90")
PRETEST_SEEDS = (0, 1)
SMOKE_PRETEST = ("exc100", "exc90_tnmda300")
SLOW_STORE = {"stp_tau_rec_ms": 3000.0, "stf_tau_ms": 0.0}
PRETEST2 = {"exc100": PRETEST["exc100"]} | {
    f"r3_u{u:02d}{tag}": (name, SLOW_STORE | {"stp_u": u / 100}, {})
    for u in (5, 10) for tag, name in (("", CONTROL), ("_exc90", f"{CONTROL}_exc90"), ("_exc80", f"{CONTROL}_exc80"))}
SMOKE_PRETEST2 = ("r3_u05", "r3_u10_exc80")
PRETESTS = {1: (PRETEST, SMOKE_PRETEST), 2: (PRETEST2, SMOKE_PRETEST2)}
IGNITE_RUN = dict(per_charge=20, single_pc=400, single_n=80, gap_ms=10000.0, pause_s=30.0)
SMOKE_IGNITE = dict(per_charge=1, single_pc=400, single_n=8, gap_ms=1000.0, pause_s=1.0)
IGNITE_SEEDS = ((0, 1), (2, 3))
IGNITE_ARM = "exc100"
TIMING_SEED = 3
REST_KEYS = tuple(f"replay@{q}" for q in S.REPLAY_CHARGES)
GUARD_KEYS = ("spikes_quiet", "electrode_hz", "wells", "structure", "direct")
GUARD_MAP_KEYS = ("replies", "wires", "group_replies", "wire_kinds")
ANSWER = dict(bursting_min=4)
STAGES = dict(screen=64, per_round=6, pool=1024, local=1024, top=16, local_sigma=0.05, spacing=0.15, family=0.6, explore=1,
              stop_frac=0.8, fit_steps=(300, 60), max_rounds=400, draws=256, confirm=3, confirm_seeds=(5, 6, 7, 8, 9),
              wires_min=3.0)
SMOKE = dict(screen=2, per_round=2, pool=64, local=64, top=4, local_sigma=0.05, spacing=0.15, family=0.6, explore=1,
             stop_frac=0.8, fit_steps=(20, 5), max_rounds=1, draws=16, confirm=1, confirm_seeds=(5,), wires_min=0.0)
BUDGET_H = 48.0
PAUSE_H = 24.0
GATE = dict(all5_runs=3, grouped_share=0.5, whole_share=0.25, within_min=0.57, between_max=0.23, wires_share=0.75)


def params_of(u, base: dict) -> dict:
    return base | FIXED | F.params_of(u, SPACE)


def unit_of(p: dict) -> np.ndarray:
    v = {n: p.get(n, DEFAULTS.get(n)) for n, *_ in SPACE}
    return np.array([(math.log(v[n]) - math.log(lo)) / (math.log(hi) - math.log(lo)) if log else (v[n] - lo) / (hi - lo)
                     for n, lo, hi, log in SPACE])


def protocol(smoke: bool) -> dict:
    rp = SMOKE_REPLAY if smoke else REPLAY
    return (PROTO | SMOKE_PROTO if smoke else dict(PROTO)) | {"replay": S.real_replay(rp["blocks"], rp["cap"])}


def proto_summary(pz: dict) -> dict:
    ev = pz["replay"]
    sha = hashlib.sha256(json.dumps(ev).encode()).hexdigest()[:16]
    return pz | {"replay": {"stimuli": len(ev), "by_charge_pc": {str(q): sum(x[1] == q for x in ev) for q in S.REPLAY_CHARGES},
                            "span_s": round(sum(x[2] or 0 for x in ev) / 1000, 1), "sha256": sha,
                            "source": "fs369 mapping session (FinalSpark, confidential): its first blocks per electrode and charge, "
                                      "in order, with their gaps; the sequence itself stays local"}}


def pooled_reply(rows: list[dict], kind: str, key: str) -> float | None:
    v = n = 0.0
    for r in rows:
        for w in r["group_replies"].get(key, []):
            for k, (s_, c) in w.items():
                if k.split("_")[0] == kind:
                    v, n = v + s_, n + c
    return v / n if n else None


def measure_of(row: dict, k: str) -> float | None:
    if k in R.SPONT or k == "electrode_rate":
        return R.measure_of(row, k)
    if row.get("rejected"):
        return None
    if k == "excess_pct":
        return F.median_of(row["evoked"]["replay"], k)
    kind, key = k.split("_", 1)
    x = pooled_reply([row], kind, key)
    if x is None:
        return None
    return math.log(max(x, 0.0) + REPLY_SHIFT) if kind == "same" else x


def real_targets() -> dict:
    replies = {}
    for name, q in CHARGES.items():
        r = S.real_group_replies(charge=q)
        replies[name] = {"same": r["same"], "cross": r["cross"], "organoids": r["organoids"]}
    return {"replies": replies, "excess_pct": json.loads(F.REAL_EVOKED.read_text())["real"]["excess_pct"],
            "source": "FinalSpark (fs369, confidential, finalspark.com, Jordan et al. 2024); replies by charge per phase, "
                      "14-60 ms after the pulse minus the 46 ms before; burst excess from the same mapping session"}


def midpoint(tg: dict, name: str, band: str) -> float:
    return sum(tg["replies"][name]["same"][band]) / 2


def ratio_term(x, lo: float, hi: float):
    t = ((np.log(np.maximum(x, 1e-3)) - math.log((lo + hi) / 2)) / math.log(S.REAL_BAND[1] / S.REAL_BAND[0])) ** 2
    return np.minimum(t, F.MISSING)


def other_term(x):
    return np.minimum((np.maximum(np.asarray(x, float) - OTHER_MAX, 0.0) / OTHER_MAX) ** 2, F.MISSING)


def excess_term(x, real: list):
    return ((np.asarray(x, float) - float(np.mean(real))) / max(2 * max(real), max(real) + 2)) ** 2


def evoked_terms(same: dict, other: dict, excess, tg: dict) -> list:
    rep = tg["replies"]["main"]["same"]
    return [ratio_term(same[FAST], *rep["150-300"]), ratio_term(same[SLOW], *rep["700-1500"]),
            other_term(other[FAST]), other_term(other[SLOW]), excess_term(excess, tg["excess_pct"])]


def loss_parts(m: dict, fit: dict, tg: dict):
    same = {key: np.exp(m[f"same_{key}"]) - REPLY_SHIFT for key in (FAST, SLOW)}
    other = {key: m[f"cross_{key}"] for key in (FAST, SLOW)}
    return R.spont_loss(m, fit), np.mean(evoked_terms(same, other, m["excess_pct"], tg), axis=0)


def observed_loss(rows: list[dict], fit: dict, tg: dict) -> dict:
    wells = [w for r in rows for w in r["wells"]]
    spont = {k: F.log_term(F.median_of(wells, k), fit[k]["median"], *fit[k]["p5_p95"], F.EPS[k]) for k in R.SPONT}
    same = {key: pooled_reply(rows, "same", key) for key in (FAST, SLOW, LOW, HIGH, WIRE)}
    other = {key: pooled_reply(rows, "cross", key) for key in (FAST, SLOW, WIRE)}
    excess = F.median_of([w for r in rows for w in r["evoked"]["replay"]], "excess_pct")
    if any(v is None for v in [same[FAST], same[SLOW], other[FAST], other[SLOW], excess]):
        ev = [F.MISSING]
    else:
        ev = [float(t) for t in evoked_terms(same, other, excess, tg)]
    mids = {FAST: midpoint(tg, "main", "150-300"), SLOW: midpoint(tg, "main", "700-1500"), LOW: midpoint(tg, "low", "150-300"),
            HIGH: midpoint(tg, "high", "150-300"), WIRE: midpoint(tg, "high", "150-300")}
    return {"loss": round(float(np.mean(list(spont.values())) + np.mean(ev)), 4),
            "spont_terms": {k: round(v, 4) for k, v in spont.items()}, "evoked_terms": [round(v, 4) for v in ev],
            "same": same, "other": other, "excess_pct": excess,
            "times_real": {k: None if same[k] is None else round(same[k] / m, 3) for k, m in mids.items()},
            "spont": {k: F.median_of(wells, k) for k in R.SPONT}, "spont_in_range": int(sum(F.in_range(wells, fit).values()))}


def fit_models(rows: list[dict], steps: int, init: dict) -> dict:
    models = {}
    for k in MEASURES:
        pts = [(unit_of(r["params"]), measure_of(r, k)) for r in rows]
        pts = [(u, y) for u, y in pts if y is not None]
        if len(pts) >= 3:
            X, y = np.array([u for u, _ in pts]), np.array([y for _, y in pts])
            models[k] = R.GP(X, y, list(range(len(SPACE))), steps, init.get(k))
    return models


def sampled(models: dict, U: np.ndarray, n: int, gen: torch.Generator, joint: bool, fit, tg) -> np.ndarray:
    m = {k: models[k].sample(U, n, gen, joint) if k in models else np.zeros((n, len(U))) for k in MEASURES if k != "electrode_rate"}
    spont, ev = loss_parts(m, fit, tg)
    return spont + ev


def propose(models: dict, rows: list[dict], st: dict, r: int, fit, tg) -> np.ndarray:
    from scipy.stats import qmc

    gen = torch.Generator().manual_seed(20_000 + r)
    rng = np.random.default_rng(20_000 + r)
    seen = np.unique(np.array([unit_of(x["params"]) for x in rows]).round(6), axis=0)
    top = seen[np.argsort(sampled(models, seen, st["draws"], gen, False, fit, tg).mean(0), kind="stable")[: st["top"]]]
    near = np.clip(top[rng.integers(0, len(top), st["local"])] + st["local_sigma"] * rng.standard_normal((st["local"], len(SPACE))),
                   0.0, 1.0)
    pool = np.vstack([qmc.Sobol(len(SPACE), scramble=True, seed=20_000 + r).random(st["pool"]), near])
    if "electrode_rate" in models:
        ok = models["electrode_rate"].feasible(pool, *np.log(F.REJECT_HZ)) >= 0.5
        if ok.sum() >= st["per_round"]:
            pool = pool[ok]
    draws = sampled(models, pool, st["per_round"], gen, True, fit, tg)
    picked: list[int] = []
    for j, d in enumerate(draws):
        explore = j >= len(draws) - st["explore"]
        for i in np.argsort(d, kind="stable"):
            if explore and np.linalg.norm(pool[i] - top[0]) < st["family"]:
                continue
            if all(np.linalg.norm(pool[i] - pool[k]) >= st["spacing"] for k in picked):
                picked.append(int(i))
                break
    return pool[picked]


def run_jobs(jobs: list, workers: int, budget, score_only: bool) -> None:
    if score_only:
        return
    todo = [j for j in jobs if S.load_row(j) is None]
    if todo:
        threads = max(1, min(4, (os.cpu_count() or 4) // max(workers, 1)))
        res = clv.pool_map(S._job_safe, todo, min(workers, len(todo)), threads)
        stopped = [r["stopped"] for r in res if "stopped" in r]
        if stopped:
            budget.tick()
            print(json.dumps({"stopped": len(stopped), "first": stopped[0]}), flush=True)
            raise SystemExit(0)
    budget.tick()


def all_rows(out: Path) -> list[dict]:
    rows = []
    for p in sorted((out / "jobs").glob("*.json")):
        r = json.loads(p.read_text())
        if any(r["params"].get(k) != v for k, v in FIXED.items()):
            continue
        r.pop("trace", None)
        rows.append(r)
    return rows


def pretest_params(arm: str, base: dict) -> dict:
    name, fixed, scale = (PRETEST | PRETEST2)[arm]
    p = S.params_for(name, base) | fixed
    return p | {k: round(p[k] * f, 6) for k, f in scale.items()}


def pretest_jobs(base: dict, pz: dict, model: dict, out: Path, smoke: bool, which: int = 1) -> dict:
    arms, smoke_arms = PRETESTS[which]
    arms, seeds = (smoke_arms, PRETEST_SEEDS[:1]) if smoke else (tuple(arms), PRETEST_SEEDS)
    return {(a, s_): (f"p_{a}", pretest_params(a, base), s_, pz, model, out) for a in arms for s_ in seeds}


def stored_row(arm: str, seed: int, base: dict) -> dict | None:
    name = PRETEST[arm][0]
    return S.load_row((name, S.params_for(name, base), seed, S.proto_for(name, base, dict(S.PROTO), True), {},
                       S.ROOT / "outputs/structure_organoid"))


def repeats(row: dict, old: dict | None) -> bool:
    if old is None or row.get("rejected") or old.get("rejected"):
        return False
    return (all(row[k] == old[k] for k in GUARD_KEYS) and all(row[k][WIRE] == old[k][WIRE] for k in GUARD_MAP_KEYS)
            and row["trace"]["maps"][WIRE] == old["trace"]["maps"][WIRE])


def run_pretest(base, pz, model, out, workers, budget, score_only, smoke, which: int = 1) -> tuple[dict, dict | None]:
    jobs = pretest_jobs(base, pz, model, out, smoke, which)
    first = [j for (a, s_), j in jobs.items() if a in STORED and s_ == 0]
    run_jobs(first, workers, budget, score_only)
    guard = None
    if not smoke:
        guard = {f"{a}_s{s_}": repeats(r, stored_row(a, s_, base)) for (a, s_), j in jobs.items()
                 if a in STORED and (r := S.load_row(j)) is not None}
        if not all(guard.values()):
            raise SystemExit(f"GUARD FAIL: the stored arms do not repeat their stored quiet phase and 800 pC map: {guard}")
    run_jobs(list(jobs.values()), workers, budget, score_only)
    if not smoke:
        guard = {f"{a}_s{s_}": repeats(r, stored_row(a, s_, base)) for (a, s_), j in jobs.items()
                 if a in STORED and (r := S.load_row(j)) is not None}
        if not all(guard.values()):
            raise SystemExit(f"GUARD FAIL: the stored arms do not repeat their stored quiet phase and 800 pC map: {guard}")
    return jobs, guard


def strength_of(rule: dict, tg: dict) -> dict:
    if any(rule["same"][k] is None for k in GAPS):
        return {"ratio": None, "real": False}
    return S.strength(rule, {"same": tg["replies"]["main"]["same"]}, gaps=GAPS)


def wires_kept(rows: list[dict]) -> int:
    return int(sum(x["keeps"] for r in rows for x in r["wires"][WIRE]))


def rule_of(rows: list[dict]) -> dict:
    n_org = 4 * len(rows)
    g = S.GROUP_RULE | {"other_max": OTHER_MAX, "wires_min": S.GROUP_RULE["wires_min"] * n_org / 8}
    return S.group_rule(rows, {"wires": {WIRE: {"keeps": wires_kept(rows)}}}, g, keys=(FAST, SLOW), wire_key=WIRE)


def rest_curve(rows: list[dict], events: list) -> dict:
    times = np.cumsum([x[2] or 0.0 for x in events])
    f = S.TRACE_FIELDS
    main, pre, x = f.index("main_E"), f.index("pre_E"), f.index("x_E")
    acc: dict = {b: ([], []) for b in S.REST_BINS}
    for r in rows:
        maps = r["trace"]["maps"]
        seq = sorted(((key, row) for key in REST_KEYS for row in maps.get(key, [])), key=lambda kr: (kr[1][1], kr[1][2]))
        since = S.since_last([times[row[1]] for _, row in seq], [(row[2], row[3]) for _, row in seq])
        for (key, row), s_ in zip(seq, since, strict=True):
            k = row[1]
            if key != REST_KEYS[0] or (k + 1 < len(events) and events[k + 1][2] < 100):
                continue
            for b in S.REST_BINS:
                if b[0] <= s_ and (s_ < b[1] or b[1] == math.inf):
                    acc[b][0].append(row[main] - row[pre])
                    if row[x] is not None:
                        acc[b][1].append(row[x])
    first = np.mean(acc[S.REST_BINS[0]][0]) if acc[S.REST_BINS[0]][0] else None
    return {f"{lo}-{up}": {"n": len(v), "reply": round(float(np.mean(v)), 1) if v else None,
                           "ratio": round(float(np.mean(v) / first), 2) if v and first else None,
                           "store": round(float(np.mean(xs)), 3) if xs else None}
            for (lo, up), (v, xs) in acc.items()}


def arm_reading(rows: list[dict], fit: dict, tg: dict, a=ANSWER, events: list | None = None) -> dict:
    if any(r.get("rejected") for r in rows):
        return {"rejected": [r.get("rejected") for r in rows]}
    wells = [w for r in rows for w in r["wells"]]
    rule = rule_of(rows)
    strength = strength_of(rule, tg)
    lo = observed_loss(rows, fit, tg)
    bursting = sum((w.get("burst_rate_per_min") or 0.0) > 0.0 for w in wells)
    other_ok = all(lo["other"][k] is not None and lo["other"][k] <= OTHER_MAX for k in (FAST, SLOW))
    protocol_ratio = (round(lo["same"][HIGH] / lo["same"][WIRE], 3)
                      if lo["same"][HIGH] is not None and lo["same"][WIRE] else None)
    tr = S.trace_reading(rows) if all("trace" in r for r in rows) else None
    return {"answer": bool(bursting >= a["bursting_min"] and strength["real"] and other_ok), "bursting_organoids": bursting,
            "organoids": len(wells), "strength": strength, "rule": rule, "wires_kept": wires_kept(rows),
            "replay_vs_train_800pc": protocol_ratio, "electrode_hz": [r["electrode_hz"] for r in rows],
            "spontaneous": S.spont_medians(rows), "loss": lo,
            "counts": {k: sum(r["replay_counts"][k] for r in rows) for k in (FAST, SLOW, LOW, HIGH)},
            "trace": {k: v for k, v in (tr or {}).items() if k in (WIRE, "replay@400")}} | (
        {"rest": rest_curve(rows, events) if all("trace" in r for r in rows) else None} if events is not None else {})


def gate(runs: list[dict], fit: dict, tg: dict, g=GATE) -> dict:
    if not runs or any(r.get("rejected") for r in runs):
        return {"pass": False, "rejected": [r.get("rejected") for r in runs]}
    n_org = 4 * len(runs)
    keeps = wires_kept(runs)
    rule = rule_of(runs)
    strength = strength_of(rule, tg)
    all5 = sum(sum(F.in_range(r["wells"], fit).values()) == len(R.SPONT) for r in runs)
    bursting = all((F.median_of(r["wells"], "burst_rate_per_min") or 0.0) > 0.0 for r in runs)
    st = S.summary([s_ for r in runs for s_ in r["structure"]])
    groups = (st["with_two_or_more"] >= g["grouped_share"] * n_org and st["one_whole"] <= g["whole_share"] * n_org
              and (st["within"] or 0.0) >= g["within_min"] and st["between"] is not None and st["between"] <= g["between_max"])
    parts = {"structure_rule": rule["met"] == len(rule["parts"]), "real_strength": strength["real"],
             "spontaneous": all5 >= g["all5_runs"] and bursting, "groups": bool(groups), "wires": keeps >= g["wires_share"] * n_org}
    return {"pass": all(parts.values()), "parts": parts, "rule": rule, "strength": strength, "all5_runs": all5, "bursting": bursting,
            "structure": {k: v for k, v in st.items() if k != "by_distance"}, "wires_kept": keeps, "organoids": n_org}


def by_setting(rows: list[dict]) -> dict:
    out: dict = {}
    for r in rows:
        out.setdefault(json.dumps({n: r["params"].get(n, DEFAULTS.get(n)) for n, *_ in SPACE}, sort_keys=True), []).append(r)
    return out


def choose_confirm(models, rows, st, fit, tg) -> list[dict]:
    gen = torch.Generator().manual_seed(7)
    cands = []
    for key, rs in by_setting(rows).items():
        ok = [r for r in rs if not r.get("rejected")]
        if not ok or np.mean([sum(x["keeps"] for x in r["wires"][WIRE]) for r in ok]) < st["wires_min"]:
            continue
        u = unit_of(ok[0]["params"])[None, :]
        cands.append((float(sampled(models, u, st["draws"], gen, False, fit, tg).mean()), key, ok[0]))
    cands.sort(key=lambda c: c[0])
    return [{"name": c[2]["name"], "params": c[2]["params"], "posterior_loss": round(c[0], 4)} for c in cands[: st["confirm"]]]


def standing(rows: list[dict], fit, tg, n: int = 10) -> list[dict]:
    scored = []
    for rs in by_setting([r for r in rows if not r.get("rejected")]).values():
        lo = observed_loss(rs, fit, tg)
        scored.append({"names": [r["name"] for r in rs], "seeds": [r["seed"] for r in rs],
                       "setting": {k: rs[0]["params"].get(k, DEFAULTS.get(k)) for k, *_ in SPACE}} | lo)
    return sorted(scored, key=lambda x: x["loss"])[:n]


def setup(smoke: bool) -> tuple:
    targets = json.loads(F.FIT_TARGETS.read_text())["real"]
    base = dict(D.candidates(False))[S.BASE]
    return protocol(smoke), (dict(D.SMOKE_MODEL) if smoke else {}), targets, real_targets(), base


def pretest(out: Path, workers: int, smoke: bool, score_only: bool, which: int = 1) -> dict:
    pz, model, targets, tg, base = setup(smoke)
    fit = targets["fs369"]["targets"]
    budget = F.Budget(out / "budget.json", BUDGET_H)
    jobs, guard = run_pretest(base, pz, model, out, workers, budget, score_only, smoke, which)
    arms = sorted({a for a, _ in jobs})
    rows = {a: [r for (b, _), j in jobs.items() if b == a and (r := S.load_row(j)) is not None] for a in arms}
    events = pz["replay"] if which == 2 else None
    real_rest = S.real_group_replies(charge=CHARGES["main"], rest=True)["same_by_rest"] if which == 2 else None
    return {"proto": proto_summary(pz), "arms": {a: pretest_params(a, base) for a in arms}, "seeds": sorted({s_ for _, s_ in jobs}),
            "guard_stored_repeat": guard, "targets": tg | ({"rest_by_organoid": real_rest} if real_rest else {}),
            "budget_hours_used": round(budget.used_s / 3600, 2),
            "readings": {a: arm_reading(v, fit, tg, events=events) for a, v in rows.items() if v},
            "missing": [a for a, v in rows.items() if not v]}


def ignite_protocol(smoke: bool) -> dict:
    iz = SMOKE_IGNITE if smoke else IGNITE_RUN
    return protocol(smoke) | {"ignite": {k: v for k, v in iz.items() if k != "per_charge"} | {"sweep": S.real_sweep(iz["per_charge"])}}


def ignite_summary(iz: dict) -> dict:
    sha = hashlib.sha256(json.dumps(iz["sweep"]).encode()).hexdigest()[:16]
    return {k: v for k, v in iz.items() if k != "sweep"} | {
        "sweep": {"pulses": len(iz["sweep"]), "by_charge_pc": {str(q): iz["sweep"].count(q) for q in sorted(set(iz["sweep"]))},
                  "sha256": sha, "source": "fs369's first whole-array sweep (FinalSpark, confidential): its first pulses at each "
                                           "charge, in order; the sequence itself stays local"}}


def same_as_pretest(row: dict, params: dict, out: Path) -> bool:
    old = S.load_row((f"p_{IGNITE_ARM}", params, row["seed"], protocol(False), {}, out))
    return old is not None and all(row.get(k) == v for k, v in old.items() if k not in ("name", "key", "proto", "wall_s"))


def wilson_upper(k: int, n: int, z: float = 1.96) -> float:
    p, d = k / n, 1 + z * z / n
    return (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d


def share(cells: list) -> list:
    k, n = sum(c[0] for c in cells), sum(c[1] for c in cells)
    return [k, n, round(k / n, 3) if n else None]


def ignite_reading(rows: list[dict], real: list[dict]) -> dict:
    out = {}
    for kind in ("all8", "single"):
        wells = [w for r in rows for w in r["ignite"][kind]["wells"]]
        live = [w for w in wells if w is not None]
        orgs = [o for x in real if x["kind"] == kind for o in x["organoids"] if o is not None]
        qs = sorted({q for w in live for q in w["by_charge"]}, key=int)
        model = {q: share([w["by_charge"][q]["rested"] for w in live]) for q in qs}
        found = {q: [o["by_charge"][q]["rested"] for o in orgs if q in o["by_charge"] and o["by_charge"][q]["rested"][1]] for q in qs}
        real_q = {q: {"share": share(v), "organoid_max": round(max(c[0] / c[1] for c in v), 3)} if v else None for q, v in found.items()}
        span = lambda xs: [min(x["random"] for x in xs), max(x["random"] for x in xs)] if xs else None  # noqa: E731
        out[kind] = {"model_wells": [len(live), len(wells)], "model_random": span(live), "real_organoid_days": len(orgs),
                     "real_random": span(orgs),
                     "model": model, "real": real_q,
                     "model_all": share([w["by_charge"][q]["rested"] for w in live for q in qs]),
                     "real_all": share([c for v in found.values() for c in v])}
        if kind == "all8":
            out[kind]["model_above_every_organoid_day"] = {q: (model[q][2] > real_q[q]["organoid_max"]) if real_q[q] else None for q in qs}
        else:
            k, n, _ = out[kind]["real_all"]
            out[kind]["real_upper95"] = round(wilson_upper(k, n), 3) if n else None
            out[kind]["model_above_real"] = out[kind]["model_all"][2] > out[kind]["real_upper95"] if n and live else None
    return out


def ignite(out: Path, workers: int, smoke: bool, score_only: bool) -> dict:
    _, model, _, _, base = setup(smoke)
    pz = ignite_protocol(smoke)
    budget = F.Budget(out / "budget.json", BUDGET_H)
    params = pretest_params(IGNITE_ARM, base)
    batches = (IGNITE_SEEDS[0][:1],) if smoke else IGNITE_SEEDS
    jobs = {s_: (f"ignite_{IGNITE_ARM}", params, s_, pz, model, out) for b in batches for s_ in b}
    guard = None
    for b in batches:
        run_jobs([jobs[s_] for s_ in b], workers, budget, score_only)
        if not smoke and b == IGNITE_SEEDS[0]:
            guard = {f"s{s_}": same_as_pretest(r, params, out) for s_ in b if (r := S.load_row(jobs[s_])) is not None}
            if len(guard) < len(b) or not all(guard.values()):
                raise SystemExit(f"GUARD FAIL: the pre-test 1 phases do not repeat their stored rows: {guard}")
    rows = [r for j in jobs.values() if (r := S.load_row(j)) is not None]
    real = S.real_ignition()
    strip = lambda v: {k: x for k, x in v.items() if k != "neurons"} | {  # noqa: E731
        "wells": [None if w is None else {k: x for k, x in w.items() if k not in ("late", "bins")} for w in v["wells"]]}
    return {"proto": proto_summary(pz) | {"ignite": ignite_summary(pz["ignite"])}, "arm": params, "seeds": sorted(jobs),
            "guard_pretest_repeat": guard, "budget_hours_used": round(budget.used_s / 3600, 2), "real": real,
            "model": [{"seed": r["seed"]} | {k: strip(v) for k, v in r["ignite"].items()} for r in rows],
            "reading": ignite_reading(rows, real)}


def same_rows(row: dict, old: dict | None) -> bool:
    if old is None:
        return False
    plain = lambda w: None if w is None else {"threshold": w["threshold"], "random": w["random"], "late": w["late"],  # noqa: E731
                                              "cells": {q: [c["rested"], c["short"]] for q, c in w["by_charge"].items()}}
    return (all([plain(w) for w in row["ignite"][k]["wells"]] == [plain(w) for w in v["wells"]] for k, v in old["ignite"].items())
            and all(row.get(k) == v for k, v in old.items() if k not in ("ignite", "wall_s")))


def pool(profiles: list) -> list | None:
    ps = [p for p in profiles if p]
    n = sum(p[0] for p in ps)
    return [n, *(round(sum(p[i] for p in ps) / n, 3) for i in range(1, len(ps[0])))] if n else None


def neuron_pool(rows: list, n_exc: int) -> dict | None:
    if not rows:
        return None
    a, nb = np.array(rows, float), len(S.IGNITE["neuron_bins_ms"]) - 1
    return {"n": len(a), "fired_0_50": round(float(a[:, nb].mean()) / n_exc, 4), "fired_50_300": round(float(a[:, nb + 1].mean()) / n_exc, 4),
            "spikes_per_neuron": (a[:, :nb].mean(0) / n_exc).round(4).tolist()}


def timing_reading(row: dict, real: list[dict]) -> dict:
    iz, out = row["proto"]["ignite"], {}
    for kind, ph in row["ignite"].items():
        q = np.array(iz["sweep"] if kind == "all8" else [iz["single_pc"]] * iz["single_n"])
        orgs = [o for x in real if x["kind"] == kind for o in x["organoids"] if o is not None]
        res = {}
        for x in sorted(set(q.tolist())):
            k, split = str(x), {True: [], False: []}
            for w, well in enumerate(ph["wells"]):
                if well is not None:
                    hit = np.array(well["late"]) >= well["threshold"]
                    for p in np.flatnonzero(q == x):
                        split[bool(hit[p])].append(ph["neurons"][p][w])
            res[k] = {f"{who}_{h}": pool([c["by_charge"][k][h] for c in cs if c is not None and k in c["by_charge"]])
                      for who, cs in (("model", ph["wells"]), ("real", orgs)) for h in ("hit", "miss")}
            res[k] |= {f"neurons_{h}": neuron_pool(split[h == "hit"], ph["n_exc"]) for h in ("hit", "miss")}
        out[kind] = res
    return out


def ignite_timing(out: Path, workers: int, smoke: bool, score_only: bool) -> dict:
    _, model, _, _, base = setup(smoke)
    pz = ignite_protocol(smoke)
    budget = F.Budget(out / "budget.json", BUDGET_H)
    job = (f"ignite_{IGNITE_ARM}", pretest_params(IGNITE_ARM, base), TIMING_SEED, pz, model, out / "timing")
    run_jobs([job], workers, budget, score_only)
    row = S.load_row(job)
    guard = None if smoke else same_rows(row, S.load_row(job[:-1] + (out,)))
    if guard is False:
        raise SystemExit(f"GUARD FAIL: seed {TIMING_SEED} does not repeat its stored ignite row")
    return {"seed": TIMING_SEED, "guard_ignite_repeat": guard, "budget_hours_used": round(budget.used_s / 3600, 2),
            "bins_ms": S.IGNITE["bins_ms"], "neuron_bins_ms": S.IGNITE["neuron_bins_ms"],
            "units": "electrode: [pulses, rate per bin over a weak spontaneous burst's rate]; neurons: share of excitatory neurons "
                     "firing in 0-50 and 50-300 ms, spikes per excitatory neuron per bin",
            "timing": timing_reading(row, S.real_ignition())}


def search(out: Path, workers: int, smoke: bool, score_only: bool, until_h: float) -> dict:
    from scipy.stats import qmc

    st = SMOKE if smoke else STAGES
    pz, model, targets, tg, base = setup(smoke)
    fit, fs437 = targets["fs369"]["targets"], targets["fs437"]["targets"]
    hold = json.loads(F.HOLD_TARGETS.read_text())["targets"]
    budget = F.Budget(out / "budget.json", BUDGET_H)
    _, guard = run_pretest(base, pz, model, out, workers, budget, score_only, smoke)
    screen = qmc.Sobol(len(SPACE), scramble=True, seed=SCREEN_SEED).random(st["screen"])
    run_jobs([(f"s{i:03d}", params_of(u, base), SEARCH_SEEDS[i % len(SEARCH_SEEDS)], pz, model, out) for i, u in enumerate(screen)],
             workers, budget, score_only)
    rounds_dir = out / "rounds"
    rounds_dir.mkdir(exist_ok=True)
    init: dict = {}
    rounds_run = 0
    stop_h = min(until_h, BUDGET_H * st["stop_frac"])
    for r in range(st["max_rounds"]):
        path = rounds_dir / f"round_{r:03d}.json"
        if not path.exists():
            if score_only or budget.tick() >= stop_h:
                break
            rows = all_rows(out)
            models = fit_models(rows, st["fit_steps"][bool(init)], init)
            init = {k: m.theta for k, m in models.items()}
            pts = propose(models, rows, st, r, fit, tg)
            seeds = [SEARCH_SEEDS[(r * st["per_round"] + j) % len(SEARCH_SEEDS)] for j in range(len(pts))]
            path.write_text(json.dumps({"round": r, "points": pts.round(6).tolist(), "params": [params_of(u, base) for u in pts],
                                        "seeds": seeds, "theta": {k: v.tolist() for k, v in init.items()}}))
        rd = json.loads(path.read_text())
        run_jobs([(f"r{r:03d}_{j:02d}", p, s_, pz, model, out) for j, (p, s_) in enumerate(zip(rd["params"], rd["seeds"], strict=True))],
                 workers, budget, score_only)
        rounds_run += 1
    rows = all_rows(out)
    res = {"stages": st, "proto": proto_summary(pz), "space": SPACE, "fixed": FIXED, "targets": tg, "rounds_run": rounds_run,
           "evaluated": len(rows), "rejected": sum(1 for x in rows if x.get("rejected")),
           "budget_hours_used": round(budget.used_s / 3600, 2), "until_h": until_h, "guard_stored_repeat": guard,
           "standing": standing(rows, fit, tg)}
    cpath = out / "confirm.json"
    if until_h < BUDGET_H and not cpath.exists():
        ppath = out / "predicted.json"
        if not score_only:
            ppath.write_text(json.dumps(choose_confirm(fit_models(rows, st["fit_steps"][0], init), rows, st | {"confirm": 10}, fit, tg)))
        return res | {"paused": True, "predicted": json.loads(ppath.read_text()) if ppath.exists() else None}
    if not cpath.exists() and not score_only:
        models = fit_models(rows, st["fit_steps"][0], init)
        cpath.write_text(json.dumps(choose_confirm(models, rows, st, fit, tg)))
    confirm = json.loads(cpath.read_text()) if cpath.exists() else []
    run_jobs([(c["name"], c["params"], s_, pz, model, out) for c in confirm for s_ in st["confirm_seeds"]], workers, budget, score_only)
    confirmed = []
    for c in confirm:
        runs = [x for s_ in st["confirm_seeds"] if (x := S.load_row((c["name"], c["params"], s_, pz, model, out))) is not None]
        wells = [w for x in runs if not x.get("rejected") for w in x["wells"]]
        ok = bool(runs) and not any(x.get("rejected") for x in runs)
        confirmed.append(c | {"runs": len(runs), "gate": gate(runs, fit, tg), "loss": observed_loss(runs, fit, tg) if ok else None,
                              "reading": arm_reading(runs, fit, tg) if ok else None,
                              "tum_in_range": F.in_range(wells, hold) if wells else None,
                              "fs437_in_range": F.in_range(wells, fs437) if wells else None})
    chosen = min(confirmed, key=lambda c: (c["loss"] or {"loss": math.inf})["loss"]) if confirmed else None
    return res | {"paused": False, "confirmed": confirmed, "chosen": chosen, "pass": bool(chosen and chosen["gate"]["pass"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/refit_grouped")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--pretest", type=int, nargs="?", const=1, choices=sorted(PRETESTS))
    ap.add_argument("--until-h", type=float, default=PAUSE_H)
    ap.add_argument("--ignite", action="store_true")
    ap.add_argument("--ignite-timing", action="store_true")
    a = ap.parse_args()
    import faulthandler

    faulthandler.register(signal.SIGUSR1)
    torch.set_num_threads(4)
    out = Path(a.out)
    until_h = BUDGET_H if a.smoke else a.until_h
    if a.smoke:
        out = out / "smoke" / ("ignite" if a.ignite or a.ignite_timing else {1: "pretest", 2: "pretest2"}.get(a.pretest, ""))
        if not a.score_only:
            shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": a.smoke, "pretest": a.pretest, "ignite": a.ignite,
                      "workers": a.workers, "until_h": until_h}), flush=True)
    if a.ignite_timing:
        res = ignite_timing(out, a.workers, a.smoke, a.score_only)
        (out / "ignite_timing.json").write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps({"guard": res["guard_ignite_repeat"], "timing": res["timing"]}, default=str), flush=True)
        return
    if a.ignite:
        res = ignite(out, a.workers, a.smoke, a.score_only)
        (out / "ignite.json").write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps({"reading": res["reading"], "guard": res["guard_pretest_repeat"]}, indent=1, default=str), flush=True)
        return
    if a.pretest:
        res = pretest(out, a.workers, a.smoke, a.score_only, a.pretest)
        (out / ("pretest.json" if a.pretest == 1 else f"pretest{a.pretest}.json")).write_text(json.dumps(res, indent=1, default=str))
        show = ("answer", "bursting_organoids", "strength", "replay_vs_train_800pc", "wires_kept")
        print(json.dumps({k: {x: v[x] for x in show if x in v} | ({"rest_ratio": {b: c["ratio"] for b, c in v["rest"].items()}}
                                                                  if v.get("rest") else {})
                          for k, v in res["readings"].items()} | {"guard": res["guard_stored_repeat"]},
                         indent=1, default=str), flush=True)
        return
    res = search(out, a.workers, a.smoke, a.score_only, until_h)
    (out / "refit_grouped.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("space", "stages", "proto", "confirmed")}, indent=1, default=str), flush=True)


if __name__ == "__main__":
    main()
