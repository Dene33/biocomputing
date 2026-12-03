from __future__ import annotations

import argparse
import json
import math
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_organoid as F  # noqa: E402

ROOT = F.ROOT
F3_OUT = ROOT / "outputs/fit_organoid"
WIDER = {"length_um": (50.0, 400.0), "noise_std": (0.25, 5.0), "stp_u": (0.1, 0.8)}
SPACE = tuple((n, *WIDER.get(n, (lo, hi)), log) for n, lo, hi, log in F.SPACE)
CULTURE_DIMS = [i for i, s in enumerate(SPACE) if s[0] not in F.MEA_KEYS]
ALL_DIMS = list(range(len(SPACE)))
SPONT = F.GATED
EVOKED = ("responding_share", "median_responding_gain", "excess_pct", "dose_ratio")
SHIFT = F.EPS | {"responding_share": 0.01, "median_responding_gain": 0.0, "dose_ratio": 0.0}
LOG_MEASURES = SPONT + ("responding_share", "median_responding_gain", "dose_ratio")
NO_BURSTS, FEW_BURSTS, NO_PAIRS = 0.1, 0.3, 0.01
CONTROLS = ("gen3_002", "gen3_014")
PROTO = dict(F.PROTO, quads=True)
STAGES = dict(per_round=6, pool=1024, local=1024, top=16, local_sigma=0.05, spacing=0.15, family=0.6, explore=1, confirm=3, seeds=(0, 1, 2, 3, 4),
              stop_frac=0.8, fit_steps=(300, 60), max_rounds=400, draws=256, quad_min=3.0)
SMOKE = dict(per_round=2, pool=64, local=64, top=4, local_sigma=0.05, spacing=0.15, family=0.6, explore=1, confirm=1, seeds=(0, 1), stop_frac=0.8,
             fit_steps=(20, 5), max_rounds=2, draws=16, quad_min=0.0)
BUDGET_H = 48.0
GATE = dict(all5_runs=3, quad_organoids=6, quad_seeds=(0, 1))


def params_of(u) -> dict:
    return F.params_of(u, SPACE)


def unit_of(p: dict) -> np.ndarray:
    return np.array([(math.log(p[n]) - math.log(lo)) / (math.log(hi) - math.log(lo)) if log else (p[n] - lo) / (hi - lo)
                     for n, lo, hi, log in SPACE])


def measure_of(row: dict, k: str) -> float | None:
    if k == "electrode_rate":
        hz = row.get("check_hz") if row.get("rejected") else row.get("electrode_hz")
        return math.log(hz) if hz and hz > 0 else None
    if row.get("rejected"):
        return None
    m = F.median_of(row["wells"], k)
    if m is None:
        return None
    if k in LOG_MEASURES:
        return math.log(m + SHIFT[k]) if m + SHIFT[k] > 0 else None
    return m


def quad_count(row: dict) -> int | None:
    return None if "quads" not in row else sum(q is not None for q in row["quads"])


def matern(A: torch.Tensor, B: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
    a, b = A / ell, B / ell
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T
    r = torch.sqrt(d2.clamp_min(0.0) + 1e-12)
    s5 = math.sqrt(5.0) * r
    return (1.0 + s5 + s5 * s5 / 3.0) * torch.exp(-s5)


class GP:
    def __init__(self, X: np.ndarray, y: np.ndarray, dims: list, steps: int, init: torch.Tensor | None = None):
        self.dims = dims
        self.X = torch.as_tensor(X[:, dims], dtype=torch.float64)
        y = torch.as_tensor(y, dtype=torch.float64)
        self.mu, self.sd = y.mean(), y.std().clamp_min(1e-9)
        self.y = (y - self.mu) / self.sd
        theta = (init.clone() if init is not None else
                 torch.cat([torch.full((len(dims),), math.log(0.3), dtype=torch.float64),
                            torch.tensor([0.0, math.log(0.1)], dtype=torch.float64)]))
        theta.requires_grad_(True)
        opt = torch.optim.Adam([theta], lr=0.05)
        for _ in range(steps):
            opt.zero_grad()
            (-self._mll(theta)).backward()
            opt.step()
        self.theta = theta.detach()
        self._factor()

    def _parts(self, theta):
        d = len(self.dims)
        return theta[:d].exp(), theta[d].exp(), theta[d + 1].exp() + 1e-4

    def _mll(self, theta) -> torch.Tensor:
        ell, s2, nz = self._parts(theta)
        K = s2 * matern(self.X, self.X, ell) + nz * torch.eye(len(self.X), dtype=torch.float64)
        L = torch.linalg.cholesky(K)
        alpha = torch.cholesky_solve(self.y[:, None], L)
        prior = -0.5 * ((theta[: len(self.dims)] - math.log(0.3)) ** 2).sum()
        return -0.5 * (self.y[:, None] * alpha).sum() - L.diagonal().log().sum() + prior

    def _factor(self) -> None:
        ell, s2, nz = self._parts(self.theta)
        self.ell, self.s2, self.noise = ell, s2, nz
        K = s2 * matern(self.X, self.X, ell) + nz * torch.eye(len(self.X), dtype=torch.float64)
        self.L = torch.linalg.cholesky(K)
        self.alpha = torch.cholesky_solve(self.y[:, None], self.L)

    def posterior(self, U: np.ndarray, joint: bool):
        Xs = torch.as_tensor(U[:, self.dims], dtype=torch.float64)
        Ks = self.s2 * matern(Xs, self.X, self.ell)
        mean = (Ks @ self.alpha).squeeze(1)
        v = torch.linalg.solve_triangular(self.L, Ks.T, upper=False)
        if joint:
            cov = self.s2 * matern(Xs, Xs, self.ell) - v.T @ v
            return mean, cov
        return mean, (self.s2 - v.pow(2).sum(0)).clamp_min(1e-12)

    def sample(self, U: np.ndarray, n: int, gen: torch.Generator, joint: bool) -> np.ndarray:
        mean, c = self.posterior(U, joint)
        z = torch.randn(len(U), n, generator=gen, dtype=torch.float64)
        if joint:
            jitter = 1e-6 * torch.eye(len(U), dtype=torch.float64)
            f = mean[:, None] + torch.linalg.cholesky(c + jitter) @ z
        else:
            f = mean[:, None] + c.sqrt()[:, None] * z
        return (self.mu + self.sd * f).T.numpy()

    def feasible(self, U: np.ndarray, lo: float, hi: float) -> np.ndarray:
        mean, var = self.posterior(U, joint=False)
        m = (self.mu + self.sd * mean).numpy()
        s = (self.sd * (var + self.noise).sqrt()).numpy()
        from scipy.stats import norm

        return norm.cdf((hi - m) / s) - norm.cdf((lo - m) / s)


def log_term(m: dict, k: str, centre: float, lo: float, hi: float):
    e = SHIFT[k]
    return ((m[k] - math.log(centre + e)) / (math.log(hi + e) - math.log(lo + e))) ** 2


def spont_loss(m: dict, fit: dict) -> np.ndarray:
    bursts = np.exp(m["burst_rate_per_min"]) - SHIFT["burst_rate_per_min"]
    spont = []
    for k in SPONT:
        t = log_term(m, k, fit[k]["median"], *fit[k]["p5_p95"])
        if k in ("burst_duration_ms_median", "spikes_in_bursts"):
            t = np.where(bursts < NO_BURSTS, F.MISSING, t)
        if k == "ibi_cv":
            t = np.where(bursts < FEW_BURSTS, F.MISSING, t)
        spont.append(t)
    return np.mean(spont, axis=0)


def loss_parts(m: dict, fit: dict, ref: dict) -> tuple[np.ndarray, np.ndarray]:
    share = np.exp(m["responding_share"]) - SHIFT["responding_share"]
    silent = share < NO_PAIRS
    ev = [log_term(m, "responding_share", *ref["share"]),
          np.where(silent, F.MISSING, log_term(m, "median_responding_gain", *ref["gain"])),
          ((m["excess_pct"] - ref["excess"][0]) / ref["excess"][1]) ** 2,
          np.where(silent, F.MISSING, ((m["dose_ratio"] - math.log(ref["dose_ratio"])) / math.log(2.0)) ** 2)]
    return spont_loss(m, fit), np.mean(ev, axis=0)


def loss_from(m: dict, fit: dict, ref: dict) -> np.ndarray:
    spont, ev = loss_parts(m, fit, ref)
    return spont + ev


def fit_models(rows: list[dict], steps: int, init: dict) -> dict:
    models = {}
    for k in SPONT + EVOKED + ("electrode_rate",):
        pts = [(unit_of(r["params"]), measure_of(r, k)) for r in rows]
        pts = [(u, y) for u, y in pts if y is not None]
        X, y = np.array([u for u, _ in pts]), np.array([y for _, y in pts])
        dims = CULTURE_DIMS if k in SPONT else ALL_DIMS
        models[k] = GP(X, y, dims, steps, init.get(k))
    return models


def sampled_parts(models: dict, U: np.ndarray, n: int, gen: torch.Generator, joint: bool, fit, ref):
    m = {k: models[k].sample(U, n, gen, joint) for k in SPONT + EVOKED}
    return loss_parts(m, fit, ref)


def sampled_losses(models: dict, U: np.ndarray, n: int, gen: torch.Generator, joint: bool, fit, ref) -> np.ndarray:
    spont, ev = sampled_parts(models, U, n, gen, joint, fit, ref)
    return spont + ev


def propose(models: dict, rows: list[dict], st: dict, r: int, fit, ref) -> np.ndarray:
    from scipy.stats import qmc

    gen = torch.Generator().manual_seed(10_000 + r)
    rng = np.random.default_rng(10_000 + r)
    seen = np.unique(np.array([unit_of(x["params"]) for x in rows]).round(6), axis=0)
    spont, ev = (x.mean(0) for x in sampled_parts(models, seen, st["draws"], gen, False, fit, ref))
    top = seen[np.argsort(spont + ev, kind="stable")[: st["top"]]]
    calm: list[np.ndarray] = []
    for i in np.argsort(spont, kind="stable"):
        if all(np.linalg.norm((seen[i] - c)[CULTURE_DIMS]) >= st["family"] for c in calm):
            calm.append(seen[i])
        if len(calm) == st["top"]:
            break
    calm = np.array(calm)
    near = np.clip(top[rng.integers(0, len(top), st["local"])]
                   + st["local_sigma"] * rng.standard_normal((st["local"], len(SPACE))), 0.0, 1.0)
    paired = np.clip(calm[rng.integers(0, len(calm), st["local"])]
                     + st["local_sigma"] * rng.standard_normal((st["local"], len(SPACE))), 0.0, 1.0)
    pulse = [i for i in ALL_DIMS if i not in CULTURE_DIMS]
    paired[:, pulse] = rng.random((st["local"], len(pulse)))
    pool = np.vstack([qmc.Sobol(len(SPACE), scramble=True, seed=10_000 + r).random(st["pool"]), near, paired])
    is_paired = np.arange(len(pool)) >= len(pool) - len(paired)
    ok = models["electrode_rate"].feasible(pool, *np.log(F.REJECT_HZ)) >= 0.5
    if ok.sum() >= st["per_round"] and (ok & is_paired).any():
        pool, is_paired = pool[ok], is_paired[ok]
    draws = sampled_losses(models, pool, st["per_round"], gen, True, fit, ref)
    picked: list[int] = []
    for j, d in enumerate(draws):
        explore = j >= len(draws) - st["explore"]
        for i in np.argsort(d, kind="stable"):
            if explore and not (is_paired[i] and np.linalg.norm((pool[i] - top[0])[CULTURE_DIMS]) >= st["family"]):
                continue
            if all(np.linalg.norm(pool[i] - pool[k]) >= st["spacing"] for k in picked):
                picked.append(int(i))
                break
    return pool[picked]


def control_jobs(f3: dict, seeds, pz, out) -> list:
    conf = {c["name"]: c["params"] for c in f3["confirmed"]}
    return [(n, conf[n], s, pz, out) for n in CONTROLS for s in seeds]


def control_matches_f3(row: dict, f3_out: Path) -> bool:
    old = F.load_row(f3_out, row["name"], row["params"], row["seed"], dict(F.PROTO))
    return old is not None and old["wells"] == row["wells"] and old["electrode_hz"] == row["electrode_hz"]


def gate_f3b(runs: list[dict], fit, hold, evoked_real, ref, base_loss: float, g=GATE) -> dict:
    f3 = F.gate_f3(runs, fit, hold, evoked_real)
    all5 = sum(sum(F.in_range(r["wells"], fit).values()) == len(SPONT) for r in runs if not r.get("rejected"))
    quads = sum(quad_count(r) or 0 for r in runs if r["seed"] in g["quad_seeds"])
    wells = [w for r in runs if not r.get("rejected") for w in r["wells"]]
    lo = F.scored({"wells": wells}, fit, ref)["loss"] if wells else math.inf
    passed = bool(f3["pass"] and all5 >= g["all5_runs"] and quads >= g["quad_organoids"] and lo < base_loss)
    return {"pass": passed, "f3_gate": f3, "all5_runs": all5, "organoids_with_quad": quads, "loss": lo,
            "base_loss": base_loss}


def choose_confirm(models, rows, st, fit, ref) -> list[dict]:
    by = {}
    for r in rows:
        by.setdefault(json.dumps(r["params"], sort_keys=True), []).append(r)
    gen = torch.Generator().manual_seed(7)
    cands = []
    for key, rs in by.items():
        q = [quad_count(r) for r in rs if quad_count(r) is not None]
        if not q or np.mean(q) < st["quad_min"] or all(r.get("rejected") for r in rs):
            continue
        u = unit_of(rs[0]["params"])[None, :]
        cands.append((float(sampled_losses(models, u, st["draws"], gen, False, fit, ref).mean()), key, rs[0]))
    cands.sort(key=lambda c: c[0])
    return [{"name": c[2]["name"], "params": c[2]["params"], "posterior_loss": round(c[0], 4)}
            for c in cands[: st["confirm"]]]


def all_rows(dirs: list[Path]) -> list[dict]:
    rows = []
    for d in dirs:
        for p in sorted((d / "jobs").glob("*.json")):
            rows.append(json.loads(p.read_text()))
    return rows


def search(out: Path, workers: int, smoke: bool, score_only: bool) -> dict:
    st, pz = (SMOKE, PROTO | F.SMOKE_PROTO) if smoke else (STAGES, dict(PROTO))
    fit = json.loads(F.FIT_TARGETS.read_text())["real"]["fs369"]["targets"]
    hold = json.loads(F.HOLD_TARGETS.read_text())["targets"]
    fs437 = json.loads(F.FIT_TARGETS.read_text())["real"]["fs437"]["targets"]
    evoked_real = json.loads(F.REAL_EVOKED.read_text())["real"]
    dose = json.loads(F.REAL_DOSE.read_text())["mapping_session"]["median_responding_gain_by_amplitude_uA"]
    ref = F.evoked_reference(evoked_real, dose)
    f3 = json.loads((F3_OUT / "fit.json").read_text())
    base = next(c for c in f3["confirmed"] if c["name"] == f3["chosen"]["name"])
    budget = F.Budget(out / "budget.json", BUDGET_H)
    ctrl = control_jobs(f3, GATE["quad_seeds"], pz, out)
    if not score_only:
        F.run_batch(ctrl, out, workers, budget)
    ctrl_rows = [F.load_row(out, *j[:4]) for j in ctrl]
    exact = None if smoke else all(control_matches_f3(r, F3_OUT) for r in ctrl_rows)
    if exact is False:
        raise SystemExit("GUARD FAIL: the controls do not repeat F3's stored runs")
    rounds_dir = out / "rounds"
    rounds_dir.mkdir(exist_ok=True)
    init: dict = {}
    rounds_run = 0
    for r in range(st["max_rounds"]):
        path = rounds_dir / f"round_{r:03d}.json"
        if not path.exists():
            if score_only or budget.tick() > BUDGET_H * st["stop_frac"]:
                break
            rows = all_rows([F3_OUT, out])
            models = fit_models(rows, st["fit_steps"][bool(init)], init)
            init = {k: m.theta for k, m in models.items()}
            pts = propose(models, rows, st, r, fit, ref)
            seeds = [(r * st["per_round"] + j) % len(STAGES["seeds"]) for j in range(len(pts))]
            path.write_text(json.dumps({"round": r, "points": pts.round(6).tolist(),
                                        "params": [params_of(u) for u in pts], "seeds": seeds,
                                        "theta": {k: v.tolist() for k, v in init.items()}}))
        rd = json.loads(path.read_text())
        jobs = [(f"r{r:03d}_{j:02d}", p, s, pz, out) for j, (p, s) in enumerate(zip(rd["params"], rd["seeds"]))]
        if not score_only:
            F.run_batch(jobs, out, workers, budget)
        rounds_run += 1
    rows = all_rows([F3_OUT, out])
    cpath = out / "confirm.json"
    if not cpath.exists() and not score_only:
        models = fit_models(rows, st["fit_steps"][0], init)
        cpath.write_text(json.dumps(choose_confirm(models, rows, st, fit, ref)))
    confirm = json.loads(cpath.read_text()) if cpath.exists() else []
    if not score_only:
        F.run_batch([(c["name"], c["params"], s, pz, out) for c in confirm for s in st["seeds"]], out, workers,
                    budget)
    confirmed = []
    for c in confirm:
        runs = [F.load_row(out, c["name"], c["params"], s, pz) for s in st["seeds"]]
        runs = [x for x in runs if x is not None]
        wells = [w for x in runs if not x.get("rejected") for w in x["wells"]]
        confirmed.append(c | {"runs": len(runs), "quads_per_run": {str(x["seed"]): quad_count(x) for x in runs},
                              "loss_all_seeds": F.scored({"wells": wells}, fit, ref) if wells else None,
                              "gate": gate_f3b(runs, fit, hold, evoked_real, ref, base["loss_all_seeds"]["loss"]),
                              "fs437_in_range": F.in_range(wells, fs437) if wells else None,
                              "medians": {k: F.median_of(wells, k) for k in SPONT + EVOKED} if wells else None})
    chosen = min(confirmed, key=lambda c: (c["loss_all_seeds"] or {"loss": math.inf})["loss"]) if confirmed else None
    mine = all_rows([out])
    return {"stages": st, "proto": pz, "space": SPACE, "rounds_run": rounds_run,
            "evaluated_new": len(mine), "rejected_new": sum(1 for x in mine if x.get("rejected")),
            "budget_hours_used": round(budget.used_s / 3600, 2),
            "controls": {"exact_repeat_of_f3": exact,
                         "organoids_with_quad": {f"{x['name']}_seed{x['seed']}": quad_count(x) for x in ctrl_rows}},
            "base": {"name": base["name"], "loss_all_seeds": base["loss_all_seeds"]["loss"]},
            "confirmed": confirmed, "chosen": chosen, "pass": bool(chosen and chosen["gate"]["pass"]),
            "fit_targets": "fs369 group-days (FinalSpark, local)", "hold_targets": "TU Munich organoids (CC-BY)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/refit_organoid")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    import faulthandler

    faulthandler.register(signal.SIGUSR1)
    torch.set_num_threads(4)
    out = Path(a.out)
    if a.smoke:
        out = out / "smoke"
        if not a.score_only:
            shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": a.smoke, "workers": a.workers}), flush=True)
    res = search(out, a.workers, a.smoke, a.score_only)
    (out / "refit.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("space", "confirmed")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
