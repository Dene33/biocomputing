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
import closed_loop_vestibular as clv  # noqa: E402
import drift_organoid as D  # noqa: E402
import fit_organoid as F  # noqa: E402
import refit_grouped as G  # noqa: E402
import structure_organoid as S  # noqa: E402

from biocompute.culture.network import OrganoidCulture, make_config  # noqa: E402
from biocompute.runguard import Guard, job_key  # noqa: E402

ROOT = F.ROOT
GROUPS = 3
KICKS = (0.0025, 0.005, 0.01, 0.02, 0.04, 0.08)
PARTS = {"control": {}, "drive_0.5": {"drive": 0.5}, "drive_1": {"drive": 1.0},
         "conductance_0.5": {"drive": 0.5, "shunt": 0.5}, "conductance_1": {"drive": 1.0, "shunt": 1.0},
         "varied_0.5": {"varied": 0.5}, "varied_1": {"varied": 1.0}, "ffi_3": {"ffi": 3.0}, "ffi_6": {"ffi": 6.0}}
BASE_SCALES = (1.0, 1.1, 1.2, 1.3)
SCALES = {p: BASE_SCALES for p in PARTS} | {"drive_0.5": (1.15, 1.3, 1.5, 1.7), "drive_1": (1.2, 1.3, 1.4, 1.5, 1.7),
                                             "conductance_0.5": (1.3, 1.5, 1.7, 1.9), "conductance_1": (1.5, 1.7, 1.9, 2.2),
                                             "varied_0.5": (0.9, 1.0, 1.1, 1.2), "varied_1": (0.9, 1.0, 1.1, 1.2)}
SMOKE_PARTS = ("control", "conductance_1", "varied_1", "ffi_6")
SEEDS = (0, 1)
PROTO = dict(warm_s=30.0, quiet_s=300.0, repeats=10, gap_s=8.0, pulse_gap_ms=10.0, stim_current=100.0, order_seed=12345)
SMOKE_PROTO = dict(warm_s=1.0, quiet_s=5.0, repeats=1, gap_s=1.0)
SMOKE_NEURONS = 400
E_REV, I_REV, V_REF = 0.0, -80.0, -65.0
BURST = dict(bin_ms=10, above_mean=5.0, min_share=0.005, merge_bins=5, min_bins=3, size_ms=250, q=10, min_bursts=5,
             n_random=3000)
WINDOW = (50, 300)
BINS = (0, 14, 50, 100, 300, 1000)
GATE = dict(spont_per_min=(0.5, 4.0), small=0.01, small_max=0.11, big=(0.04, 0.08), rise_min=0.2, big_max=0.95,
            early_ratio=1.5, hold_min=1.0)


class Group(OrganoidCulture):
    def _make_well(self, seed: int, k: int) -> dict:
        return super()._make_well(self.cfg.seed, k)

    def set_parts(self, arms: list[dict], scales: list[float]) -> None:
        n, wells, dev = self.n_per_well, self.cfg.wells, self.device
        per = lambda key, d=0.0: torch.tensor([a.get(key, d) for a in arms], device=dev).repeat_interleave(n)  # noqa: E731
        self.drive, self.shunt, self.ffi = per("drive"), per("shunt"), [a.get("ffi", 1.0) for a in arms]
        z = torch.randn(n, generator=torch.Generator(device="cpu").manual_seed(self.cfg.seed + 31337)).to(dev).repeat(wells)
        sd = per("varied")
        self.gain = torch.exp(sd * z - sd * sd / 2)
        scale = torch.tensor(scales, device=dev).repeat_interleave(n)
        self.w = torch.where(self.syn_exc, self.w * scale[self.pre], self.w)

    def substep(self, i_ext: torch.Tensor | None = None) -> torch.Tensor:
        cfg, dt, g = self.cfg, self.cfg.dt_ms, self.torch_gen
        k = cfg.delay_buckets + 1
        A = self._delivery_matrix()
        slots = [(self.head - d + 1) % k for d in range(1, cfg.delay_buckets + 1)]
        out = (A @ self.history[slots].reshape(-1, 1)).squeeze(1)
        self.i_exc += out[: self.n]
        self.i_inh += out[self.n :]
        if cfg.nmda_ratio:
            self.i_nmda += cfg.nmda_ratio * out[: self.n]
        fe = 1.0 + self.drive * ((E_REV - self.v).clamp_min(0.0) / (E_REV - V_REF) - 1.0)
        fi = 1.0 + self.shunt * ((self.v - I_REV).clamp_min(0.0) / (V_REF - I_REV) - 1.0)
        bg = torch.rand(self.n, generator=g, device=self.device) < cfg.background_rate_hz * dt * 1e-3
        current = ((self.gain * self.i_exc + cfg.background_w * bg) * fe - self.i_inh * fi
                   + self.noise_scale * torch.randn(self.n, generator=g, device=self.device) + self.excitability)
        if cfg.nmda_ratio:
            mg_block = 1.0 / (1.0 + (cfg.mg_mM / 3.57) * torch.exp(-0.062 * self.v))
            current = current + mg_block * self.gain * self.i_nmda * fe
        if cfg.adapt_inc:
            current = current - self.i_adapt
        if i_ext is not None:
            current = current + i_ext
        v, u = self.v, self.u
        for _ in range(2):
            v = v + (dt / 2) * (0.04 * v * v + 5 * v + 140 - u + current)
        u = u + dt * self.a * (self.b * v - u)
        spikes = (v >= 30.0) & self.alive
        self.v, self.u = torch.where(spikes, self.c, v), torch.where(spikes, u + self.d, u)
        self.i_exc *= math.exp(-dt / cfg.tau_exc_ms)
        self.i_inh *= math.exp(-dt / cfg.tau_inh_ms)
        if cfg.nmda_ratio:
            self.i_nmda *= math.exp(-dt / cfg.tau_nmda_ms)
        if cfg.adapt_inc:
            self.i_adapt = self.i_adapt * math.exp(-dt / cfg.tau_adapt_ms) + cfg.adapt_inc * spikes
        if cfg.stf_tau_ms:
            uf = cfg.stp_u + (self.stp_uf - cfg.stp_u) * math.exp(-dt / cfg.stf_tau_ms)
            efficacy = uf * self.stp_x * spikes
            self.stp_uf = torch.where(spikes, uf + cfg.stp_u * (1.0 - uf), uf)
        else:
            efficacy = cfg.stp_u * self.stp_x * spikes
        self.stp_x = self.stp_x - efficacy
        self.stp_x = self.stp_x + (1 - self.stp_x) * (dt / cfg.stp_tau_rec_ms)
        self.head = (self.head + 1) % k
        self.history[self.head] = efficacy / cfg.stp_u
        self.t_ms += dt
        return spikes


def base_params() -> dict:
    return G.pretest_params(G.IGNITE_ARM, dict(D.candidates(False))[S.BASE])


def group_config(params: dict, seed: int, wells: int, smoke: bool):
    culture, _ = F.configs_of(params)
    n = SMOKE_NEURONS if smoke else int(round(culture["n_neurons"] / GROUPS))
    radius = culture["radius_um"] * math.sqrt(n / culture["n_neurons"])
    keep = {k: v for k, v in culture.items() if k not in ("groups", "group_link", "group_gap_um", "n_neurons", "radius_um")}
    return make_config("fs_organoid", seed=seed, wells=wells, n_neurons=n, radius_um=radius, groups=1, **keep)


def arm_list(smoke: bool) -> list[tuple[str, dict, float]]:
    parts = SMOKE_PARTS if smoke else tuple(PARTS)
    return [(p, PARTS[p], s) for p in parts for s in ((1.0,) if smoke else SCALES[p])]


def schedule(pz: dict) -> list[float]:
    ks = [k for k in KICKS for _ in range(pz["repeats"])]
    return [ks[i] for i in np.random.default_rng(pz["order_seed"]).permutation(len(ks))]


def kicked(c: Group, f: float, rng: np.random.Generator) -> torch.Tensor:
    n, ne = c.n_per_well, c.n_exc
    idx = []
    for w in range(c.cfg.wells):
        e = rng.choice(ne, int(round(f * ne)), replace=False)
        i = ne + rng.choice(n - ne, int(round(min(1.0, c.ffi[w] * f) * (n - ne))), replace=False)
        idx.append(w * n + np.r_[e, i])
    return torch.from_numpy(np.concatenate(idx)).to(c.device)


def run_phase(c: Group, ms: float, g, stem: str, phase: str, kicks: list | None = None, pz: dict | None = None,
              rng=None) -> np.ndarray:
    steps = int(round(ms / c.cfg.dt_ms))
    per_ms = int(round(1.0 / c.cfg.dt_ms))
    buf = torch.zeros(steps, c.cfg.wells, dtype=torch.int32, device=c.device)
    pulse, current = {}, None
    if kicks:
        gap, second = int(round(pz["gap_s"] * 1000 / c.cfg.dt_ms)), int(round(pz["pulse_gap_ms"] / c.cfg.dt_ms))
        for j, f in enumerate(kicks):
            idx = kicked(c, f, rng)
            pulse[j * gap] = pulse[j * gap + second] = idx
    for s in range(steps):
        if s in pulse:
            current = torch.zeros(c.n, device=c.device)
            current[pulse[s]] = pz["stim_current"]
        spikes = c.substep(current)
        current = None
        buf[s] = spikes.view(c.cfg.wells, c.n_per_well)[:, : c.n_exc].sum(1)
        if s % 2000 == 0:
            if clv.stop_requested():
                raise clv.Stopped(f"{stem} in {phase} at step {s}/{steps}")
            if g.due():
                g.check(bool(torch.isfinite(c.v).all()), "culture.v has NaN/Inf")
                g.beat(s, steps, phase=phase)
    return buf.view(-1, per_ms, c.cfg.wells).sum(1).cpu().numpy()


def pop_bursts(counts_ms: np.ndarray, n_exc: int, b=BURST) -> list[tuple[int, int]]:
    k = len(counts_ms) // b["bin_ms"]
    c = counts_ms[: k * b["bin_ms"]].reshape(k, b["bin_ms"]).sum(1)
    thr = max(b["above_mean"] * c.mean(), b["min_share"] * n_exc)
    edges = np.diff(np.r_[0, (c >= thr).astype(int), 0])
    runs = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))
    merged = []
    for s, e in runs:
        if merged and s - merged[-1][1] < b["merge_bins"]:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return [(s * b["bin_ms"], e * b["bin_ms"]) for s, e in merged if e - s >= b["min_bins"]]


def window_sum(cum: np.ndarray, t: np.ndarray, a: int, z: int) -> np.ndarray:
    hi = np.minimum(t + z, len(cum) - 1)
    lo = np.minimum(t + a, len(cum) - 1)
    return cum[hi] - cum[lo]


def well_reading(quiet: np.ndarray, kicks: np.ndarray, kick_t: np.ndarray, sizes: list[float], n_exc: int,
                 seed: int, b=BURST) -> dict:
    bursts = pop_bursts(quiet, n_exc, b)
    minutes = len(quiet) / 60000.0
    k = len(quiet) // b["bin_ms"]
    peak = quiet[: k * b["bin_ms"]].reshape(k, b["bin_ms"]).sum(1).max() / n_exc
    out = {"spont_per_min": round(len(bursts) / minutes, 3), "peak_share_10ms": round(float(peak), 3),
           "burst_ms": float(np.median([e - s for s, e in bursts])) if bursts else None}
    if len(bursts) < b["min_bursts"]:
        return out | {"scored": False}
    cq = np.r_[0, np.cumsum(quiet)]
    thr = float(np.percentile(window_sum(cq, np.array([s for s, _ in bursts]), 0, b["size_ms"]), b["q"]))
    rnd = np.random.default_rng(seed).integers(2000, len(quiet) - 2000, b["n_random"])
    ck = np.r_[0, np.cumsum(kicks)]
    late = window_sum(ck, kick_t, *WINDOW)
    rate = np.stack([window_sum(ck, kick_t, a, z) / (z - a) for a, z in zip(BINS[:-1], BINS[1:])], 1) / (max(thr, 1.0) / b["size_ms"])
    hit = late >= thr
    q = np.array(sizes)
    by = {}
    for f in KICKS:
        s = q == f
        by[str(f)] = {"hit": [int(hit[s].sum()), int(s.sum())], "rate_sum": rate[s].sum(0).round(3).tolist(),
                      "hit_rate_sum": rate[s & hit].sum(0).round(3).tolist(), "spikes_0_14": int(window_sum(ck, kick_t[s], 0, 14).sum())}
    return out | {"scored": True, "threshold": thr, "random": round(float(np.mean(window_sum(cq, rnd, *WINDOW) >= thr)), 4),
                  "by_kick": by}


def job_run(job) -> dict:
    name, params, seed, pz, smoke, out = job
    stem = job_key(name, {"params": params, "seed": seed, "proto": pz, "smoke": smoke})
    t_wall, g = time.time(), Guard(f"{name}_s{seed}", out)
    arms = arm_list(smoke)
    c = Group(group_config(params, seed, len(arms), smoke))
    c.set_parts([a for _, a, _ in arms], [s for _, _, s in arms])
    rng = np.random.default_rng([seed, 7])
    run_phase(c, pz["warm_s"] * 1000, g, stem, "warm")
    quiet = run_phase(c, pz["quiet_s"] * 1000, g, stem, "quiet")
    sizes = schedule(pz)
    kicks = run_phase(c, len(sizes) * pz["gap_s"] * 1000, g, stem, "kicks", sizes, pz, rng)
    kick_t = np.arange(len(sizes)) * int(pz["gap_s"] * 1000)
    wells = [{"part": p, "scale": s} | well_reading(quiet[:, w], kicks[:, w], kick_t, sizes, c.n_exc, seed)
             for w, (p, _, s) in enumerate(arms)]
    row = {"name": name, "key": stem, "seed": seed, "params": params, "proto": pz, "n_per_group": c.n_per_well,
           "n_exc": c.n_exc, "wells": wells, "wall_s": round(time.time() - t_wall, 1)}
    p = out / "jobs" / f"{stem}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.with_suffix(".tmp").write_text(json.dumps(row))
    p.with_suffix(".tmp").replace(p)
    g.beat(1, 1, force=True, wall_s=row["wall_s"])
    return row


def pooled(wells: list[dict]) -> dict:
    scored = [w for w in wells if w.get("scored")]
    out = {"spont_per_min": [w["spont_per_min"] for w in wells], "burst_ms": [w["burst_ms"] for w in wells],
           "peak_share_10ms": [w["peak_share_10ms"] for w in wells],
           "scored": len(scored), "random": [w["random"] for w in scored]}
    if len(scored) < len(wells):
        return out | {"checks": {"spont": False}, "passes": False}
    share, early, hold, direct = {}, {}, None, {}
    for f in KICKS:
        k = str(f)
        hits = sum(w["by_kick"][k]["hit"][0] for w in scored)
        n = sum(w["by_kick"][k]["hit"][1] for w in scored)
        share[k] = [hits, n, round(hits / n, 3)]
        early[k] = round(sum(w["by_kick"][k]["rate_sum"][1] for w in scored) / n, 3)
        direct[k] = round(sum(w["by_kick"][k]["spikes_0_14"] for w in scored) / n, 1)
    big = [str(f) for f in GATE["big"]]
    hit_n = sum(w["by_kick"][k]["hit"][0] for w in scored for k in share if float(k) >= 0.02)
    if hit_n:
        hold = round(sum(w["by_kick"][k]["hit_rate_sum"][4] for w in scored for k in share if float(k) >= 0.02) / hit_n, 3)
    small, big_share = share[str(GATE["small"])][2], float(np.mean([share[k][2] for k in big]))
    checks = {"spont": all(GATE["spont_per_min"][0] <= w["spont_per_min"] <= GATE["spont_per_min"][1] for w in wells),
              "small": small <= GATE["small_max"],
              "rise": GATE["rise_min"] <= big_share - small and big_share <= GATE["big_max"],
              "early": early[big[-1]] >= GATE["early_ratio"] * early[str(GATE["small"])],
              "hold": hold is not None and hold >= GATE["hold_min"]}
    return out | {"share": share, "early_14_50": early, "spikes_0_14_per_kick": direct, "hold_300_1000": hold,
                  "checks": checks, "passes": all(checks.values())}


def reading(rows: list[dict]) -> dict:
    arms = {}
    for r in rows:
        for w in r["wells"]:
            arms.setdefault(f"{w['part']}@{w['scale']}", []).append(w)
    out = {a: pooled(ws) for a, ws in arms.items()}
    scored = sorted((float(a.split("@")[1]), a) for a, v in out.items() if a.split("@")[0] == "control" and "share" in v)
    control = scored[0][1] if scored else None
    faithful = bool(control and out[control]["share"][str(GATE["small"])][2] > GATE["small_max"])
    return {"arms": out, "control": control, "control_fails_small": faithful,
            "passing": sorted(a for a, v in out.items() if v["passes"]),
            "by_part": {p: sorted((a for a, v in out.items() if a.split("@")[0] == p),
                                  key=lambda a: -sum(out[a]["checks"].values()))[:1] for p in PARTS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/group_screen")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    import faulthandler

    faulthandler.register(signal.SIGUSR1)
    torch.set_num_threads(4)
    out = Path(a.out) / "smoke" if a.smoke else Path(a.out)
    if a.smoke and not a.score_only:
        shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    pz = PROTO | SMOKE_PROTO if a.smoke else dict(PROTO)
    params = base_params()
    seeds = SEEDS[:1] if a.smoke else SEEDS
    jobs = [("group", params, s, pz, a.smoke, out) for s in seeds]
    print(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": a.smoke, "workers": a.workers,
                      "wells": len(arm_list(a.smoke))}), flush=True)
    path = lambda j: out / "jobs" / f"{job_key(j[0], {'params': j[1], 'seed': j[2], 'proto': j[3], 'smoke': j[4]})}.json"  # noqa: E731
    if not a.score_only:
        todo = [j for j in jobs if not path(j).exists()]
        if todo:
            res = clv.pool_map(_job_safe, todo, min(a.workers, len(todo)), 4)
            stopped = [r["stopped"] for r in res if "stopped" in r]
            if stopped:
                print(json.dumps({"stopped": len(stopped), "first": stopped[0]}), flush=True)
                raise SystemExit(0)
    rows = [json.loads(path(j).read_text()) for j in jobs if path(j).exists()]
    res = {"proto": pz, "params": params, "parts": PARTS, "scales": SCALES, "reversal_mv": [E_REV, I_REV, V_REF], "kicks": KICKS, "gate": GATE, "burst": BURST,
           "seeds": list(seeds), "n_per_group": rows[0]["n_per_group"] if rows else None,
           "wall_s": [r["wall_s"] for r in rows], "reading": reading(rows)}
    (out / "group_screen.json").write_text(json.dumps(res, indent=1, default=str))
    r = res["reading"]
    print(json.dumps({"control_fails_small": r["control_fails_small"], "passing": r["passing"], "by_part": r["by_part"]},
                     indent=1), flush=True)


def _job_safe(job):
    try:
        return job_run(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


if __name__ == "__main__":
    main()
