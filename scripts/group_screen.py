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
import burst_readiness as BRD  # noqa: E402
import closed_loop_vestibular as clv  # noqa: E402
import drift_organoid as D  # noqa: E402
import fit_organoid as F  # noqa: E402
import burst_rise as BR  # noqa: E402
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


def grid(lo: float, hi: float, n: int = 10) -> tuple:
    return tuple(round(float(x), 3) for x in np.geomspace(lo, hi, n))


SLOW_PARTS = {"control": {}, "nmda_x2": {"nmda": 2.0}, "nmda_x4": {"nmda": 4.0}, "nmda_x8": {"nmda": 8.0},
              "nmda_x4_conductance_1": {"nmda": 4.0, "drive": 1.0, "shunt": 1.0}}
PILOT_SCALES = {"control": (1.0, 1.05, 1.1, 1.15, 1.2), "nmda_x2": grid(0.6, 1.5), "nmda_x4": grid(0.4, 1.4),
                "nmda_x8": grid(0.3, 1.3), "nmda_x4_conductance_1": grid(0.8, 2.4)}
SMOKE_SLOW = ("control", "nmda_x4", "nmda_x4_conductance_1")
PILOT = dict(warm_s=30.0, quiet_s=120.0)
SMOKE_PILOT = dict(warm_s=1.0, quiet_s=5.0)
PICK = dict(min_per_min=0.5, n=4)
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
SLOW_GATE = GATE | dict(climb_min_ms=33.0, tail_min=0.2, tail_ms=(100.0, 300.0))
SLOW_POOL_MS = 30000.0
EPI_PARTS = {"control": {}, "facil_2.5s": {"stf_ms": 2500.0}, "facil_5s": {"stf_ms": 5000.0}, "facil_10s": {"stf_ms": 10000.0},
             "slow_adapt_x1": {"slow_ms": SLOW_POOL_MS, "slow_x": 1.0}, "slow_adapt_x3": {"slow_ms": SLOW_POOL_MS, "slow_x": 3.0},
             "facil_5s_slow_x1": {"stf_ms": 5000.0, "slow_ms": SLOW_POOL_MS, "slow_x": 1.0},
             "facil_5s_slow_x3": {"stf_ms": 5000.0, "slow_ms": SLOW_POOL_MS, "slow_x": 3.0}}
EPI_PILOT_SCALES = {"control": (1.0, 1.05, 1.1, 1.15, 1.2), "facil_2.5s": grid(0.5, 1.3), "facil_5s": grid(0.5, 1.3),
                    "facil_10s": grid(0.5, 1.3), "slow_adapt_x1": grid(0.95, 1.8), "slow_adapt_x3": grid(0.95, 1.8),
                    "facil_5s_slow_x1": grid(0.6, 1.6), "facil_5s_slow_x3": grid(0.6, 1.6)}
SMOKE_EPI = ("control", "facil_5s", "facil_5s_slow_x3")
EPI_PILOT = dict(warm_s=180.0, quiet_s=120.0)
EPI_PICK = dict(min_per_min=0.5, n=3)
EPI_PROTO = PROTO | dict(warm_s=180.0, quiet_s=1200.0, shape=True, episodes=True)
EPI_GATE = dict(short=(0.45, 0.70), early_bin=(0.0, 10.5), early_min=1.3, late_bins=((20.5, 40.5), (40.5, 80.5)), late_max=0.85,
                median_s=(4.5, 20.5))
MERGE_S = (0.3, 0.5, 1.0, 2.0)
TRACE_ARMS = (("control", {}, 1.1), ("control", {}, 1.15), ("facil_5s", {"stf_ms": 5000.0}, 1.169))
TRACE = dict(seed=0, warm_s=180.0, quiet_s=900.0, sample_ms=10, merge_s=0.5, after_s=10.0, step_s=0.1, rested_after_s=10.0,
             rested_before_s=2.0, recover=0.9, holder_min_s=2.0, ruled_out_s=0.5)
SMOKE_TRACE = dict(warm_s=1.0, quiet_s=5.0)
TRACE_VARS = ("adapt_e", "adapt_i", "store_e", "store_i", "facil_e", "facil_i", "exc_in_e", "inh_in_e", "nmda_in_e", "v_e")
ADAPT_PARTS = {"control": {}, "adapt_e_1s": {"adapt_e_ms": 1000.0}, "adapt_e_0.5s": {"adapt_e_ms": 500.0},
               "adapt_e_half": {"adapt_e_x": 0.5}, "adapt_e_off": {"adapt_e_x": 0.0}}
ADAPT_SCALES = (1.1, 1.15, 1.2)
ADAPT_SEEDS = (0, 1, 2, 3)
ADAPT_PROTO = dict(warm_s=180.0, quiet_s=1200.0, trace=True)
SMOKE_ADAPT = ("control", "adapt_e_off")
ADAPT_RULE = dict(merge_s=0.5, edges_s=(0.5, 3.5, 10.5), quiet_max=0.7, lifted_min=0.8, lifted_events=5, min_silences=30,
                  fast=("adapt_e_0.5s", "adapt_e_off"), order=("control", "adapt_e_1s", "adapt_e_0.5s"))
COMBO_PARTS = {"control": {}, "adapt_e_0.5s": {"adapt_e_ms": 500.0}, "facil_10s": {"stf_ms": 10000.0},
               "adapt_e_0.5s_facil_5s": {"adapt_e_ms": 500.0, "stf_ms": 5000.0},
               "adapt_e_0.5s_facil_10s": {"adapt_e_ms": 500.0, "stf_ms": 10000.0}}
COMBO_PROTO = PROTO | dict(warm_s=180.0, quiet_s=1200.0, shape=True, trace=True)
SMOKE_COMBO = ("control", "adapt_e_0.5s_facil_10s")
COMBO_RULE = dict(merge_s=0.5, edges_s=(0.5, 3.5, 10.5), early_min=0.8, late_min=1.5, min_silences=30,
                  combos=("adapt_e_0.5s_facil_5s", "adapt_e_0.5s_facil_10s"))
LOWERS = {"adapt_e": 1, "adapt_i": -1, "store_e": -1, "store_i": 1, "facil_e": -1, "facil_i": 1, "exc_in_e": -1, "inh_in_e": 1,
          "nmda_in_e": -1, "v_e": -1}


class Group(OrganoidCulture):
    def _make_well(self, seed: int, k: int) -> dict:
        return super()._make_well(self.cfg.seed, k)

    def set_parts(self, arms: list[dict], scales: list[float]) -> None:
        n, wells, dev = self.n_per_well, self.cfg.wells, self.device
        per = lambda key, d=0.0: torch.tensor([a.get(key, d) for a in arms], device=dev).repeat_interleave(n)  # noqa: E731
        self.drive, self.shunt, self.ffi = per("drive"), per("shunt"), [a.get("ffi", 1.0) for a in arms]
        self.nmda_m = per("nmda", 1.0)
        z = torch.randn(n, generator=torch.Generator(device="cpu").manual_seed(self.cfg.seed + 31337)).to(dev).repeat(wells)
        sd = per("varied")
        self.gain = torch.exp(sd * z - sd * sd / 2)
        scale = torch.tensor(scales, device=dev).repeat_interleave(n)
        self.w = torch.where(self.syn_exc, self.w * scale[self.pre], self.w)
        cfg, each = self.cfg, lambda xs: torch.tensor(xs, device=dev).repeat_interleave(n)  # noqa: E731
        self.stf_decay = (each([math.exp(-cfg.dt_ms / a.get("stf_ms", cfg.stf_tau_ms)) for a in arms])
                          if any("stf_ms" in a for a in arms) else None)
        self.adapt_decay = self.adapt_step = None
        if any("adapt_e_ms" in a or "adapt_e_x" in a for a in arms):
            ne, ni = self.n_exc, n - self.n_exc
            two = lambda es, is_: torch.cat([torch.tensor([x] * ne + [y] * ni) for x, y in zip(es, is_)]).to(dev)  # noqa: E731
            base_d = math.exp(-cfg.dt_ms / cfg.tau_adapt_ms)
            self.adapt_decay = two([math.exp(-cfg.dt_ms / a.get("adapt_e_ms", cfg.tau_adapt_ms)) for a in arms], [base_d] * wells)
            self.adapt_step = two([cfg.adapt_inc * a.get("adapt_e_x", 1.0) for a in arms], [cfg.adapt_inc] * wells)
        self.slow_inc = self.slow_decay = None
        if any("slow_ms" in a for a in arms):
            total = cfg.adapt_inc * cfg.tau_adapt_ms
            self.slow_decay = each([math.exp(-cfg.dt_ms / a.get("slow_ms", SLOW_POOL_MS)) for a in arms])
            self.slow_inc = each([a.get("slow_x", 0.0) * total / a.get("slow_ms", SLOW_POOL_MS) for a in arms])
            self.i_slow = torch.zeros(self.n, device=dev)

    def substep(self, i_ext: torch.Tensor | None = None) -> torch.Tensor:
        cfg, dt, g = self.cfg, self.cfg.dt_ms, self.torch_gen
        k = cfg.delay_buckets + 1
        A = self._delivery_matrix()
        slots = [(self.head - d + 1) % k for d in range(1, cfg.delay_buckets + 1)]
        out = (A @ self.history[slots].reshape(-1, 1)).squeeze(1)
        self.i_exc += out[: self.n]
        self.i_inh += out[self.n :]
        if cfg.nmda_ratio:
            self.i_nmda += cfg.nmda_ratio * self.nmda_m * out[: self.n]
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
        if self.slow_inc is not None:
            current = current - self.i_slow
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
        if cfg.adapt_inc and self.adapt_step is not None:
            self.i_adapt = self.i_adapt * self.adapt_decay + self.adapt_step * spikes
        elif cfg.adapt_inc:
            self.i_adapt = self.i_adapt * math.exp(-dt / cfg.tau_adapt_ms) + cfg.adapt_inc * spikes
        if self.slow_inc is not None:
            self.i_slow = self.i_slow * self.slow_decay + self.slow_inc * spikes
        if cfg.stf_tau_ms:
            decay = math.exp(-dt / cfg.stf_tau_ms) if self.stf_decay is None else self.stf_decay
            uf = cfg.stp_u + (self.stp_uf - cfg.stp_u) * decay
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


def slow_arms(smoke: bool, scales: dict, parts=SLOW_PARTS, smoke_parts=SMOKE_SLOW) -> list[tuple[str, dict, float]]:
    return [(p, parts[p], s) for p in (smoke_parts if smoke else tuple(parts)) for s in (scales[p][:1] if smoke else scales[p])]


def picked(pilot: dict, pk=PICK, parts=SLOW_PARTS) -> dict:
    out = {}
    for p in parts:
        ok = sorted(float(a.split("@")[1]) for a, v in pilot.items()
                    if a.split("@")[0] == p and min(v["spont_per_min"]) >= pk["min_per_min"])
        out[p] = tuple(ok[: pk["n"]])
    return out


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
              rng=None, on_step=None) -> np.ndarray:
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
        if on_step is not None:
            on_step(spikes)
        buf[s] = spikes.view(c.cfg.wells, c.n_per_well)[:, : c.n_exc].sum(1)
        if s % 2000 == 0:
            if clv.stop_requested():
                raise clv.Stopped(f"{stem} in {phase} at step {s}/{steps}")
            if g.due():
                g.check(bool(torch.isfinite(c.v).all()), "culture.v has NaN/Inf")
                g.beat(s, steps, phase=phase)
    return buf.view(-1, per_ms, c.cfg.wells).sum(1).cpu().numpy()


def sample(c: Group) -> torch.Tensor:
    w, n, ne = c.cfg.wells, c.n_per_well, c.n_exc
    e = lambda x: x.view(w, n)[:, :ne].mean(1)  # noqa: E731
    i = lambda x: x.view(w, n)[:, ne:].mean(1)  # noqa: E731
    return torch.stack([e(c.i_adapt), i(c.i_adapt), e(c.stp_x), i(c.stp_x), e(c.stp_uf), i(c.stp_uf), e(c.i_exc), e(c.i_inh),
                        e(c.i_nmda), e(c.v)], 1)


def trace_phase(c: Group, ms: float, g, stem: str, t=TRACE, on_step=None) -> tuple:
    steps = int(round(ms / c.cfg.dt_ms))
    per_ms, per_s = int(round(1.0 / c.cfg.dt_ms)), int(round(t["sample_ms"] / c.cfg.dt_ms))
    w, n, ne = c.cfg.wells, c.n_per_well, c.n_exc
    ce = torch.zeros(steps, w, dtype=torch.int32, device=c.device)
    ci = torch.zeros(steps, w, dtype=torch.int32, device=c.device)
    st = torch.zeros(steps // per_s, w, len(TRACE_VARS), device=c.device)
    for s_ in range(steps):
        sp = c.substep()
        if on_step is not None:
            on_step(sp)
        sp = sp.view(w, n)
        ce[s_], ci[s_] = sp[:, :ne].sum(1), sp[:, ne:].sum(1)
        if (s_ + 1) % per_s == 0:
            st[s_ // per_s] = sample(c)
        if s_ % 2000 == 0:
            if clv.stop_requested():
                raise clv.Stopped(f"{stem} in trace at step {s_}/{steps}")
            if g.due():
                g.check(bool(torch.isfinite(c.v).all()), "culture.v has NaN/Inf")
                g.beat(s_, steps, phase="trace")
    return (ce.view(-1, per_ms, w).sum(1).cpu().numpy(), ci.view(-1, per_ms, w).sum(1).cpu().numpy(), st.cpu().numpy())


def recovery_s(traj: np.ndarray, rested: float, step_s: float, frac: float) -> float | None:
    dev = traj - rested
    if not np.isfinite(dev[0]) or dev[0] == 0:
        return None
    left = np.flatnonzero(np.isfinite(dev) & (dev / dev[0] <= 1.0 - frac))
    return round(float(left[0] * step_s), 2) if len(left) else None


def post_burst(ce_ms: np.ndarray, ci_ms: np.ndarray, st: np.ndarray, n_exc: int, quiet_s: float, t=TRACE) -> dict:
    rec = BRD.merge_record(BRD.episode_record({"quiet_bursts": quiet_bursts(ce_ms, n_exc)}, quiet_s), t["merge_s"])
    k = int(round(t["step_s"] * 1000 / t["sample_ms"]))
    m = st.shape[0] // k
    sv = st[: m * k].reshape(m, k, -1).mean(1)
    pe = ce_ms[: m * k * t["sample_ms"]].reshape(m, -1).sum(1) / t["step_s"]
    pi = ci_ms[: m * k * t["sample_ms"]].reshape(m, -1).sum(1) / t["step_s"]
    tt = (np.arange(m) + 0.5) * t["step_s"]
    st_, en_ = rec["st"], rec["en"]
    calm = np.ones(m, bool)
    for a, z in zip(st_, en_):
        calm &= ~((tt > a - t["rested_before_s"]) & (tt < z + t["rested_after_s"]))
    h = int(round(t["after_s"] / t["step_s"]))
    rows, re_, ri_ = [], [], []
    for j, z in enumerate(en_):
        i0 = int(np.ceil(z / t["step_s"]))
        if i0 + h > m:
            break
        stop = int(np.floor(st_[j + 1] / t["step_s"])) if j + 1 < len(st_) else m
        mask = np.arange(i0, i0 + h) < stop
        rows.append(np.where(mask[:, None], sv[i0:i0 + h], np.nan))
        re_.append(np.where(mask, pe[i0:i0 + h], np.nan))
        ri_.append(np.where(mask, pi[i0:i0 + h], np.nan))
    out = {"bursts": int(len(st_)), "scored": len(rows), "rested_samples": int(calm.sum()),
           "silences_under_3_5_s": int(np.sum(st_[1:] - en_[:-1] < 3.5)), "silences": int(max(len(st_) - 1, 0))}
    if not rows or not calm.any():
        return out
    traj = np.nanmean(np.stack(rows), 0)
    rested = sv[calm].mean(0)
    v = {}
    for q, name in enumerate(TRACE_VARS):
        r = recovery_s(traj[:, q], float(rested[q]), t["step_s"], t["recover"])
        lowers = bool(np.sign(traj[0, q] - rested[q]) == LOWERS[name])
        v[name] = {"rested": round(float(rested[q]), 4), "at_end": round(float(traj[0, q]), 4), "recovery_s": r, "lowers": lowers,
                   "holder": bool(lowers and (r is None or r >= t["holder_min_s"])),
                   "ruled_out": bool(not lowers or (r is not None and r <= t["ruled_out_s"])),
                   "trace": [round(float(x), 4) for x in traj[::5, q]]}
    rate = lambda x: [round(float(y), 1) for y in np.nanmean(np.stack(x), 0)[::5]]  # noqa: E731
    return out | {"vars": v, "e_spikes_per_s": rate(re_), "i_spikes_per_s": rate(ri_),
                  "rested_e_per_s": round(float(pe[calm].mean()), 1), "rested_i_per_s": round(float(pi[calm].mean()), 1),
                  "holders": [q for q in TRACE_VARS if v[q]["holder"]]}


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


def quiet_bursts(quiet: np.ndarray, n_exc: int, b=BURST) -> list[list[int]]:
    cq = np.r_[0, np.cumsum(quiet)]
    return [[int(s), int(e), int(cq[e] - cq[s])] for s, e in pop_bursts(quiet, n_exc, b)]


def episode_checks(x: dict, wells: int, g=EPI_GATE) -> dict:
    if x.get("recordings_scored", 0) < wells:
        return {"bursts": False}
    ratio = {(h["from"], h["to"]): h["ratio"] for h in x["hazard"]}
    early, late = ratio[g["early_bin"]], [ratio[k] for k in g["late_bins"]]
    return {"bursts": True, "beyond_drift": x["short_gaps"]["beyond_drift"],
            "short": g["short"][0] <= x["short_gaps"]["real"] <= g["short"][1],
            "early": early is not None and early >= g["early_min"],
            "late": all(r is not None and r <= g["late_max"] for r in late),
            "median": g["median_s"][0] <= x["median_gap_s"] <= g["median_s"][1]}


def scored(recs: list[dict], src: int, wells: int, e=BRD.EPISODE, g=EPI_GATE) -> dict:
    x = BRD.episode_summary(recs, src, e)
    use = [r for r in recs if len(r["st"]) >= 3] or [{"st": np.zeros(0), "en": np.zeros(0)}]
    gaps = np.concatenate([np.diff(r["st"]) for r in use])
    x["median_gap_s"] = round(float(np.median(gaps)), 2) if len(gaps) else None
    x["burst_ms"] = BRD.quant(np.concatenate([r["en"] - r["st"] for r in use]) * 1000.0)
    x["checks"] = episode_checks(x, wells, g)
    return x | {"passes": all(x["checks"].values())}


def episode_reading(rows: list[dict], quiet_s: float, e=BRD.EPISODE, g=EPI_GATE, merge_s: float = 0.0) -> dict:
    arms = {}
    for r in rows:
        for w in r["wells"]:
            arms.setdefault(f"{w['part']}@{w['scale']}", []).append(BRD.merge_record(BRD.episode_record(w, quiet_s), merge_s))
    out = {a: scored(arms[a], i, len(arms[a]), e, g) for i, a in enumerate(sorted(arms))}
    return {"arms": out, "passing": sorted(a for a, v in out.items() if v["passes"])}


def brief(x: dict) -> dict:
    if not x.get("recordings"):
        return {"bursts": 0, "checks": x["checks"], "passes": False}
    return {"bursts": x["bursts"], "short_gaps": x["short_gaps"], "hazard": [h["ratio"] for h in x["hazard"]],
            "median_gap_s": x["median_gap_s"], "burst_ms": x["burst_ms"], "checks": x["checks"], "passes": x["passes"]}


def merged_readings(rows: list[dict], quiet_s: float, real: dict, cuts=MERGE_S) -> dict:
    out = {}
    for s in cuts:
        rd = episode_reading(rows, quiet_s, merge_s=s)
        ref = {k: brief(scored([BRD.merge_record(r, s) for r in v], i, 1)) for i, (k, v) in enumerate(real.items())}
        out[str(s)] = {"real": ref, "arms": {a: brief(v) for a, v in rd["arms"].items()}, "passing": rd["passing"]}
    return out


def window_sum(cum: np.ndarray, t: np.ndarray, a: int, z: int) -> np.ndarray:
    hi = np.minimum(t + z, len(cum) - 1)
    lo = np.minimum(t + a, len(cum) - 1)
    return cum[hi] - cum[lo]


def spont_reading(quiet: np.ndarray, n_exc: int, shape: bool = False, b=BURST) -> tuple[dict, list]:
    bursts = pop_bursts(quiet, n_exc, b)
    minutes = len(quiet) / 60000.0
    k = len(quiet) // b["bin_ms"]
    peak = quiet[: k * b["bin_ms"]].reshape(k, b["bin_ms"]).sum(1).max() / n_exc
    out = {"spont_per_min": round(len(bursts) / minutes, 3), "peak_share_10ms": round(float(peak), 3),
           "burst_ms": float(np.median([e - s for s, e in bursts])) if bursts else None}
    if shape:
        r = BR.rise(BR.cum_counts(quiet), [(float(s), float(e)) for s, e in bursts])
        out |= {"climb_ms": r["rise_10_90_ms"], "shape_n": len(r["shapes"]),
                "shape_sum": np.sum(r["shapes"], 0).round(4).tolist() if r["shapes"] else None}
    return out, bursts


def well_reading(quiet: np.ndarray, kicks: np.ndarray, kick_t: np.ndarray, sizes: list[float], n_exc: int,
                 seed: int, b=BURST, shape: bool = False) -> dict:
    out, bursts = spont_reading(quiet, n_exc, shape, b)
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


def stem_of(job) -> str:
    name, params, seed, pz, smoke, _, arms = job
    return job_key(name, {"params": params, "seed": seed, "proto": pz, "smoke": smoke} | ({"arms": arms} if arms else {}))


def job_run(job, on_step=None) -> dict:
    name, params, seed, pz, smoke, out, given = job
    stem = stem_of(job)
    t_wall, g = time.time(), Guard(f"{name}_s{seed}", out)
    arms = given or arm_list(smoke)
    c = Group(group_config(params, seed, len(arms), smoke))
    c.set_parts([a for _, a, _ in arms], [s for _, _, s in arms])
    rng = np.random.default_rng([seed, 7])
    run_phase(c, pz["warm_s"] * 1000, g, stem, "warm", on_step=on_step)
    if pz.get("trace"):
        quiet, ci, st = trace_phase(c, pz["quiet_s"] * 1000, g, stem, on_step=on_step)
        (out / "jobs").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "jobs" / f"{stem}.npz", ce=quiet, ci=ci, st=st)
        traced = [{"quiet_bursts": quiet_bursts(quiet[:, w], c.n_exc),
                   "post_burst": post_burst(quiet[:, w], ci[:, w], st[:, w], c.n_exc, pz["quiet_s"])} for w in range(len(arms))]
    else:
        quiet = run_phase(c, pz["quiet_s"] * 1000, g, stem, "quiet", on_step=on_step)
        traced = [{} for _ in arms]
    if pz.get("trace") and not pz.get("repeats"):
        wells = [{"part": p, "scale": s} | traced[w] for w, (p, _, s) in enumerate(arms)]
    elif pz.get("repeats"):
        sizes = schedule(pz)
        kicks = run_phase(c, len(sizes) * pz["gap_s"] * 1000, g, stem, "kicks", sizes, pz, rng, on_step)
        kick_t = np.arange(len(sizes)) * int(pz["gap_s"] * 1000)
        wells = [{"part": p, "scale": s} | well_reading(quiet[:, w], kicks[:, w], kick_t, sizes, c.n_exc, seed,
                                                        shape=bool(pz.get("shape")))
                 | ({"quiet_bursts": quiet_bursts(quiet[:, w], c.n_exc)} if pz.get("episodes") else {}) | traced[w]
                 for w, (p, _, s) in enumerate(arms)]
    else:
        wells = [{"part": p, "scale": s} | spont_reading(quiet[:, w], c.n_exc, True)[0] for w, (p, _, s) in enumerate(arms)]
    row = {"name": name, "key": stem, "seed": seed, "params": params, "proto": pz, "n_per_group": c.n_per_well,
           "n_exc": c.n_exc, "wells": wells, "wall_s": round(time.time() - t_wall, 1)}
    p = out / "jobs" / f"{stem}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.with_suffix(".tmp").write_text(json.dumps(row))
    p.with_suffix(".tmp").replace(p)
    g.beat(1, 1, force=True, wall_s=row["wall_s"])
    return row


def pooled(wells: list[dict], gate=GATE) -> dict:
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
    big = [str(f) for f in gate["big"]]
    hit_n = sum(w["by_kick"][k]["hit"][0] for w in scored for k in share if float(k) >= 0.02)
    if hit_n:
        hold = round(sum(w["by_kick"][k]["hit_rate_sum"][4] for w in scored for k in share if float(k) >= 0.02) / hit_n, 3)
    small, big_share = share[str(gate["small"])][2], float(np.mean([share[k][2] for k in big]))
    checks = {"spont": all(gate["spont_per_min"][0] <= w["spont_per_min"] <= gate["spont_per_min"][1] for w in wells),
              "small": small <= gate["small_max"],
              "rise": gate["rise_min"] <= big_share - small and big_share <= gate["big_max"],
              "early": early[big[-1]] >= gate["early_ratio"] * early[str(gate["small"])],
              "hold": hold is not None and hold >= gate["hold_min"]}
    extra = {}
    if "climb_min_ms" in gate:
        extra = shape_pooled(scored, gate)
        checks |= {"climb": extra["climb_ms"] is not None and extra["climb_ms"][1] >= gate["climb_min_ms"],
                   "tail": extra["tail"] is not None and extra["tail"] >= gate["tail_min"]}
    return out | {"share": share, "early_14_50": early, "spikes_0_14_per_kick": direct, "hold_300_1000": hold} | extra | {
        "checks": checks, "passes": all(checks.values())}


def shape_pooled(wells: list[dict], gate=SLOW_GATE) -> dict:
    climbs = [x for w in wells for x in w["climb_ms"]]
    n = sum(w["shape_n"] for w in wells)
    if not n:
        return {"climb_ms": BR.quartiles(climbs), "tail": None, "shape": None}
    m = np.sum([w["shape_sum"] for w in wells if w["shape_n"]], 0) / n
    b, mid = BR.RISE["bin_ms"], len(m) // 2
    a, z = (mid + int(round(x / b)) for x in gate["tail_ms"])
    return {"climb_ms": BR.quartiles(climbs), "tail": round(float(m[a:z + 1].mean()), 3), "shape": m[::5].round(3).tolist()}


def reading(rows: list[dict], parts=PARTS, gate=GATE) -> dict:
    arms = {}
    for r in rows:
        for w in r["wells"]:
            arms.setdefault(f"{w['part']}@{w['scale']}", []).append(w)
    out = {a: pooled(ws, gate) for a, ws in arms.items()}
    scored = sorted((float(a.split("@")[1]), a) for a, v in out.items() if a.split("@")[0] == "control" and "share" in v)
    control = scored[0][1] if scored else None
    faithful = bool(control and out[control]["share"][str(gate["small"])][2] > gate["small_max"])
    return {"arms": out, "control": control, "control_fails_small": faithful,
            "passing": sorted(a for a, v in out.items() if v["passes"]),
            "by_part": {p: sorted((a for a, v in out.items() if a.split("@")[0] == p),
                                  key=lambda a: -sum(out[a]["checks"].values()))[:1] for p in parts}}


def pilot_reading(rows: list[dict]) -> dict:
    arms = {}
    for r in rows:
        for w in r["wells"]:
            arms.setdefault(f"{w['part']}@{w['scale']}", []).append(w)
    return {a: {"spont_per_min": [w["spont_per_min"] for w in ws], "burst_ms": [w["burst_ms"] for w in ws],
                "peak_share_10ms": [w["peak_share_10ms"] for w in ws], "climb_ms": BR.quartiles([x for w in ws for x in w["climb_ms"]])}
            for a, ws in arms.items()}


def run_all(jobs: list, workers: int, score_only: bool) -> list[dict]:
    path = lambda j: j[5] / "jobs" / f"{stem_of(j)}.json"  # noqa: E731
    if not score_only:
        todo = [j for j in jobs if not path(j).exists()]
        if todo:
            res = clv.pool_map(_job_safe, todo, min(workers, len(todo)), 4)
            stopped = [r["stopped"] for r in res if "stopped" in r]
            if stopped:
                print(json.dumps({"stopped": len(stopped), "first": stopped[0]}), flush=True)
                raise SystemExit(0)
    return [json.loads(path(j).read_text()) for j in jobs if path(j).exists()]


def slow_proto(smoke: bool) -> dict:
    return (PROTO | SMOKE_PROTO if smoke else dict(PROTO)) | {"shape": True}


def slow(out: Path, params: dict, workers: int, smoke: bool, score_only: bool) -> dict:
    ppz = PILOT | SMOKE_PILOT if smoke else dict(PILOT)
    pilot = pilot_reading(run_all([("pilot", params, SEEDS[0], ppz, smoke, out, slow_arms(smoke, PILOT_SCALES))], workers,
                                  score_only))
    scales = {p: v[:1] for p, v in PILOT_SCALES.items()} if smoke else picked(pilot)
    arms = slow_arms(smoke, scales)
    print(json.dumps({"pilot_done": time.strftime("%Y-%m-%d %H:%M:%S"), "scales": scales, "wells": len(arms)}), flush=True)
    if not arms:
        raise SystemExit("no part bursts in the pilot")
    pz = slow_proto(smoke)
    seeds = SEEDS[:1] if smoke else SEEDS
    rows = run_all([("slow", params, s_, pz, smoke, out, arms) for s_ in seeds], workers, score_only)
    return {"pilot_proto": ppz, "pilot_scales": PILOT_SCALES, "pilot": pilot, "pick": PICK, "scales": scales, "proto": pz,
            "params": params, "parts": SLOW_PARTS, "reversal_mv": [E_REV, I_REV, V_REF], "kicks": KICKS, "gate": SLOW_GATE,
            "burst": BURST, "rise": BR.RISE, "seeds": list(seeds), "n_per_group": rows[0]["n_per_group"] if rows else None,
            "wall_s": [r["wall_s"] for r in rows], "reading": reading(rows, SLOW_PARTS, SLOW_GATE)}


def episodes(out: Path, params: dict, workers: int, smoke: bool, score_only: bool) -> dict:
    ppz = EPI_PILOT | SMOKE_PILOT if smoke else dict(EPI_PILOT)
    sel = dict(parts=EPI_PARTS, smoke_parts=SMOKE_EPI)
    pilot = pilot_reading(run_all([("epi_pilot", params, SEEDS[0], ppz, smoke, out, slow_arms(smoke, EPI_PILOT_SCALES, **sel))],
                                  workers, score_only))
    scales = {p: v[:1] for p, v in EPI_PILOT_SCALES.items()} if smoke else picked(pilot, EPI_PICK, EPI_PARTS)
    arms = slow_arms(smoke, scales, **sel)
    print(json.dumps({"pilot_done": time.strftime("%Y-%m-%d %H:%M:%S"), "scales": scales, "wells": len(arms)}), flush=True)
    if not arms:
        raise SystemExit("no part bursts in the pilot")
    pz = EPI_PROTO | SMOKE_PROTO if smoke else dict(EPI_PROTO)
    seeds = SEEDS[:1] if smoke else SEEDS
    rows = run_all([("episodes", params, s_, pz, smoke, out, arms) for s_ in seeds], workers, score_only)
    return {"pilot_proto": ppz, "pilot_scales": EPI_PILOT_SCALES, "pilot": pilot, "pick": EPI_PICK, "scales": scales, "proto": pz,
            "params": params, "parts": EPI_PARTS, "slow_pool": "slow_x times the fast pool's adapt_inc x tau_adapt_ms, spread over slow_ms",
            "kicks": KICKS, "gate": SLOW_GATE, "episode_gate": EPI_GATE, "episode": BRD.EPISODE, "burst": BURST, "rise": BR.RISE,
            "seeds": list(seeds), "n_per_group": rows[0]["n_per_group"] if rows else None, "wall_s": [r["wall_s"] for r in rows],
            "reading": reading(rows, EPI_PARTS, SLOW_GATE), "episodes": episode_reading(rows, pz["quiet_s"]),
            "merged_after_run": "pieces whose silence is under each cut merged into one burst, in the model and in the real quiet "
                                "stretches alike (chosen after the run: 44-72% of the group detector's gaps were under 0.5 s, "
                                "real 3.5-3.7%)",
            "merged": merged_readings(rows, pz["quiet_s"], BRD.real_quiet()) if rows else {}}


def trace_main(out: Path, params: dict, smoke: bool, score_only: bool, t=TRACE) -> dict:
    tz = t | SMOKE_TRACE if smoke else dict(t)
    arms = TRACE_ARMS[:1] if smoke else TRACE_ARMS
    g, t_wall = Guard("trace", out), time.time()
    stem = job_key("trace", {"params": params, "trace": tz, "arms": arms, "smoke": smoke})
    raw = out / "raw.npz"
    if score_only:
        z = np.load(raw)
        if str(z["stem"]) != stem:
            raise SystemExit(f"{raw} is from other settings")
        ce, ci, st, n, ne = z["ce"], z["ci"], z["st"], int(z["n"]), int(z["ne"])
    else:
        c = Group(group_config(params, tz["seed"], len(arms), smoke))
        c.set_parts([a for _, a, _ in arms], [s_ for _, _, s_ in arms])
        run_phase(c, tz["warm_s"] * 1000, g, stem, "warm")
        ce, ci, st = trace_phase(c, tz["quiet_s"] * 1000, g, stem, tz)
        n, ne = c.n_per_well, c.n_exc
        np.savez_compressed(raw, ce=ce, ci=ci, st=st, n=n, ne=ne, stem=stem)
    wells = [{"part": p, "scale": s_} | post_burst(ce[:, w], ci[:, w], st[:, w], ne, tz["quiet_s"], tz)
             for w, (p, _, s_) in enumerate(arms)]
    g.beat(1, 1, force=True)
    return {"trace": tz, "arms": arms, "vars": TRACE_VARS, "lowers": LOWERS, "params": params, "n_per_group": n,
            "n_exc": ne, "wells": wells, "wall_s": round(time.time() - t_wall, 1)}


def adapt_arms(smoke: bool) -> list[tuple[str, dict, float]]:
    return [(p, ADAPT_PARTS[p], s_) for p in (SMOKE_ADAPT if smoke else tuple(ADAPT_PARTS))
            for s_ in (ADAPT_SCALES[:1] if smoke else ADAPT_SCALES)]


def adapt_verdict(arms: dict, r=ADAPT_RULE) -> dict:
    first = lambda a: arms[a]["window"]["bins"][0] if arms.get(a, {}).get("window", {}).get("bins") else None  # noqa: E731
    enough = {a: arms.get(a, {}).get("window", {}).get("silences", 0) >= r["min_silences"] for a in r["order"] + r["fast"]}
    if not all(enough.values()):
        return {"verdict": "too few", "enough": enough}
    ratio = {a: first(a)["ratio"] for a in enough}
    quiet = {a: ratio[a] is not None and ratio[a] <= r["quiet_max"] for a in ratio}
    lifted = {a: ratio[a] is not None and ratio[a] >= r["lifted_min"] and first(a)["bursts"] >= r["lifted_events"] for a in ratio}
    ordered = all(ratio[a] is not None and ratio[b] is not None and ratio[a] < ratio[b]
                  for a, b in zip(r["order"], r["order"][1:]))
    if not quiet["control"]:
        v = "control not quiet"
    elif all(lifted[a] for a in r["fast"]) and ordered:
        v = "excitatory adaptation holds it"
    elif all(quiet[a] for a in r["fast"]):
        v = "not excitatory adaptation"
    else:
        v = "partly"
    return {"verdict": v, "ratio_0.5_3.5": ratio, "quiet": quiet, "lifted": lifted, "ordered": ordered}


def adapt_reading(rows: list[dict], quiet_s: float, r=ADAPT_RULE) -> dict:
    arms = arm_readings(rows, quiet_s, r["merge_s"], r["edges_s"])
    return {"arms": arms, "rule": r} | adapt_verdict(arms, r)


def arm_readings(rows: list[dict], quiet_s: float, merge_s: float, edges) -> dict:
    by, rec = {}, {}
    for row in rows:
        for w in row["wells"]:
            by.setdefault(w["part"], []).append(w)
            rec.setdefault(w["part"], []).append(BRD.episode_record(w, quiet_s))
    arms = {}
    for i, (p, ws) in enumerate(by.items()):
        merged = [BRD.merge_record(x, merge_s) for x in rec[p]]
        gaps = np.concatenate([m["st"][1:] - m["en"][:-1] for m in merged])
        lens = np.concatenate([m["en"] - m["st"] for m in merged])
        pb = [w["post_burst"] for w in ws if w.get("post_burst", {}).get("vars")]
        med = lambda q: (float(np.median([x["vars"][q]["recovery_s"] for x in pb if x["vars"][q]["recovery_s"] is not None]))  # noqa: E731
                         if any(x["vars"][q]["recovery_s"] is not None for x in pb) else None)
        by_scale = {}
        for s_ in sorted({w["scale"] for w in ws}):
            sub = [x for x, w in zip(rec[p], ws) if w["scale"] == s_]
            x = BRD.silence_reading(sub, 100 + 10 * i + len(by_scale), merge_s, edges)
            by_scale[str(s_)] = {"silences": x.get("silences", 0), "ratio": [b["ratio"] for b in x.get("bins", [])],
                                 "bursts": [b["bursts"] for b in x.get("bins", [])],
                                 "per_min": round(float(np.mean([len(m["st"]) for m, w in zip(merged, ws) if w["scale"] == s_]))
                                                  / (quiet_s / 60), 2)}
        arms[p] = {"recordings": len(ws), "window": BRD.silence_reading(rec[p], 50 + i, merge_s, edges),
                   "bins": BRD.silence_reading(rec[p], 70 + i, merge_s, BRD.SILENCE["edges_s"]),
                   "by_scale": by_scale, "bursts_per_min": round(float(np.mean([len(m["st"]) for m in merged])) / (quiet_s / 60), 2),
                   "under_10_5_s": round(float(np.mean(gaps < 10.5)), 3) if len(gaps) else None,
                   "burst_ms": round(float(np.median(lens)) * 1000, 1) if len(lens) else None,
                   "recovery_s": {q: med(q) for q in ("adapt_e", "v_e", "store_e", "inh_in_e", "adapt_i")} if pb else {},
                   "holders": sorted({h for x in pb for h in x["holders"]})}
    return arms


def combo_arm(x: dict, r=COMBO_RULE) -> dict:
    w = x.get("window", {})
    if w.get("silences", 0) < r["min_silences"]:
        return {"verdict": "too few"}
    early, late = w["bins"]
    first = x["bins"]["bins"][0]
    out = {"early": early["ratio"], "late": late["ratio"], "late_band_hi": late["drift_band"][1],
           "at_once": first["ratio"] is not None and first["ratio"] > first["drift_band"][1]}
    rise = late["ratio"] is not None and late["ratio"] > late["drift_band"][1]
    if rise and late["ratio"] >= r["late_min"] and early["ratio"] is not None and early["ratio"] >= r["early_min"] and not out["at_once"]:
        v = "real-like"
    elif rise:
        v = "late rise"
    else:
        v = "no rise"
    return out | {"verdict": v}


def kick_share(kicks: dict, part: str, size=GATE["small"]) -> list | None:
    cells = [v["share"][str(size)] for a, v in kicks["arms"].items() if a.split("@")[0] == part and "share" in v]
    if not cells:
        return None
    hits, n = sum(c[0] for c in cells), sum(c[1] for c in cells)
    return [hits, n, round(hits / n, 3)]


def combo_reading(rows: list[dict], quiet_s: float, r=COMBO_RULE) -> dict:
    arms = arm_readings(rows, quiet_s, r["merge_s"], r["edges_s"])
    kicks = reading(rows, COMBO_PARTS, SLOW_GATE)
    each = {p: combo_arm(v, r) for p, v in arms.items()}
    vs = [each.get(p, {}).get("verdict") for p in r["combos"]]
    v = "real-like readiness" if "real-like" in vs else "late rise only" if "late rise" in vs else "too few" if "too few" in vs else "no rise"
    return {"arms": arms, "rule": r, "each": each, "verdict": v, "kicks": kicks,
            "kick_1pct": {p: kick_share(kicks, p) for p in arms}}


def combo_arms(smoke: bool) -> list[tuple[str, dict, float]]:
    return [(p, COMBO_PARTS[p], s_) for p in (SMOKE_COMBO if smoke else tuple(COMBO_PARTS))
            for s_ in (ADAPT_SCALES[:1] if smoke else ADAPT_SCALES)]


def combo_jobs(params: dict, pz: dict, seeds, smoke: bool, out: Path) -> list:
    return [("combo", params, s_, pz, smoke, out, combo_arms(smoke)) for s_ in seeds]


def combo(out: Path, params: dict, workers: int, smoke: bool, score_only: bool) -> dict:
    pz = COMBO_PROTO | SMOKE_PROTO if smoke else dict(COMBO_PROTO)
    seeds = ADAPT_SEEDS[:1] if smoke else ADAPT_SEEDS
    rows = run_all(combo_jobs(params, pz, seeds, smoke, out), workers, score_only)
    real = {k: BRD.silence_reading(v, i, COMBO_RULE["merge_s"], COMBO_RULE["edges_s"])
            for i, (k, v) in enumerate(BRD.real_quiet().items())} if not smoke else {}
    return {"proto": pz, "params": params, "parts": COMBO_PARTS, "scales": ADAPT_SCALES, "seeds": list(seeds), "trace": TRACE,
            "kicks": KICKS, "gate": SLOW_GATE, "burst": BURST, "episode": BRD.EPISODE,
            "n_per_group": rows[0]["n_per_group"] if rows else None, "wall_s": [r["wall_s"] for r in rows],
            "real": {k: {"silences": v.get("silences"), "ratio": [b["ratio"] for b in v.get("bins", [])],
                         "band_hi": [b["drift_band"][1] for b in v.get("bins", [])]} for k, v in real.items()},
            "reading": combo_reading(rows, pz["quiet_s"]) if rows else {}}


def adapt(out: Path, params: dict, workers: int, smoke: bool, score_only: bool) -> dict:
    pz = ADAPT_PROTO | SMOKE_TRACE if smoke else dict(ADAPT_PROTO)
    seeds = ADAPT_SEEDS[:1] if smoke else ADAPT_SEEDS
    rows = run_all([("adapt", params, s_, pz, smoke, out, adapt_arms(smoke)) for s_ in seeds], workers, score_only)
    real = {k: BRD.silence_reading(v, i, ADAPT_RULE["merge_s"], ADAPT_RULE["edges_s"])
            for i, (k, v) in enumerate(BRD.real_quiet().items())} if not smoke else {}
    return {"proto": pz, "params": params, "parts": ADAPT_PARTS, "scales": ADAPT_SCALES, "seeds": list(seeds), "trace": TRACE,
            "adapt": "per neuron: excitatory cells take adapt_e_ms (decay time) and adapt_e_x (step, x adapt_inc); inhibitory cells "
                     "keep tau_adapt_ms and adapt_inc", "burst": BURST, "episode": BRD.EPISODE,
            "n_per_group": rows[0]["n_per_group"] if rows else None, "wall_s": [r["wall_s"] for r in rows],
            "real": {k: {"silences": v.get("silences"), "ratio": [b["ratio"] for b in v.get("bins", [])]} for k, v in real.items()},
            "reading": adapt_reading(rows, pz["quiet_s"]) if rows else {}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--slow", action="store_true")
    ap.add_argument("--episodes", action="store_true")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--adapt", action="store_true")
    ap.add_argument("--combo", action="store_true")
    a = ap.parse_args()
    import faulthandler

    faulthandler.register(signal.SIGUSR1)
    torch.set_num_threads(4)
    base = Path(a.out or ("outputs/group_screen_combo" if a.combo else "outputs/group_screen_adapt" if a.adapt else "outputs/group_screen_trace" if a.trace else "outputs/group_screen_episodes" if a.episodes
                          else "outputs/group_screen_slow" if a.slow else "outputs/group_screen"))
    out = base / "smoke" if a.smoke else base
    if a.smoke and not a.score_only:
        shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    params = base_params()
    print(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": a.smoke, "workers": a.workers, "slow": a.slow,
                      "episodes": a.episodes}), flush=True)
    if a.combo:
        res = combo(out, params, a.workers, a.smoke, a.score_only)
        (out / "combo_screen.json").write_text(json.dumps(res, indent=1, default=str))
        x = res["reading"]
        print(json.dumps({"verdict": x.get("verdict"), "each": x.get("each"), "kick_1pct": x.get("kick_1pct"),
                          "kick_passing": x.get("kicks", {}).get("passing"), "real": res["real"], "arms": {
            p: {"silences": v["window"].get("silences"), "window": [b["ratio"] for b in v["window"].get("bins", [])],
                "bins": [b["ratio"] for b in v["bins"].get("bins", [])], "per_min": v["bursts_per_min"],
                "under_10_5_s": v["under_10_5_s"], "burst_ms": v["burst_ms"], "recovery_s": v["recovery_s"]}
            for p, v in x.get("arms", {}).items()}}, indent=1), flush=True)
        return
    if a.adapt:
        res = adapt(out, params, a.workers, a.smoke, a.score_only)
        (out / "adapt_screen.json").write_text(json.dumps(res, indent=1, default=str))
        x = res["reading"]
        print(json.dumps({k: x.get(k) for k in ("verdict", "ratio_0.5_3.5", "ordered")} | {"real": res["real"], "arms": {
            p: {"silences": v["window"].get("silences"), "window": [b["ratio"] for b in v["window"].get("bins", [])],
                "bins": [b["ratio"] for b in v["bins"].get("bins", [])], "per_min": v["bursts_per_min"],
                "burst_ms": v["burst_ms"], "recovery_s": v["recovery_s"]} for p, v in x.get("arms", {}).items()}},
                         indent=1), flush=True)
        return
    if a.trace:
        res = trace_main(out, params, a.smoke, a.score_only)
        (out / "trace.json").write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps([{k: w.get(k) for k in ("part", "scale", "bursts", "scored", "silences", "silences_under_3_5_s",
                                                  "holders", "rested_e_per_s", "rested_i_per_s")}
                          | {"recovery_s": {q: v["recovery_s"] for q, v in w.get("vars", {}).items()}} for w in res["wells"]],
                         indent=1), flush=True)
        return
    if a.episodes:
        res = episodes(out, params, a.workers, a.smoke, a.score_only)
        (out / "episode_screen.json").write_text(json.dumps(res, indent=1, default=str))
        r, x = res["reading"], res["episodes"]
        print(json.dumps({"control": r["control"], "kick_passing": r["passing"], "episode_passing": x["passing"],
                          "merged_passing": {k: v["passing"] for k, v in res["merged"].items()},
                          "both": sorted(set(r["passing"]) & set(x["passing"])),
                          "per_arm": {a_: {"short": v.get("short_gaps", {}).get("real"), "median_gap_s": v.get("median_gap_s"),
                                           "hazard": [h["ratio"] for h in v.get("hazard", [])], "checks": v["checks"]}
                                      for a_, v in x["arms"].items()}}, indent=1), flush=True)
        return
    if a.slow:
        res = slow(out, params, a.workers, a.smoke, a.score_only)
        (out / "slow_screen.json").write_text(json.dumps(res, indent=1, default=str))
        r = res["reading"]
        print(json.dumps({"control": r["control"], "control_fails_small": r["control_fails_small"], "passing": r["passing"],
                          "by_part": r["by_part"]}, indent=1), flush=True)
        return
    pz = PROTO | SMOKE_PROTO if a.smoke else dict(PROTO)
    seeds = SEEDS[:1] if a.smoke else SEEDS
    rows = run_all([("group", params, s_, pz, a.smoke, out, None) for s_ in seeds], a.workers, a.score_only)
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
