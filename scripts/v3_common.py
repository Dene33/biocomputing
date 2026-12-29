from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parent))
import closed_loop_vestibular as clv
import drift_organoid as D
import stage1_v2 as S1
import stage19_v2 as S19
import tier2_v2 as T2

from biocompute.culture.plasticity import STDP, Chain, Heterosynaptic, InhibitoryScaling
from biocompute.device import SimulatedBiocomputer
from biocompute.runguard import Guard, job_key

ROOT = Path(__file__).resolve().parents[1]
ARM_NAME = "b2_a6_mid"
ARM_PARAMS = {
    "clusters": 3,
    "bridge": 0.004,
    "synapses_per_neuron": 150.0,
    "long_exc_frac": 0.52,
    "long_exc_um": 260.0,
    "length_um": 60.0,
    "length_inh_um": 90.0,
    "conduction_um_per_ms": 90.0,
    "delay_buckets": 18,
    "tau_ampa_ms": 3.55,
    "w_ee_ns": 2.0,
    "w_ei_ns": 4.0,
    "w_ie_ns": 4.45,
    "w_ii_ns": 3.0,
    "w_spread": 1.05,
    "stp_ee_u": 0.28,
    "stp_ee_rec_ms": 200.0,
    "stp_ei_u": 0.14,
    "stp_ei_fac_ms": 80.0,
    "stp_ie_u": 0.28,
    "stp_ie_rec_ms": 260.0,
    "nmda_ratio": 0.28,
    "gaba_b_ratio": 0.006,
    "tau_gaba_b_rise_ms": 20.0,
    "tau_gaba_b_ms": 138.0,
    "adapt_exc_ns": 1.08,
    "adapt_inh_ns": 1.2,
    "tau_adapt_ms": 300.0,
    "refractory_exc_ms": 6.5,
    "refractory_inh_ms": 4.2,
    "v_reset_exc_mv": -62.0,
    "tonic_exc": 0.372,
    "tonic_inh": 0.28,
    "tonic_spread": 0.16,
    "noise_mv": 3.1,
    "amp_d0_um": 50.0,
    "amp_uv": 98.0,
    "axon_reach_um": 19.2,
    "axon_term_um": 40.0,
    "inh_reach_scale": 0.55,
    "ib_frac": 0.25,
    "ib_gn_thr": 0.05766,
    "ib_plat_pa": 560.0,
    "ib_sahp_pa": 90.0,
    "ib_tau_d_ms": 500.0,
    "ib_tau_dur_ms": 700.0,
    "ib_tau_s_ms": 16000.0,
    "ib_mg_gate": True,
    "ib_gb_shunt": 38.0,
    "ib_self_kick": 0.0,
    "stim_mode": "axon_p",
}
PLAST_BASE = {
    "rule": "custom",
    "a_plus": 0.012,
    "a_minus": 0.010,
    "tau_plus_ms": 20.0,
    "tau_minus_ms": 20.0,
    "reversed": True,
    "stdp_scale": 0.05,
    "multiplicative": False,
    "het_beta": 1e-3,
    "inh_scaling_eta": 3e-7,
    "inh_tau_ms": 20000.0,
    "w_max_inh": 30.0,
    "min_scale": 0.88,
    "max_scale": 2.5,
    "exc_target": "all",
}
SEEDS_12 = tuple(range(18, 30))
SEEDS_8 = tuple(range(18, 26))
SEEDS_3HR = (18, 19)
DEV_SEED = 0
PROTO_MAP = dict(
    warm_s=30.0,
    rest_s=600.0,
    map_stims=38,
    map_isi_ms=200.0,
    pulse_gap_ms=10.0,
    charge_pc=400.0,
    chunk_ms=1000.0,
)
SMOKE_MAP = dict(
    warm_s=1.0,
    rest_s=4.0,
    map_stims=4,
    map_isi_ms=200.0,
    pulse_gap_ms=10.0,
    charge_pc=400.0,
    chunk_ms=500.0,
)


def runtime_provenance() -> dict:
    commit = "bundle"
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        if out.returncode == 0 and out.stdout.strip():
            commit = out.stdout.strip()
    except Exception:
        pass
    if commit == "bundle":
        stamp = Path(__file__).resolve().parent / "_bundle_commit.txt"
        if stamp.exists():
            commit = stamp.read_text().strip() or "bundle"
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {
        "git_commit": commit,
        "gpu_name": gpu,
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "triton": str(triton.__version__),
    }


def check_provenance(rows: list[dict]) -> dict:
    stacks = sorted({
        (r["provenance"]["gpu_name"], r["provenance"]["torch"], r["provenance"]["cuda"], r["provenance"]["triton"])
        for r in rows if r and r.get("provenance")
    })
    return {"homogeneous": len(stacks) <= 1, "stacks": [list(s) for s in stacks]}


def assert_provenance_match(existing: dict, cur: dict, path: Path) -> None:
    p0 = existing.get("provenance")
    if not p0:
        return
    keys = ("gpu_name", "torch", "cuda", "triton")
    if tuple(p0.get(k) for k in keys) != tuple(cur.get(k) for k in keys):
        raise RuntimeError(f"hardware/software mismatch on resume for {path.name}: saved={p0} vs current={cur}")


def make_v3_rules(cfg: dict, culture, targets):
    if cfg.get("rule") == "off":
        return None
    sc = float(cfg["stdp_scale"])
    rules = [STDP(
        a_plus=float(cfg["a_plus"]) * sc,
        a_minus=float(cfg["a_minus"]) * sc,
        tau_plus_ms=float(cfg["tau_plus_ms"]),
        tau_minus_ms=float(cfg["tau_minus_ms"]),
        reversed=bool(cfg["reversed"]),
        multiplicative=bool(cfg["multiplicative"]),
        istdp_eta=0.0,
        w_max_inh=float(cfg["w_max_inh"]),
        exc_target=str(cfg.get("exc_target", "all")),
    )]
    if cfg.get("het_beta"):
        rules.append(Heterosynaptic(beta=float(cfg["het_beta"])))
    if cfg.get("inh_scaling_eta"):
        rules.append(InhibitoryScaling(
            eta=float(cfg["inh_scaling_eta"]),
            tau_rate_ms=float(cfg["inh_tau_ms"]),
            every_ms=200.0,
            w_max_inh=float(cfg["w_max_inh"]),
            min_scale=float(cfg["min_scale"]),
            max_scale=float(cfg["max_scale"]),
        ))
    for r in rules:
        if hasattr(r, "set_targets"):
            r.set_targets(culture, targets)
    return Chain(*rules)


def weight_masks_full(c) -> tuple:
    pre_e, post_e = c.excitatory[c.pre], c.excitatory[c.post]
    ee_m = pre_e & post_e
    ei_m = pre_e & (~post_e)
    ie_m = (~pre_e) & post_e
    ii_m = (~pre_e) & (~post_e)
    w_ee0, w_ei0, w_ie0, w_ii0 = c.w[ee_m].clone(), c.w[ei_m].clone(), c.w[ie_m].clone(), c.w[ii_m].clone()
    ee0 = float(w_ee0.mean()) if ee_m.any() else 1.0
    ei0 = float(w_ei0.mean()) if ei_m.any() else 1.0
    ie0 = float(w_ie0.mean()) if ie_m.any() else 1.0
    return ee_m, ei_m, ie_m, ii_m, w_ee0, w_ei0, w_ie0, w_ii0, ee0, ei0, ie0


def weight_snapshot_full(c, masks: tuple) -> dict:
    ee_m, ei_m, ie_m, ii_m, w_ee0, w_ei0, w_ie0, w_ii0, ee0, ei0, ie0 = masks

    def exc_stats(m, w0, mu0):
        if not m.any():
            return 1.0, 0.0, 0.0
        w = c.w[m]
        rel = (w - w0).abs() / w0.clamp_min(1e-6)
        return (
            round(float(w.mean()) / max(mu0, 1e-9), 4),
            round(float((rel > 0.10).float().mean()), 4),
            round(float(torch.quantile(rel, 0.90)), 4),
        )

    ee_ratio, ee_gt10, ee_p90 = exc_stats(ee_m, w_ee0, ee0)
    ei_ratio, ei_gt10, ei_p90 = exc_stats(ei_m, w_ei0, ei0)
    if ie_m.any():
        wi = c.w[ie_m]
        rel_i = (wi - w_ie0).abs() / w_ie0.clamp_min(1e-6)
        ie_ratio = round(float(wi.mean()) / max(ie0, 1e-9), 4)
        ie_gt10 = round(float((rel_i > 0.10).float().mean()), 4)
        ie_p99 = round(float(torch.quantile(wi / w_ie0.clamp_min(1e-6), 0.99)), 2)
        ie_cap = round(float((wi >= D.W_MAX_INH - 0.1).float().mean()), 5)
    else:
        ie_ratio, ie_gt10, ie_p99, ie_cap = 1.0, 0.0, 1.0, 0.0
    if ii_m.any():
        rel_ii = (c.w[ii_m] - w_ii0).abs() / w_ii0.clamp_min(1e-6)
        ii_gt10 = round(float((rel_ii > 0.10).float().mean()), 4)
    else:
        ii_gt10 = 0.0
    return {
        "ee_ratio": ee_ratio,
        "ee_gt10": ee_gt10,
        "ee_p90": ee_p90,
        "ei_ratio": ei_ratio,
        "ei_gt10": ei_gt10,
        "ei_p90": ei_p90,
        "ie_ratio": ie_ratio,
        "ie_gt10": ie_gt10,
        "ie_p99": ie_p99,
        "ie_cap": ie_cap,
        "ii_gt10": ii_gt10,
    }


def build_dev_v3(params: dict, seed: int, warm_s: float, chunk_ms: float, model: dict) -> tuple:
    ccfg, mcfg = S19.configs_of(params, wells=4, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg)
    n = max(1, int(round(warm_s * 1000.0 / chunk_ms)))
    step_ms = warm_s * 1000.0 / n
    for _ in range(n):
        dev.step(step_ms)
    return dev, weight_masks_full(dev.culture)


def save_full_checkpoint(dev, rng: np.random.Generator | None = None) -> dict:
    p = dev.culture.plasticity
    return {
        "dev": dev.state(),
        "plast": None if p is None else p.state(),
        "rng": None if rng is None else dict(rng.bit_generator.state),
    }


def load_full_checkpoint(dev, ckpt: dict, rng: np.random.Generator | None = None, plast_obj=None) -> None:
    dev.load_state(ckpt["dev"])
    if plast_obj is not None:
        dev.culture.plasticity = plast_obj
    if ckpt["plast"] is not None and dev.culture.plasticity is not None:
        dev.culture.plasticity.load_state(dev.culture, ckpt["plast"])
    if rng is not None and ckpt["rng"] is not None:
        rng.bit_generator.state = ckpt["rng"]


def reset_branch_rng(dev, rng_seed: int) -> None:
    dev.culture.torch_gen.manual_seed(int(rng_seed))
    dev.mea.gen.manual_seed(int(rng_seed) + 2000)


def step_quiet_keep_tail(dev, sec: float, chunk_ms: float, g: Guard, stem: str, label: str,
                         tail_ms: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    total_ms = sec * 1000.0
    c = dev.culture
    dt = float(dev.dt)
    total_steps = max(1, int(round(total_ms / dt)))
    chunk_steps = max(1, int(round(chunk_ms / dt)))
    n = (total_steps + chunk_steps - 1) // chunk_steps
    tail_T, tail_CH = [], []
    t_end = float(c.t_ms) + total_steps * dt
    rem = total_steps
    i = 0
    while rem > 0:
        if clv.stop_requested():
            raise clv.Stopped(f"{stem} in {label} at {i}/{n}")
        st_i = min(chunk_steps, rem)
        step_ms = st_i * dt
        t0 = float(c.t_ms)
        b = dev.step(step_ms)
        if t0 + step_ms >= t_end - tail_ms - 1e-6:
            tail_T.append(t0 + b.times_ms)
            tail_CH.append(b.channels.astype(int))
        if g.due():
            g.check(bool(torch.isfinite(c.v).all() and torch.isfinite(c.w).all()), "culture state has NaN/Inf")
            g.check(bool((c.w >= 0).all()), "negative weights")
            g.beat(i, n, phase=label)
        rem -= st_i
        i += 1
    if not tail_T:
        return np.zeros(0, float), np.zeros(0, int)
    T = np.concatenate(tail_T)
    CH = np.concatenate(tail_CH)
    keep = T >= (float(c.t_ms) - tail_ms)
    return T[keep], CH[keep]


def trial_evoked_full(T: np.ndarray, CH: np.ndarray, t0_ms: float, quads: list, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dec = np.zeros(4, float)
    cross = np.zeros(4, float)
    all7 = np.zeros(4, float)
    ts = np.array([t0_ms], float)
    for w, q in enumerate(quads):
        if q is None:
            continue
        dec[w] = float(D.evoked(T, CH, ts, 8 * w + q["dec"][k])[0])
        cross[w] = float(D.evoked(T, CH, ts, 8 * w + q["dec"][1 - k])[0])
        others = [8 * w + ch for ch in range(8) if ch != q["enc"][k]]
        all7[w] = float(sum(D.evoked(T, CH, ts, ch)[0] for ch in others))
    return dec, cross, all7


def map_stem_v3(seed: int, pz: dict, model: dict) -> str:
    return job_key(f"v3_map_{ARM_NAME}_s{seed}", {"params": ARM_PARAMS, "seed": seed, "proto": pz, "model": model, "v3": True})


def eval_map_v3(job: tuple) -> dict:
    seed, pz, model, map_dir = job
    st = map_stem_v3(seed, pz, model)
    path = Path(map_dir) / "jobs" / f"{st}.json"
    raw_p = path.with_suffix(".rest_raw.npy")
    prov = runtime_provenance()
    if path.exists() and raw_p.exists():
        ex = json.loads(path.read_text())
        assert_provenance_match(ex, prov, path)
        return ex
    t0 = time.time()
    torch.set_num_threads(4)
    g = Guard(f"v3m:{ARM_NAME}:s{seed}", Path(map_dir) / "heartbeat")
    ccfg, mcfg = S19.configs_of(ARM_PARAMS, wells=4, seed=seed, model_override=model)
    dev = SimulatedBiocomputer(ccfg, mcfg)
    for _ in range(max(1, int(round(pz["warm_s"] * 1000.0 / pz["chunk_ms"])))):
        dev.step(pz["chunk_ms"])
    _, cr, counts, _ = S1.step_collect(dev, pz["rest_s"], pz["chunk_ms"], g, st, "rest")
    targets_raw = (counts.float() / pz["rest_s"]).clamp_min(0.0).cpu().numpy()
    rest_hz = [float(np.bincount(cr[(cr >= 8 * w) & (cr < 8 * w + 8)] - 8 * w, minlength=8).mean() / pz["rest_s"])
               for w in range(4)]
    map_ev = [([e], pz["charge_pc"]) for _ in range(pz["map_stims"]) for e in range(8)]
    tm, cm, stm, em, _, _, _ = S1.deliver_v2(dev, map_ev, 2.0, pz["map_isi_ms"], pz["pulse_gap_ms"], pz["map_isi_ms"],
                                             g, st, "map")
    quads, maps_g, maps_se = [], [], []
    for w in range(4):
        chans = list(range(8 * w, 8 * w + 8))
        G, SE = D.map_gains(tm, cm, stm, em, chans)
        quads.append(D.choose_quad(G, SE))
        maps_g.append(np.round(G, 4).tolist())
        maps_se.append(np.round(SE, 4).tolist())
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(raw_p, targets_raw)
    res = {
        "kind": "v3_map",
        "name": ARM_NAME,
        "stem": st,
        "seed": seed,
        "provenance": prov,
        "rest_hz_per_organoid": rest_hz,
        "quads": quads,
        "maps": maps_g,
        "maps_se": maps_se,
        "wall_s": round(time.time() - t0, 1),
    }
    clv.write_json(path, res)
    g.beat(1, 1, force=True, wall_s=res["wall_s"])
    on_gpu = dev.culture.device.type == "cuda"
    del dev
    if on_gpu:
        torch.cuda.empty_cache()
    return res


def safe_map_v3(job):
    try:
        return eval_map_v3(job)
    except clv.Stopped as e:
        return {"stopped": str(e)}


def load_map_v3(map_dir: Path, seed: int, pz: dict, model: dict) -> tuple[dict, torch.Tensor]:
    st = map_stem_v3(seed, pz, model)
    p = Path(map_dir) / "jobs" / f"{st}.json"
    return json.loads(p.read_text()), torch.as_tensor(np.load(p.with_suffix(".rest_raw.npy")), dtype=torch.float32)


def map_ready_v3(map_dir: Path, seed: int, pz: dict, model: dict) -> bool:
    st = map_stem_v3(seed, pz, model)
    dst = Path(map_dir) / "jobs"
    return all((dst / f"{st}{e}").exists() for e in (".json", ".rest_raw.npy"))


def safe_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    from scipy import stats

    y = np.asarray(labels, float)
    s = np.asarray(scores, float)
    n1 = int((y > 0.5).sum())
    n0 = int((y <= 0.5).sum())
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = stats.rankdata(s)
    u = float(ranks[y > 0.5].sum()) - n1 * (n1 + 1) / 2.0
    return u / (n1 * n0)


def paired_stats_2s(xs: np.ndarray) -> dict:
    from scipy import stats

    x = np.asarray(xs, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return {
            "diff": round(float(x[0]), 4) if n == 1 else 0.0,
            "sd": 0.0,
            "t": 0.0,
            "p_2s": 1.0,
            "ci95": [0.0, 0.0],
            "ci90": [0.0, 0.0],
            "wilcoxon_p_2s": 1.0,
            "signflip_p_2s": 1.0,
            "n_pos": int((x > 0).sum()),
            "n_neg": int((x < 0).sum()),
            "n": n,
        }
    m = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    if sd < 1e-12:
        p = 0.0 if abs(m) > 1e-12 else 1.0
        return {
            "diff": round(m, 4),
            "sd": 0.0,
            "t": 0.0,
            "p_2s": p,
            "ci95": [round(m, 4), round(m, 4)],
            "ci90": [round(m, 4), round(m, 4)],
            "wilcoxon_p_2s": p,
            "signflip_p_2s": p,
            "n_pos": int((x > 0).sum()),
            "n_neg": int((x < 0).sum()),
            "n": n,
        }
    t_stat, p_two = stats.ttest_1samp(x, 0.0)
    se = sd / math.sqrt(n)
    t95 = float(stats.t.ppf(0.975, df=n - 1))
    t90 = float(stats.t.ppf(0.95, df=n - 1))
    x_clean = np.round(x, 12)
    nz = x_clean[np.abs(x_clean) > 0.0]
    if len(nz) == 0:
        wp = 1.0
    elif len(nz) <= 14:
        wp = float(stats.wilcoxon(
            nz,
            zero_method="wilcox",
            alternative="two-sided",
            method=stats.PermutationMethod(n_resamples=np.inf),
        ).pvalue)
    else:
        wp = float(stats.wilcoxon(
            nz,
            zero_method="wilcox",
            alternative="two-sided",
            method="asymptotic",
            correction=True,
        ).pvalue)
    if n <= 14:
        flips = np.array(list(product([-1.0, 1.0], repeat=n)))
        tol = 16 * np.finfo(float).eps * max(1.0, float(np.abs(x).sum()))
        sfp = float(np.mean(np.abs(flips @ x) >= abs(float(x.sum())) - tol))
    else:
        sfp = None
    return {
        "diff": round(m, 4),
        "sd": round(sd, 4),
        "t": round(float(t_stat), 3),
        "p_2s": float(p_two),
        "ci95": [round(m - t95 * se, 4), round(m + t95 * se, 4)],
        "ci90": [round(m - t90 * se, 4), round(m + t90 * se, 4)],
        "wilcoxon_p_2s": float(wp),
        "signflip_p_2s": None if sfp is None else float(sfp),
        "n_pos": int((x_clean > 0).sum()),
        "n_neg": int((x_clean < 0).sum()),
        "n": n,
    }


def holm_adjust(p_map: dict[str, float]) -> dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, float(p) * (m - i)))
        running = adj
        out[k] = float(adj)
    return out


def tost_equivalence(xs: np.ndarray, bound: float) -> dict:
    from scipy import stats

    x = np.asarray(xs, float)
    x = x[np.isfinite(x)]
    n = len(x)
    b = abs(float(bound))
    if n < 2:
        return {"bound": b, "p_lo": 1.0, "p_hi": 1.0, "p_tost": 1.0, "ci90": [0.0, 0.0], "equivalent": False}
    m = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    if sd < 1e-12:
        eq = abs(m) < b
        return {"bound": b, "p_lo": 0.0 if m > -b else 1.0, "p_hi": 0.0 if m < b else 1.0,
                "p_tost": 0.0 if eq else 1.0, "ci90": [round(m, 4), round(m, 4)], "equivalent": eq}
    se = sd / math.sqrt(n)
    t_lo = (m + b) / se
    t_hi = (m - b) / se
    p_lo = float(stats.t.sf(t_lo, df=n - 1))
    p_hi = float(stats.t.cdf(t_hi, df=n - 1))
    p_tost = max(p_lo, p_hi)
    t90 = float(stats.t.ppf(0.95, df=n - 1))
    return {
        "bound": b,
        "p_lo": float(p_lo),
        "p_hi": float(p_hi),
        "p_tost": float(p_tost),
        "ci90": [round(m - t90 * se, 4), round(m + t90 * se, 4)],
        "equivalent": bool(p_tost < 0.05),
    }


def make_probe_runner(dev, quads: list, amp: float, pulse_gap_ms: float, prev_T: np.ndarray, prev_CH: np.ndarray):
    state = {"T": prev_T, "CH": prev_CH}
    c = dev.culture

    def run_event(k: int, dur_ms: float, chans_override: list[int] | None = None,
                  read_k: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        chans = chans_override if chans_override is not None else [8 * w + q["enc"][k] for w, q in enumerate(quads) if q is not None]
        t_ev = float(c.t_ms)
        if chans:
            n = len(chans)
            T2.deliver_pulses(dev, chans * 2, [0.0] * n + [pulse_gap_ms] * n, [amp] * (2 * n))
        b = dev.step(dur_ms)
        T = t_ev + b.times_ms
        CH = b.channels.astype(int)
        T_win = np.concatenate([state["T"], T]) if len(state["T"]) else T
        CH_win = np.concatenate([state["CH"], CH]) if len(state["CH"]) else CH
        rk = k if read_k is None else read_k
        dv, cv, av = trial_evoked_full(T_win, CH_win, t_ev, quads, rk)
        keep = T >= (t_ev + dur_ms - 100.0)
        state["T"], state["CH"] = T[keep], CH[keep]
        return dv, cv, av, len(CH)

    return run_event, state


def add_wall_budget(out: Path, rows: list[dict], batch_wall_s: float) -> float:
    p = out / "budget.json"
    st = json.loads(p.read_text()) if p.exists() else {"counted": [], "gpu_s": 0.0}
    seen = set(st["counted"])
    added = False
    for r in rows:
        if r.get("stem") and r["stem"] not in seen and "wall_s" in r:
            seen.add(r["stem"])
            st["counted"].append(r["stem"])
            added = True
    if added:
        st["gpu_s"] += float(max(0.0, batch_wall_s))
    p.write_text(json.dumps(st, indent=1))
    return st["gpu_s"] / 3600.0
