from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from biocompute.culture.network import OrganoidCulture


@dataclass
class CultureV2Config:
    n_neurons: int = 6000
    frac_excitatory: float = 0.8
    radius_um: float = 450.0
    dome_um: float = 250.0
    dt_ms: float = 0.5
    wells: int = 1
    well_spacing_um: float = 10000.0

    synapses_per_neuron: float = 100.0
    length_um: float = 150.0
    length_inh_um: float = 80.0
    long_exc_frac: float = 0.0
    long_exc_um: float = 250.0
    clusters: int = 0
    bridge: float = 1.0
    conduction_um_per_ms: float = 300.0
    min_delay_ms: float = 0.5
    delay_buckets: int = 8

    c_exc_pf: float = 200.0
    c_inh_pf: float = 100.0
    g_leak_exc_ns: float = 10.0
    g_leak_inh_ns: float = 10.0
    e_leak_mv: float = -70.0
    v_thresh_mv: float = -50.0
    v_reset_exc_mv: float = -58.0
    v_reset_inh_mv: float = -60.0
    refractory_exc_ms: float = 2.0
    refractory_inh_ms: float = 1.0
    delta_t_mv: float = 0.0
    v_peak_mv: float = 0.0

    tonic_exc: float = 0.85
    tonic_inh: float = 0.85
    tonic_spread: float = 0.2
    noise_mv: float = 3.0

    adapt_exc_ns: float = 0.5
    adapt_inh_ns: float = 0.0
    tau_adapt_ms: float = 800.0
    e_k_mv: float = -90.0

    e_exc_mv: float = 0.0
    e_gaba_a_mv: float = -70.0
    e_gaba_b_mv: float = -95.0
    w_ee_ns: float = 2.5
    w_ei_ns: float = 3.0
    w_ie_ns: float = 4.0
    w_ii_ns: float = 3.0
    w_spread: float = 0.5
    w_max: float = 20.0
    tau_ampa_ms: float = 2.0
    nmda_ratio: float = 0.3
    tau_nmda_rise_ms: float = 2.0
    tau_nmda_ms: float = 100.0
    mg_mM: float = 1.0
    tau_gaba_a_ms: float = 8.0
    gaba_b_ratio: float = 0.1
    tau_gaba_b_rise_ms: float = 40.0
    tau_gaba_b_ms: float = 200.0

    stp_ee: tuple = (0.4, 600.0, 0.0)
    stp_ei: tuple = (0.1, 200.0, 600.0)
    stp_ie: tuple = (0.25, 700.0, 20.0)
    stp_ii: tuple = (0.25, 700.0, 20.0)

    background_rate_hz: float = 0.0
    background_ns: float = 2.0

    ib_frac: float = 0.0
    ib_gn_thr: float = 2.0
    ib_plat_pa: float = 220.0
    ib_sahp_pa: float = 50.0
    ib_tau_d_ms: float = 140.0
    ib_tau_dur_ms: float = 550.0
    ib_tau_s_ms: float = 7000.0
    ib_mg_gate: bool = False
    ib_gb_shunt: float = 0.0
    ib_self_kick: float = 0.45

    seed: int = 0
    device: str = "cpu"
    extra: dict = field(default_factory=dict)


PRESETS_V2: dict[str, dict] = {
    "cpu_v2": dict(n_neurons=1500, radius_um=300.0, dome_um=200.0),
    "fs_organoid_v2": dict(n_neurons=6000, wells=4, device="cuda"),
}


def make_config_v2(preset: str = "cpu_v2", **overrides) -> CultureV2Config:
    cfg = dict(PRESETS_V2[preset])
    cfg.update(overrides)
    return CultureV2Config(**cfg)


def peak_norm(rise_ms: float, decay_ms: float) -> float:
    if rise_ms <= 0 or rise_ms >= decay_ms:
        raise ValueError(f"need 0 < rise_ms < decay_ms, got {rise_ms}, {decay_ms}")
    t = rise_ms * decay_ms / (decay_ms - rise_ms) * math.log(decay_ms / rise_ms)
    return 1.0 / (math.exp(-t / decay_ms) - math.exp(-t / rise_ms))


class OrganoidV2(OrganoidCulture):
    STATE_V2 = ("v", "ref", "g_ampa", "nmda_a", "nmda_b", "g_gaba_a", "gaba_b_a", "gaba_b_b", "g_adapt", "x_e", "u_e", "x_i",
                "u_i", "history", "w", "w0", "excitability", "alive", "ib_d", "ib_p", "ib_s")

    def __init__(self, cfg: CultureV2Config):
        self.cfg = cfg
        dev = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.device = dev
        n_per = cfg.n_neurons
        parts = [self._make_well_v2(cfg.seed + 7919 * k if k else cfg.seed, k) for k in range(cfg.wells)]
        self.n, self.n_exc, self.n_per_well = n_per * cfg.wells, int(round(n_per * cfg.frac_excitatory)), n_per
        self.gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
        cat = lambda k: torch.cat([q[k] for q in parts])  # noqa: E731
        self.pos, self.cluster = cat("pos"), cat("cluster")
        self.group = self.cluster.clone()
        pre = torch.cat([q["pre"] + k * n_per for k, q in enumerate(parts)])
        post = torch.cat([q["post"] + k * n_per for k, q in enumerate(parts)])
        to = dict(device=dev)
        self.excitatory = cat("exc").to(**to)
        self.pre, self.post, self.delay = pre.to(**to), post.to(**to), cat("delay").to(**to)
        self.w = cat("w").to(**to)
        self.w0 = self.w.clone()
        self.syn_exc = self.excitatory[self.pre]
        self.syn_to_inh = ~self.excitatory[self.post]
        self._cell_params(cat("tonic").to(**to))
        self.ib_mask = cat("ib_mask").to(**to)
        self.alive = torch.ones(self.n, dtype=torch.bool, device=dev)
        self.excitability = torch.zeros(self.n, device=dev)
        self.plasticity = None
        self.fused = dev.type == "cuda"
        self.reset_state()

    def _make_well_v2(self, seed: int, well: int) -> dict:
        cfg, n = self.cfg, self.cfg.n_neurons
        g = torch.Generator(device="cpu").manual_seed(seed)
        pos = self._dome(g, n)
        n_exc = int(round(n * cfg.frac_excitatory))
        exc = torch.zeros(n, dtype=torch.bool)
        exc[:n_exc] = True
        tonic = torch.exp(cfg.tonic_spread * torch.randn(n, generator=g)) * torch.where(exc, cfg.tonic_exc, cfg.tonic_inh)
        cluster = self._clusters(pos, seed)
        pre, post = self._wire(pos, exc, cluster, g)
        mean = torch.tensor([[cfg.w_ii_ns, cfg.w_ie_ns], [cfg.w_ei_ns, cfg.w_ee_ns]])[exc[pre].long(), exc[post].long()]
        w = (mean * torch.exp(cfg.w_spread * torch.randn(len(pre), generator=g) - cfg.w_spread**2 / 2)).clamp(max=cfg.w_max)
        dist = (pos[pre] - pos[post]).norm(dim=1)
        delay = torch.clamp(((cfg.min_delay_ms + dist / cfg.conduction_um_per_ms) / cfg.dt_ms).round().long(), 1, cfg.delay_buckets)
        pos = pos.clone()
        pos[:, 0] += well * cfg.well_spacing_um
        ib_mask = torch.zeros(n, dtype=torch.float32)
        if cfg.ib_frac > 0.0:
            gib = torch.Generator(device="cpu").manual_seed(seed + 4242)
            ib_mask[:n_exc] = (torch.rand(n_exc, generator=gib) < cfg.ib_frac).float()
        return dict(pos=pos, exc=exc, tonic=tonic, cluster=cluster, pre=pre, post=post, w=w, delay=delay, ib_mask=ib_mask)

    def _dome(self, g: torch.Generator, n: int, batch: int = 65536) -> torch.Tensor:
        a, h = self.cfg.radius_um, self.cfg.dome_um
        rs = (a * a + h * h) / (2 * h)
        out, have = [], 0
        while have < n:
            r = a * torch.sqrt(torch.rand(batch, generator=g))
            th = 2 * math.pi * torch.rand(batch, generator=g)
            p = torch.stack([r * torch.cos(th), r * torch.sin(th), h * torch.rand(batch, generator=g)], dim=1)
            keep = p[:, 0] ** 2 + p[:, 1] ** 2 + (p[:, 2] - (h - rs)) ** 2 <= rs * rs
            out.append(p[keep])
            have += int(keep.sum())
        return torch.cat(out)[:n]

    def _clusters(self, pos: torch.Tensor, seed: int) -> torch.Tensor:
        if self.cfg.clusters < 2:
            return torch.zeros(len(pos), dtype=torch.long)
        centres = self._centres(pos, self.cfg.clusters, seed + 104729 + 5)
        return torch.cdist(pos, centres).argmin(1)

    def _wire(self, pos: torch.Tensor, exc: torch.Tensor, cluster: torch.Tensor, g: torch.Generator) -> tuple:
        cfg, n = self.cfg, len(pos)
        lam = torch.where(exc, cfg.length_um, cfg.length_inh_um)

        def kernel(idx, dist, scale=None):
            sc = lam[idx][:, None] if scale is None else scale
            k = torch.exp(-dist / sc)
            if cfg.clusters > 1:
                k = torch.where(cluster[idx][:, None] == cluster[None, :], k, k * cfg.bridge)
            return k

        f_long = float(cfg.long_exc_frac)
        p_max = torch.empty(n)
        p_long = 0.0
        for kind in (True, False):
            idx = torch.nonzero(exc == kind).squeeze(1)
            idx = idx[:: max(1, len(idx) // 1000)]
            d_s = torch.cdist(pos[idx], pos)
            total = kernel(idx, d_s).sum(1) - 1.0
            share = (1.0 - f_long) if (kind and f_long > 0.0) else 1.0
            p_max[exc == kind] = min(1.0, share * cfg.synapses_per_neuron / max(total.mean().item(), 1e-9))
            if kind and f_long > 0.0:
                tot_l = kernel(idx, d_s, cfg.long_exc_um).sum(1) - 1.0
                p_long = min(1.0, f_long * cfg.synapses_per_neuron / max(tot_l.mean().item(), 1e-9))
        pres, posts = [], []
        chunk = max(1, 4_000_000 // n)
        for start in range(0, n, chunk):
            idx = torch.arange(start, min(n, start + chunk))
            d_c = torch.cdist(pos[idx], pos)
            p = p_max[idx][:, None] * kernel(idx, d_c)
            if f_long > 0.0:
                ex_m = exc[idx][:, None]
                p = torch.where(ex_m, (p + p_long * kernel(idx, d_c, cfg.long_exc_um)).clamp(max=1.0), p)
            p[torch.arange(len(idx)), idx] = 0.0
            i, j = (torch.rand(p.shape, generator=g) < p).nonzero(as_tuple=True)
            pres.append(idx[i])
            posts.append(j)
        return torch.cat(pres), torch.cat(posts)

    def _cell_params(self, tonic: torch.Tensor) -> None:
        cfg, e, dev = self.cfg, self.excitatory, self.device
        pick = lambda a, b: torch.where(e, torch.tensor(float(a), device=dev), torch.tensor(float(b), device=dev))  # noqa: E731
        self.c_pf = pick(cfg.c_exc_pf, cfg.c_inh_pf)
        self.g_leak = pick(cfg.g_leak_exc_ns, cfg.g_leak_inh_ns)
        self.dt_c = cfg.dt_ms / self.c_pf
        self.v_th = torch.full((self.n,), float(cfg.v_thresh_mv), device=dev)
        self.v_reset = pick(cfg.v_reset_exc_mv, cfg.v_reset_inh_mv)
        self.t_ref = pick(cfg.refractory_exc_ms, cfg.refractory_inh_ms)
        self.tonic = tonic * self.g_leak * (cfg.v_thresh_mv - cfg.e_leak_mv)
        tau_m = self.c_pf / self.g_leak
        self.noise_scale = cfg.noise_mv * torch.sqrt(2.0 * cfg.dt_ms / tau_m)
        self.adapt_inc = pick(cfg.adapt_exc_ns, cfg.adapt_inh_ns)
        stp = [torch.stack([pick(*x) for x in zip(a, b)]) for a, b in ((cfg.stp_ee, cfg.stp_ie), (cfg.stp_ei, cfg.stp_ii))]
        self.stp_param = []
        for s in stp:
            u, rec, fac = s
            self.stp_param.append((u, cfg.dt_ms / rec, torch.where(fac > 0, torch.exp(-cfg.dt_ms / fac.clamp_min(1e-9)), 0.0)))

    def reset_state(self) -> None:
        n, dev, cfg = self.n, self.device, self.cfg
        z = lambda: torch.zeros(n, device=dev)  # noqa: E731
        self.v = torch.full((n,), float(cfg.e_leak_mv), device=dev)
        self.ref = z()
        self.g_ampa, self.nmda_a, self.nmda_b, self.g_gaba_a, self.gaba_b_a, self.gaba_b_b, self.g_adapt = (z() for _ in range(7))
        self.ib_d, self.ib_p, self.ib_s = z(), z(), z()
        self.x_e, self.x_i = torch.ones(n, device=dev), torch.ones(n, device=dev)
        self.u_e, self.u_i = self.stp_param[0][0].clone(), self.stp_param[1][0].clone()
        self.history = torch.zeros(cfg.delay_buckets + 1, 2 * n, device=dev)
        self.head = 0
        self.t_ms = 0.0
        self.torch_gen = torch.Generator(device=dev).manual_seed(cfg.seed + 1)

    def _delivery_matrix(self) -> torch.Tensor:
        version = (self.w._version, self.w.data_ptr())
        cache = getattr(self, "_A_cache", None)
        if cache is not None and cache[0] == version:
            return cache[1]
        n, D = self.n, self.cfg.delay_buckets
        if cache is None or cache[2] is None:
            post, pre, delay, exc, to_i = (t.cpu() for t in (self.post, self.pre, self.delay, self.syn_exc, self.syn_to_inh))
            rows = post + n * (~exc).long()
            cols = (delay - 1) * (2 * n) + pre + n * to_i.long()
            order = torch.argsort(rows * (D * 2 * n) + cols)
            crow = torch.zeros(2 * n + 1, dtype=torch.long)
            crow[1:] = torch.cumsum(torch.bincount(rows, minlength=2 * n), 0)
            pos = torch.empty_like(order)
            pos[order] = torch.arange(len(order))
            index = torch.int32 if len(order) < 2**31 and int(cols.max()) < 2**31 else torch.long
            structure = (order.to(self.device), crow.to(self.device, index), cols[order].to(self.device, index), pos.to(self.device))
        else:
            structure = cache[2]
        order, crow, col, _ = structure
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            A = torch.sparse_csr_tensor(crow, col, self.w[order].float(), size=(2 * n, D * 2 * n), check_invariants=False)
        self._A_cache = (version, A, structure)
        return A

    def constants(self) -> dict:
        cfg, dt = self.cfg, self.cfg.dt_ms
        d_ib_d = math.exp(-dt / cfg.ib_tau_d_ms)
        return dict(
            d_ampa=math.exp(-dt / cfg.tau_ampa_ms), d_nr=math.exp(-dt / cfg.tau_nmda_rise_ms), d_nd=math.exp(-dt / cfg.tau_nmda_ms),
            nmda_norm=peak_norm(cfg.tau_nmda_rise_ms, cfg.tau_nmda_ms), d_ga=math.exp(-dt / cfg.tau_gaba_a_ms),
            d_gbr=math.exp(-dt / cfg.tau_gaba_b_rise_ms), d_gbd=math.exp(-dt / cfg.tau_gaba_b_ms),
            gaba_b_norm=peak_norm(cfg.tau_gaba_b_rise_ms, cfg.tau_gaba_b_ms), d_adapt=math.exp(-dt / cfg.tau_adapt_ms),
            mg_c=cfg.mg_mM / 3.57, mg_k=-0.062, bg_p=cfg.background_rate_hz * dt * 1e-3,
            d_ib_d=d_ib_d, a_ib_d=(1.0 - d_ib_d) / max(cfg.ib_gn_thr, 1e-6),
            ib_a_up=dt / 45.0, ib_a_dn=dt / 140.0, d_ib_s=math.exp(-dt / cfg.ib_tau_s_ms), a_ib_s=dt / cfg.ib_tau_dur_ms)

    def flags(self, i_ext) -> dict:
        cfg = self.cfg
        return dict(NMDA=bool(cfg.nmda_ratio), GABAB=bool(cfg.gaba_b_ratio), ADAPT=bool(cfg.adapt_exc_ns or cfg.adapt_inh_ns),
                    EXPO=bool(cfg.delta_t_mv), BG=bool(cfg.background_rate_hz), EXT=i_ext is not None,
                    IB=bool(cfg.ib_frac > 0.0), IB_MG=bool(cfg.ib_frac > 0.0 and cfg.ib_mg_gate),
                    IB_GB=bool(cfg.ib_frac > 0.0 and cfg.gaba_b_ratio and cfg.ib_gb_shunt > 0.0))

    def substep(self, i_ext: torch.Tensor | None = None) -> torch.Tensor:
        k = self.cfg.delay_buckets + 1
        A = self._delivery_matrix()
        slots = [(self.head - d + 1) % k for d in range(1, self.cfg.delay_buckets + 1)]
        out = (A @ self.history[slots].reshape(-1, 1)).squeeze(1)
        g = self.torch_gen
        rnd = torch.rand(self.n, generator=g, device=self.device) if self.cfg.background_rate_hz else None
        rndn = torch.randn(self.n, generator=g, device=self.device)
        self.head = (self.head + 1) % k
        if self.fused:
            from biocompute.culture.fused_v2 import neuron_step_v2

            return self._after(neuron_step_v2(self, out, rnd, rndn, i_ext, self.head))
        return self._after(self._torch_step(out, rnd, rndn, i_ext))

    def _torch_step(self, out, rnd, rndn, i_ext) -> torch.Tensor:
        cfg, c, f, n = self.cfg, self.constants(), self.flags(i_ext), self.n
        oe, oi = out[:n], out[n:]
        v = self.v
        ga = self.g_ampa + oe
        if f["BG"]:
            ga = ga + torch.where(rnd < c["bg_p"], cfg.background_ns, 0.0)
        gl = self.g_leak
        gt = gl + ga
        num = gl * cfg.e_leak_mv + ga * cfg.e_exc_mv
        if f["NMDA"]:
            na = self.nmda_a + oe * cfg.nmda_ratio
            nb = self.nmda_b + oe * cfg.nmda_ratio
            mg = 1.0 / (torch.exp(v * c["mg_k"]) * c["mg_c"] + 1.0)
            gn = ((na - nb) * c["nmda_norm"]) * mg
            gt = gt + gn
            num = num + gn * cfg.e_exc_mv
        gg = self.g_gaba_a + oi
        gt = gt + gg
        num = num + gg * cfg.e_gaba_a_mv
        if f["GABAB"]:
            ba = self.gaba_b_a + oi * cfg.gaba_b_ratio
            bb = self.gaba_b_b + oi * cfg.gaba_b_ratio
            gb = (ba - bb) * c["gaba_b_norm"]
            gt = gt + gb
            num = num + gb * cfg.e_gaba_b_mv
        if f["ADAPT"]:
            gk = self.g_adapt
            gt = gt + gk
            num = num + gk * cfg.e_k_mv
        cur = self.tonic + self.excitability
        if f["IB"]:
            cur = cur + self.ib_mask * (self.ib_p * cfg.ib_plat_pa - self.ib_s * cfg.ib_sahp_pa)
        if f["EXT"]:
            cur = cur + i_ext
        if f["EXPO"]:
            cur = cur + (gl * cfg.delta_t_mv) * torch.exp(((v - self.v_th) / cfg.delta_t_mv).clamp(max=20.0))
        num = num + cur
        vinf = num / gt
        vn = vinf + (v - vinf) * torch.exp(-(gt * self.dt_c))
        vn = vn + self.noise_scale * rndn
        refr = self.ref > 0.0
        vn = torch.where(refr, self.v_reset, vn)
        thr = torch.full_like(vn, cfg.v_peak_mv) if f["EXPO"] else self.v_th
        sp = (vn >= thr) & ~refr & self.alive
        vn = torch.where(sp, self.v_reset, vn)
        self.ref = torch.where(sp, self.t_ref, (self.ref - cfg.dt_ms).clamp_min(0.0))
        self.v = torch.where(self.alive, vn, torch.full_like(vn, cfg.e_leak_mv))
        self.g_ampa = ga * c["d_ampa"]
        if f["NMDA"]:
            self.nmda_a, self.nmda_b = na * c["d_nd"], nb * c["d_nr"]
        self.g_gaba_a = gg * c["d_ga"]
        if f["GABAB"]:
            self.gaba_b_a, self.gaba_b_b = ba * c["d_gbd"], bb * c["d_gbr"]
        if f["ADAPT"]:
            self.g_adapt = gk * c["d_adapt"] + torch.where(sp, self.adapt_inc, 0.0)
        spf = sp.float()
        if f["IB"]:
            if f["NMDA"]:
                gn_ib = gn.clamp_min(0.0) if f["IB_MG"] else ((na - nb) * c["nmda_norm"]).clamp_min(0.0)
            else:
                gn_ib = torch.zeros_like(vn)
            if f["IB_GB"]:
                gb_pos = gb.clamp_min(0.0)
                gn_ib = gn_ib / (1.0 + gb_pos * cfg.ib_gb_shunt)
            ibd = self.ib_d * c["d_ib_d"] + gn_ib * c["a_ib_d"] + (spf * self.ib_mask) * cfg.ib_self_kick
            num_arg = ibd + self.ib_p * 0.72 - 1.0 - self.ib_s * 1.5
            if f["IB_GB"]:
                num_arg = num_arg - gb_pos * cfg.ib_gb_shunt
            arg = (num_arg / vn.new_tensor(0.14)).clamp(-20.0, 20.0)
            drv = 1.0 / (1.0 + torch.exp(-arg))
            sr = torch.where(drv > self.ib_p, c["ib_a_up"], c["ib_a_dn"])
            ibp_n = (self.ib_p + (drv - self.ib_p) * sr).clamp(0.0, 1.0)
            ibs_n = (self.ib_s * c["d_ib_s"] + ibp_n * c["a_ib_s"]).clamp(0.0, 2.0)
            self.ib_d, self.ib_p, self.ib_s = ibd, ibp_n, ibs_n
        row = self.history[self.head]
        for j, (xs, us) in enumerate((("x_e", "u_e"), ("x_i", "u_i"))):
            u0, rec, ef = self.stp_param[j]
            uf = (getattr(self, us) - u0) * ef + u0
            eff = (uf * getattr(self, xs)) * spf
            setattr(self, us, torch.where(sp, uf + (1.0 - uf) * u0, uf))
            x = getattr(self, xs) - eff
            setattr(self, xs, x + (1.0 - x) * rec)
            row[j * n:(j + 1) * n] = eff
        return sp

    def state(self) -> dict:
        st = {k: getattr(self, k).cpu().clone() for k in self.STATE_V2}
        return st | {"head": self.head, "t_ms": self.t_ms, "torch_gen": self.torch_gen.get_state(), "gen": self.gen.get_state()}

    def load_state(self, st: dict) -> None:
        for k in self.STATE_V2:
            getattr(self, k).copy_(st[k].to(self.device))
        self.head, self.t_ms = st["head"], st["t_ms"]
        self.torch_gen.set_state(st["torch_gen"])
        self.gen.set_state(st["gen"])

    def firing_quantiles(self, counts: torch.Tensor, seconds: float) -> dict:
        hz = counts.cpu().float() / seconds
        alive = self.alive.cpu()
        exc = self.excitatory.cpu()
        out = {}
        for name, m in (("exc", exc), ("inh", ~exc)):
            sub = hz[m & alive]
            q = torch.quantile(sub, torch.tensor([0.1, 0.5, 0.9]))
            out[name] = {"p10": round(float(q[0]), 4), "median": round(float(q[1]), 4), "p90": round(float(q[2]), 4),
                         "mean": round(float(sub.mean()), 4), "silent": round(float((sub == 0).float().mean()), 4)}
        return out
