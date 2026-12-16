from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class MEAConfig:
    rows: int = 8
    cols: int = 8
    pitch_um: float = 200.0
    skip_corners: bool = True

    amp_d0_um: float = 30.0
    detect_at_um: float = 50.0
    detect_softness: float = 0.15
    false_positive_hz: float = 0.5
    blank_ms: float = 2.0

    stim_current: float = 100.0
    stim_length_um: float = 60.0
    max_amplitude: float = 1.0
    max_rate_hz: float = 200.0
    stim_mode: str = "soma"
    axon_reach_um: float = 15.0
    axon_term_um: float = 0.0
    inh_reach_scale: float = 1.0
    recruit_softness: float = 0.25

    detect_mode: str = "bernoulli"
    amp_uv: float = 120.0
    amp_spread: float = 0.5
    amp_falloff: float = 3.0
    amp_min_uv: float = 0.0
    noise_uv: float = 5.0
    threshold_sd: float = 6.0
    dead_ms: float = 3.0
    dead_keep: float = 0.5

    dead_fraction: float = 0.0
    seed: int = 0

    wells: int = 1
    well_spacing_um: float = 10000.0


MEA_PRESETS: dict[str, dict] = {
    "mcs60": dict(rows=8, cols=8, pitch_um=200.0, skip_corners=True),
    "grid256": dict(rows=16, cols=16, pitch_um=100.0, skip_corners=False),
    "hd1024": dict(rows=32, cols=32, pitch_um=50.0, skip_corners=False),
    "fs8": dict(rows=3, cols=4, pitch_um=200.0, skip_corners=True, wells=4),
    "fs8_v2": dict(rows=3, cols=4, pitch_um=200.0, skip_corners=True, wells=4, stim_mode="axon_p", stim_current=20000.0,
                   axon_reach_um=12.0, detect_mode="amplitude", amp_min_uv=10.0, false_positive_hz=0.0),
}


def make_mea_config(preset: str = "mcs60", **overrides) -> MEAConfig:
    cfg = dict(MEA_PRESETS[preset])
    cfg.update(overrides)
    return MEAConfig(**cfg)


class MEA:
    def __init__(self, cfg: MEAConfig, neuron_pos: torch.Tensor, device: torch.device,
                 axons: tuple[torch.Tensor, torch.Tensor] | None = None,
                 excitatory: torch.Tensor | None = None):
        self.cfg, self.device = cfg, device
        xs = (np.arange(cfg.cols) - (cfg.cols - 1) / 2) * cfg.pitch_um
        ys = (np.arange(cfg.rows) - (cfg.rows - 1) / 2) * cfg.pitch_um
        grid = [(x, y) for y in ys for x in xs]
        if cfg.skip_corners:
            corners = {(xs[0], ys[0]), (xs[-1], ys[0]), (xs[0], ys[-1]), (xs[-1], ys[-1])}
            grid = [p for p in grid if p not in corners]
        grid = [(x + k * cfg.well_spacing_um, y) for k in range(cfg.wells) for x, y in grid]
        self.xy = np.array(grid, dtype=np.float32)
        self.channels_per_well = len(grid) // cfg.wells
        self.n_channels = len(self.xy)
        rng = np.random.default_rng(cfg.seed + 1000)
        self.dead = np.zeros(self.n_channels, dtype=bool)
        n_dead = int(round(cfg.dead_fraction * self.n_channels))
        self.dead[rng.choice(self.n_channels, n_dead, replace=False)] = True

        K = cfg.wells
        C, N = self.channels_per_well, neuron_pos.shape[0] // K
        self.wells, self.neurons_per_well = K, N
        e = torch.tensor(np.c_[self.xy, np.zeros(self.n_channels)], dtype=torch.float32).reshape(K, C, 3)
        dist = torch.cdist(e, neuron_pos.float().reshape(K, N, 3))
        dead = torch.from_numpy(self.dead).reshape(K, C)
        p = torch.sigmoid((cfg.detect_at_um - dist) / (cfg.detect_softness * cfg.detect_at_um))
        p[p < 1e-3] = 0.0
        p[dead] = 0.0
        self.detect3 = p.to(device)
        drive = cfg.stim_current * torch.exp(-dist / cfg.stim_length_um)
        drive[drive < 0.05 * cfg.stim_current] = 0.0
        drive[dead] = 0.0
        self.drive3 = drive.to(device)
        self.axon_dist3 = None
        if cfg.inh_reach_scale <= 0.0:
            raise ValueError(f"inh_reach_scale must be > 0, got {cfg.inh_reach_scale}")
        if cfg.axon_term_um < 0.0:
            raise ValueError(f"axon_term_um must be >= 0, got {cfg.axon_term_um}")
        if cfg.stim_mode in ("axon", "axon_p"):
            if axons is None:
                raise ValueError(f"stim_mode {cfg.stim_mode!r} needs the culture's connections")
            self.axon_dist3 = self._axon_dist(e, neuron_pos, *axons, dead)
        elif cfg.stim_mode == "soma_p":
            soma_dist = dist.clone()
            soma_dist[dead] = math.inf
            self.axon_dist3 = soma_dist.to(self.device)
        elif cfg.stim_mode != "soma":
            raise ValueError(f"unknown stim_mode {cfg.stim_mode!r}")
        if self.axon_dist3 is not None and cfg.inh_reach_scale != 1.0:
            if excitatory is None:
                raise ValueError("inh_reach_scale != 1.0 needs excitatory neuron mask")
            inh = (~excitatory).reshape(K, 1, N).to(self.device)
            self.axon_dist3 = torch.where(inh, self.axon_dist3 / float(cfg.inh_reach_scale), self.axon_dist3)
        self.amp3, self.last_kept, self.clock_ms = None, None, 0.0
        if cfg.detect_mode == "amplitude":
            g = np.random.default_rng(cfg.seed + 3000)
            a0 = torch.from_numpy(cfg.amp_uv * np.exp(cfg.amp_spread * g.standard_normal(K * N))).float().reshape(K, 1, N)
            units = torch.round(10.0 * a0 / (1.0 + (dist / cfg.amp_d0_um) ** 2) ** (cfg.amp_falloff / 2))
            if cfg.amp_min_uv > 0.0:
                units[units < 10.0 * cfg.amp_min_uv] = 0.0
            units[dead] = 0.0
            self.amp3 = units.double().to(device)
            self.last_kept = np.full(self.n_channels, -np.inf)
        elif cfg.detect_mode != "bernoulli":
            raise ValueError(f"unknown detect_mode {cfg.detect_mode!r}")
        self.gen = torch.Generator(device=device).manual_seed(cfg.seed + 2000)

    @property
    def detect(self) -> torch.Tensor:
        return torch.block_diag(*self.detect3)

    @property
    def drive(self) -> torch.Tensor:
        return torch.block_diag(*self.drive3)

    @property
    def alive_channels(self) -> np.ndarray:
        return np.flatnonzero(~self.dead)

    def _axon_dist(self, e: torch.Tensor, pos: torch.Tensor, pre: torch.Tensor, post: torch.Tensor,
                   dead: torch.Tensor) -> torch.Tensor:
        K, C, N = e.shape[0], e.shape[1], self.neurons_per_well
        dev = pre.device
        pos, e = pos.float().to(dev), e.to(dev)
        out = torch.empty(K, C, N, device=dev)
        term_um = float(self.cfg.axon_term_um)
        for w in range(K):
            m = (pre >= w * N) & (pre < (w + 1) * N)
            src, dst = pre[m].long(), post[m].long()
            p, v = pos[src], pos[dst] - pos[src]
            vv = (v * v).sum(1).clamp_min(1e-12)
            tmax = None
            if term_um > 0.0:
                L = v.norm(dim=1).clamp_min(1e-6)
                tmax = ((L - term_um) / L).clamp(0.0, 1.0)
            for c in range(C):
                if tmax is None:
                    t = (((e[w, c] - p) * v).sum(1) / vv).clamp(0.0, 1.0)
                else:
                    t = torch.minimum((((e[w, c] - p) * v).sum(1) / vv).clamp(min=0.0), tmax)
                d = (p + t[:, None] * v - e[w, c]).norm(dim=1)
                soma = (pos[w * N : (w + 1) * N] - e[w, c]).norm(dim=1)
                out[w, c] = soma.scatter_reduce(0, src - w * N, d, "amin")
        out[dead.to(dev)] = math.inf
        return out.to(self.device)

    def axon_fired(self, amplitudes: torch.Tensor) -> torch.Tensor:
        amps = amplitudes.clamp(0.0, self.cfg.max_amplitude).reshape(self.wells, -1, 1)
        reach = self.cfg.axon_reach_um * amps.sqrt()
        if self.cfg.stim_mode in ("axon_p", "soma_p"):
            p = torch.sigmoid((reach - self.axon_dist3) / (self.cfg.recruit_softness * reach).clamp_min(1e-6)) * (amps > 0)
            return torch.rand(p.shape, generator=self.gen, device=self.device) < p
        return self.axon_dist3 < reach

    def stim_current(self, amplitudes: torch.Tensor) -> torch.Tensor:
        if self.axon_dist3 is not None:
            return (self.cfg.stim_current * self.axon_fired(amplitudes).any(1)).reshape(-1).float()
        amps = amplitudes.clamp(0.0, self.cfg.max_amplitude).reshape(self.wells, 1, -1)
        return torch.bmm(amps, self.drive3).reshape(-1)

    def record(self, spikes: torch.Tensor, dt_ms: float) -> torch.Tensor:
        if self.amp3 is not None:
            raise ValueError("use record_step with detect_mode='amplitude'")
        hits = torch.zeros(self.n_channels, dtype=torch.long, device=self.device)
        n_idx = spikes.nonzero(as_tuple=True)[0]
        if len(n_idx):
            p = self.detect3[n_idx // self.neurons_per_well, :, n_idx % self.neurons_per_well]
            s, c = (torch.rand(p.shape, generator=self.gen, device=self.device) < p).nonzero(as_tuple=True)
            hits.index_add_(0, (n_idx[s] // self.neurons_per_well) * self.channels_per_well + c,
                            torch.ones_like(c))
        fp = torch.rand(self.n_channels, generator=self.gen, device=self.device) < self.cfg.false_positive_hz * dt_ms * 1e-3
        hits = hits + fp.long()
        hits[torch.from_numpy(self.dead).to(self.device)] = 0
        return hits

    def record_step(self, raster: torch.Tensor, blank: torch.Tensor, dt_ms: float) -> tuple[np.ndarray, np.ndarray]:
        if self.amp3 is not None:
            return self.threshold_step(raster, blank, dt_ms)
        live = raster & ~blank[:, None]
        s_idx, n_idx = live.nonzero(as_tuple=True)
        ch_out, st_out = [], []
        for i in range(0, len(n_idx), 32768):
            ni, si = n_idx[i : i + 32768], s_idx[i : i + 32768]
            well = ni // self.neurons_per_well
            p = self.detect3[well, :, ni % self.neurons_per_well]
            hit_k, hit_c = (torch.rand(p.shape, generator=self.gen, device=self.device) < p).nonzero(as_tuple=True)
            ch_out.append(well[hit_k] * self.channels_per_well + hit_c)
            st_out.append(si[hit_k])
            del p
        fp = torch.rand((raster.shape[0], self.n_channels), generator=self.gen, device=self.device)
        fp = (fp < self.cfg.false_positive_hz * dt_ms * 1e-3) & ~blank[:, None]
        fp_s, fp_c = fp.nonzero(as_tuple=True)
        ch_out.append(fp_c)
        st_out.append(fp_s)
        ch = torch.cat(ch_out).cpu().numpy()
        st = torch.cat(st_out).cpu().numpy()
        keep = ~self.dead[ch]
        return ch[keep], st[keep]

    def threshold_step(self, raster: torch.Tensor, blank: torch.Tensor, dt_ms: float, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
        if not raster.shape[0]:
            return np.zeros(0, int), np.zeros(0, int)
        cfg, K, N, C = self.cfg, self.wells, self.neurons_per_well, self.channels_per_well
        thr = 10.0 * cfg.threshold_sd * cfg.noise_uv
        hits = []
        for a in range(0, raster.shape[0], chunk):
            r = raster[a:a + chunk]
            sig = torch.cat([r[:, w * N:(w + 1) * N].double() @ self.amp3[w].T for w in range(K)], dim=1)
            sig = sig + 10.0 * cfg.noise_uv * torch.randn(sig.shape, generator=self.gen, device=self.device, dtype=torch.float64)
            over = (sig >= thr) & ~blank[a:a + chunk, None]
            if cfg.false_positive_hz:
                over |= (torch.rand(sig.shape, generator=self.gen, device=self.device) < cfg.false_positive_hz * dt_ms * 1e-3) & ~blank[
                    a:a + chunk, None]
            s, c = over.nonzero(as_tuple=True)
            hits.append(torch.stack([s + a, c], 1))
        sc = torch.cat(hits)
        u = torch.rand(len(sc), generator=self.gen, device=self.device).cpu().numpy()
        st, ch = sc[:, 0].cpu().numpy(), sc[:, 1].cpu().numpy()
        keep = ~self.dead[ch]
        order = np.lexsort((st, ch))
        t = self.clock_ms + st * dt_ms
        for i in order:
            c = ch[i]
            if not keep[i]:
                continue
            if t[i] - self.last_kept[c] < cfg.dead_ms and u[i] >= cfg.dead_keep:
                keep[i] = False
            else:
                self.last_kept[c] = t[i]
        self.clock_ms += raster.shape[0] * dt_ms
        return ch[keep], st[keep]

    def detector_state(self) -> dict | None:
        return None if self.last_kept is None else {"last_kept": self.last_kept.copy(), "clock_ms": self.clock_ms}

    def load_detector_state(self, st: dict | None) -> None:
        if st is not None:
            self.last_kept[:] = st["last_kept"]
            self.clock_ms = st["clock_ms"]

    def neurons_near(self, channel: int, radius_um: float) -> torch.Tensor:
        threshold = self.cfg.stim_current * math.exp(-radius_um / self.cfg.stim_length_um)
        w, c = divmod(int(channel), self.channels_per_well)
        return (self.drive3[w, c] >= threshold).nonzero(as_tuple=True)[0] + w * self.neurons_per_well
