from __future__ import annotations

import math

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

BLOCK = 1024


@triton.jit
def _neuron_step(out, i_exc, i_inh, i_nmda, i_adapt, stp_x, stp_uf, v_ptr, u_ptr, a_ptr, b_ptr, c_ptr, d_ptr,
                 alive_ptr, excit, noise, rnd, rndn, i_ext, hist, spikes, n,
                 bg_p, bg_w, nmda_ratio, mg_c, mg_k, c004, c5, c140, half_dt, dt, v_peak, v_dead,
                 e_exc, e_inh, e_nmda, e_adapt, adapt_inc, stp_u, e_f, rec, inv_u,
                 NMDA: tl.constexpr, ADAPT: tl.constexpr, STF: tl.constexpr, EXT: tl.constexpr,
                 BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    oe = tl.load(out + offs, mask=m)
    ie = tl.load(i_exc + offs, mask=m) + oe
    ii = tl.load(i_inh + offs, mask=m) + tl.load(out + n + offs, mask=m)
    bg = tl.load(rnd + offs, mask=m) < bg_p
    cur = ie - ii
    cur = cur + tl.where(bg, bg_w, 0.0)
    cur = cur + tl.load(noise + offs, mask=m) * tl.load(rndn + offs, mask=m)
    cur = cur + tl.load(excit + offs, mask=m)
    v = tl.load(v_ptr + offs, mask=m)
    u = tl.load(u_ptr + offs, mask=m)
    if NMDA:
        inm = tl.load(i_nmda + offs, mask=m) + oe * nmda_ratio
        mg = libdevice.div_rn(1.0, libdevice.exp(v * mg_k) * mg_c + 1.0)
        cur = cur + mg * inm
    if ADAPT:
        ia = tl.load(i_adapt + offs, mask=m)
        cur = cur - ia
    if EXT:
        cur = cur + tl.load(i_ext + offs, mask=m)
    for _ in tl.static_range(2):
        v = v + half_dt * ((((v * c004) * v + v * c5) + c140) - u + cur)
    a = tl.load(a_ptr + offs, mask=m)
    b = tl.load(b_ptr + offs, mask=m)
    u = u + (a * dt) * (b * v - u)
    alive = tl.load(alive_ptr + offs, mask=m) != 0
    sp = (v >= v_peak) & alive
    v = tl.where(sp, tl.load(c_ptr + offs, mask=m), v)
    u = tl.where(sp, u + tl.load(d_ptr + offs, mask=m), u)
    v = tl.where(alive, v, v_dead)
    tl.store(v_ptr + offs, v, mask=m)
    tl.store(u_ptr + offs, u, mask=m)
    tl.store(i_exc + offs, ie * e_exc, mask=m)
    tl.store(i_inh + offs, ii * e_inh, mask=m)
    if NMDA:
        tl.store(i_nmda + offs, inm * e_nmda, mask=m)
    if ADAPT:
        tl.store(i_adapt + offs, ia * e_adapt + tl.where(sp, adapt_inc, 0.0), mask=m)
    spf = sp.to(tl.float32)
    x = tl.load(stp_x + offs, mask=m)
    if STF:
        uf = (tl.load(stp_uf + offs, mask=m) - stp_u) * e_f + stp_u
        eff = (uf * x) * spf
        tl.store(stp_uf + offs, tl.where(sp, uf + (1.0 - uf) * stp_u, uf), mask=m)
    else:
        eff = (x * stp_u) * spf
    x = x - eff
    x = x + (1.0 - x) * rec
    tl.store(stp_x + offs, x, mask=m)
    tl.store(hist + offs, eff * inv_u, mask=m)
    tl.store(spikes + offs, sp.to(tl.int8), mask=m)


def _f32(x: float) -> float:
    return float(np.float32(x))


def neuron_step(cu, out: torch.Tensor, rnd: torch.Tensor, rndn: torch.Tensor, i_ext: torch.Tensor | None,
                head: int) -> torch.Tensor:
    cfg, dt, n = cu.cfg, cu.cfg.dt_ms, cu.n
    spikes = torch.empty(n, dtype=torch.int8, device=cu.device)
    dummy = cu.v
    _neuron_step[(triton.cdiv(n, BLOCK),)](
        out, cu.i_exc, cu.i_inh, cu.i_nmda, cu.i_adapt, cu.stp_x, cu.stp_uf, cu.v, cu.u, cu.a, cu.b, cu.c, cu.d,
        cu.alive.view(torch.int8), cu.excitability, cu.noise_scale, rnd, rndn,
        dummy if i_ext is None else i_ext, cu.history[head], spikes, n,
        _f32(cfg.background_rate_hz * dt * 1e-3), _f32(cfg.background_w), _f32(cfg.nmda_ratio),
        _f32(cfg.mg_mM / 3.57), _f32(-0.062), _f32(0.04), 5.0, 140.0, _f32(dt / 2), _f32(dt), 30.0, -70.0,
        _f32(math.exp(-dt / cfg.tau_exc_ms)), _f32(math.exp(-dt / cfg.tau_inh_ms)),
        _f32(math.exp(-dt / cfg.tau_nmda_ms)), _f32(math.exp(-dt / cfg.tau_adapt_ms)), _f32(cfg.adapt_inc),
        _f32(cfg.stp_u), _f32(math.exp(-dt / cfg.stf_tau_ms)) if cfg.stf_tau_ms else 0.0,
        _f32(dt / cfg.stp_tau_rec_ms), float(np.float32(1.0) / np.float32(cfg.stp_u)),
        NMDA=bool(cfg.nmda_ratio), ADAPT=bool(cfg.adapt_inc), STF=bool(cfg.stf_tau_ms), EXT=i_ext is not None,
        BLOCK=BLOCK, enable_fp_fusion=False)
    return spikes.view(torch.bool)
