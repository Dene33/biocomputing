from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from biocompute.culture.fused import BLOCK, _f32


@triton.jit
def _stp(x_ptr, u_ptr, u0_ptr, rec_ptr, ef_ptr, hist, offs, m, sp, spf):
    u0 = tl.load(u0_ptr + offs, mask=m)
    uf = (tl.load(u_ptr + offs, mask=m) - u0) * tl.load(ef_ptr + offs, mask=m) + u0
    x = tl.load(x_ptr + offs, mask=m)
    eff = (uf * x) * spf
    tl.store(u_ptr + offs, tl.where(sp, uf + (1.0 - uf) * u0, uf), mask=m)
    x = x - eff
    x = x + (1.0 - x) * tl.load(rec_ptr + offs, mask=m)
    tl.store(x_ptr + offs, x, mask=m)
    tl.store(hist + offs, eff, mask=m)


@triton.jit
def _neuron_step_v2(out, v_ptr, ref_ptr, g_ampa, nmda_a, nmda_b, g_gaba_a, gaba_b_a, gaba_b_b, g_adapt,
                    x_e, u_e, x_i, u_i, u0_e, rec_e, ef_e, u0_i, rec_i, ef_i,
                    g_leak, dt_c, v_th, v_reset, t_ref, tonic, excit, noise, adapt_inc, alive_ptr,
                    rnd, rndn, i_ext, hist, spikes, n,
                    e_leak, e_exc, e_ga, e_gb, e_k, nmda_ratio, nmda_norm, mg_c, mg_k, gb_ratio, gb_norm,
                    d_ampa, d_nr, d_nd, d_ga, d_gbr, d_gbd, d_adapt, bg_p, bg_ns, delta_t, v_peak, dt,
                    NMDA: tl.constexpr, GABAB: tl.constexpr, ADAPT: tl.constexpr, EXPO: tl.constexpr, BG: tl.constexpr,
                    EXT: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    oe = tl.load(out + offs, mask=m)
    oi = tl.load(out + n + offs, mask=m)
    v = tl.load(v_ptr + offs, mask=m)
    ga = tl.load(g_ampa + offs, mask=m) + oe
    if BG:
        ga = ga + tl.where(tl.load(rnd + offs, mask=m) < bg_p, bg_ns, 0.0)
    gl = tl.load(g_leak + offs, mask=m)
    gt = gl + ga
    num = gl * e_leak + ga * e_exc
    if NMDA:
        na = tl.load(nmda_a + offs, mask=m) + oe * nmda_ratio
        nb = tl.load(nmda_b + offs, mask=m) + oe * nmda_ratio
        mg = libdevice.div_rn(1.0, libdevice.exp(v * mg_k) * mg_c + 1.0)
        gn = ((na - nb) * nmda_norm) * mg
        gt = gt + gn
        num = num + gn * e_exc
    gg = tl.load(g_gaba_a + offs, mask=m) + oi
    gt = gt + gg
    num = num + gg * e_ga
    if GABAB:
        ba = tl.load(gaba_b_a + offs, mask=m) + oi * gb_ratio
        bb = tl.load(gaba_b_b + offs, mask=m) + oi * gb_ratio
        gb = (ba - bb) * gb_norm
        gt = gt + gb
        num = num + gb * e_gb
    if ADAPT:
        gk = tl.load(g_adapt + offs, mask=m)
        gt = gt + gk
        num = num + gk * e_k
    cur = tl.load(tonic + offs, mask=m) + tl.load(excit + offs, mask=m)
    if EXT:
        cur = cur + tl.load(i_ext + offs, mask=m)
    vth = tl.load(v_th + offs, mask=m)
    if EXPO:
        cur = cur + (gl * delta_t) * libdevice.exp(tl.minimum(libdevice.div_rn(v - vth, delta_t), 20.0))
    num = num + cur
    vinf = libdevice.div_rn(num, gt)
    vn = vinf + (v - vinf) * libdevice.exp(-(gt * tl.load(dt_c + offs, mask=m)))
    vn = vn + tl.load(noise + offs, mask=m) * tl.load(rndn + offs, mask=m)
    r = tl.load(ref_ptr + offs, mask=m)
    refr = r > 0.0
    vr = tl.load(v_reset + offs, mask=m)
    vn = tl.where(refr, vr, vn)
    if EXPO:
        thr = tl.zeros_like(vn) + v_peak
    else:
        thr = vth
    alive = tl.load(alive_ptr + offs, mask=m) != 0
    sp = (vn >= thr) & (r <= 0.0) & alive
    vn = tl.where(sp, vr, vn)
    tl.store(ref_ptr + offs, tl.where(sp, tl.load(t_ref + offs, mask=m), tl.maximum(r - dt, 0.0)), mask=m)
    tl.store(v_ptr + offs, tl.where(alive, vn, e_leak), mask=m)
    tl.store(g_ampa + offs, ga * d_ampa, mask=m)
    if NMDA:
        tl.store(nmda_a + offs, na * d_nd, mask=m)
        tl.store(nmda_b + offs, nb * d_nr, mask=m)
    tl.store(g_gaba_a + offs, gg * d_ga, mask=m)
    if GABAB:
        tl.store(gaba_b_a + offs, ba * d_gbd, mask=m)
        tl.store(gaba_b_b + offs, bb * d_gbr, mask=m)
    if ADAPT:
        tl.store(g_adapt + offs, gk * d_adapt + tl.where(sp, tl.load(adapt_inc + offs, mask=m), 0.0), mask=m)
    spf = sp.to(tl.float32)
    _stp(x_e, u_e, u0_e, rec_e, ef_e, hist, offs, m, sp, spf)
    _stp(x_i, u_i, u0_i, rec_i, ef_i, hist + n, offs, m, sp, spf)
    tl.store(spikes + offs, sp.to(tl.int8), mask=m)


def neuron_step_v2(cu, out: torch.Tensor, rnd: torch.Tensor | None, rndn: torch.Tensor, i_ext: torch.Tensor | None,
                   head: int) -> torch.Tensor:
    cfg, n, c, f = cu.cfg, cu.n, cu.constants(), cu.flags(i_ext)
    spikes = torch.empty(n, dtype=torch.int8, device=cu.device)
    dummy = cu.v
    (u0e, rece, efe), (u0i, reci, efi) = cu.stp_param
    _neuron_step_v2[(triton.cdiv(n, BLOCK),)](
        out, cu.v, cu.ref, cu.g_ampa, cu.nmda_a, cu.nmda_b, cu.g_gaba_a, cu.gaba_b_a, cu.gaba_b_b, cu.g_adapt,
        cu.x_e, cu.u_e, cu.x_i, cu.u_i, u0e, rece, efe, u0i, reci, efi,
        cu.g_leak, cu.dt_c, cu.v_th, cu.v_reset, cu.t_ref, cu.tonic, cu.excitability, cu.noise_scale, cu.adapt_inc,
        cu.alive.view(torch.int8), dummy if rnd is None else rnd, rndn, dummy if i_ext is None else i_ext, cu.history[head],
        spikes, n,
        _f32(cfg.e_leak_mv), _f32(cfg.e_exc_mv), _f32(cfg.e_gaba_a_mv), _f32(cfg.e_gaba_b_mv), _f32(cfg.e_k_mv),
        _f32(cfg.nmda_ratio), _f32(c["nmda_norm"]), _f32(c["mg_c"]), _f32(c["mg_k"]), _f32(cfg.gaba_b_ratio),
        _f32(c["gaba_b_norm"]), _f32(c["d_ampa"]), _f32(c["d_nr"]), _f32(c["d_nd"]), _f32(c["d_ga"]), _f32(c["d_gbr"]),
        _f32(c["d_gbd"]), _f32(c["d_adapt"]), _f32(c["bg_p"]), _f32(cfg.background_ns), _f32(cfg.delta_t_mv) or 1.0,
        _f32(cfg.v_peak_mv), _f32(cfg.dt_ms), **f, BLOCK=BLOCK, enable_fp_fusion=False)
    return spikes.view(torch.bool)
