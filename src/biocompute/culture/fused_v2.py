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
                    ib_mask_ptr, ib_d_ptr, ib_p_ptr, ib_s_ptr,
                    rnd, rndn, i_ext, hist, spikes, n,
                    e_leak, e_exc, e_ga, e_gb, e_k, nmda_ratio, nmda_norm, mg_c, mg_k, gb_ratio, gb_norm,
                    d_ampa, d_nr, d_nd, d_ga, d_gbr, d_gbd, d_adapt, bg_p, bg_ns, delta_t, v_peak, dt,
                    ib_plat, ib_sahp, d_ib_d, a_ib_d, ib_a_up, ib_a_dn, d_ib_s, a_ib_s, ib_gb_shunt, ib_self_kick,
                    NMDA: tl.constexpr, GABAB: tl.constexpr, ADAPT: tl.constexpr, EXPO: tl.constexpr, BG: tl.constexpr,
                    EXT: tl.constexpr, IB: tl.constexpr, IB_MG: tl.constexpr, IB_GB: tl.constexpr, BLOCK: tl.constexpr):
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
    if IB:
        ibm = tl.load(ib_mask_ptr + offs, mask=m)
        ibp = tl.load(ib_p_ptr + offs, mask=m)
        ibs = tl.load(ib_s_ptr + offs, mask=m)
        cur = cur + ibm * (ibp * ib_plat - ibs * ib_sahp)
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
    if IB:
        if NMDA:
            if IB_MG:
                gn_ib = tl.maximum(gn, 0.0)
            else:
                gn_ib = tl.maximum((na - nb) * nmda_norm, 0.0)
        else:
            gn_ib = tl.zeros_like(vn)
        if IB_GB:
            gb_pos = tl.maximum(gb, 0.0)
            gn_ib = libdevice.div_rn(gn_ib, 1.0 + gb_pos * ib_gb_shunt)
        ibd = tl.load(ib_d_ptr + offs, mask=m) * d_ib_d + gn_ib * a_ib_d + (spf * ibm) * ib_self_kick
        num_arg = ibd + ibp * 0.72 - 1.0 - ibs * 1.5
        if IB_GB:
            num_arg = num_arg - gb_pos * ib_gb_shunt
        arg = tl.minimum(tl.maximum(libdevice.div_rn(num_arg, 0.14), -20.0), 20.0)
        drv = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-arg))
        sr = tl.where(drv > ibp, ib_a_up, ib_a_dn)
        ibp_n = tl.minimum(tl.maximum(ibp + (drv - ibp) * sr, 0.0), 1.0)
        ibs_n = tl.minimum(tl.maximum(ibs * d_ib_s + ibp_n * a_ib_s, 0.0), 2.0)
        tl.store(ib_d_ptr + offs, ibd, mask=m)
        tl.store(ib_p_ptr + offs, ibp_n, mask=m)
        tl.store(ib_s_ptr + offs, ibs_n, mask=m)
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
        cu.alive.view(torch.int8), cu.ib_mask, cu.ib_d, cu.ib_p, cu.ib_s,
        dummy if rnd is None else rnd, rndn, dummy if i_ext is None else i_ext, cu.history[head],
        spikes, n,
        _f32(cfg.e_leak_mv), _f32(cfg.e_exc_mv), _f32(cfg.e_gaba_a_mv), _f32(cfg.e_gaba_b_mv), _f32(cfg.e_k_mv),
        _f32(cfg.nmda_ratio), _f32(c["nmda_norm"]), _f32(c["mg_c"]), _f32(c["mg_k"]), _f32(cfg.gaba_b_ratio),
        _f32(c["gaba_b_norm"]), _f32(c["d_ampa"]), _f32(c["d_nr"]), _f32(c["d_nd"]), _f32(c["d_ga"]), _f32(c["d_gbr"]),
        _f32(c["d_gbd"]), _f32(c["d_adapt"]), _f32(c["bg_p"]), _f32(cfg.background_ns), _f32(cfg.delta_t_mv) or 1.0,
        _f32(cfg.v_peak_mv), _f32(cfg.dt_ms),
        _f32(cfg.ib_plat_pa), _f32(cfg.ib_sahp_pa), _f32(c["d_ib_d"]), _f32(c["a_ib_d"]),
        _f32(c["ib_a_up"]), _f32(c["ib_a_dn"]), _f32(c["d_ib_s"]), _f32(c["a_ib_s"]),
        _f32(cfg.ib_gb_shunt), _f32(cfg.ib_self_kick),
        **f, BLOCK=BLOCK, enable_fp_fusion=False)
    return spikes.view(torch.bool)


@triton.jit
def _stdp_traces(x_pre, y_post, y_slow, x_fast, sp_ptr, n, dec_p, dec_m, dec_s, dec_f,
                 ADD: tl.constexpr, TRIPLET: tl.constexpr, FAST: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    if ADD:
        s = (tl.load(sp_ptr + offs, mask=m) != 0).to(tl.float32)
        tl.store(x_pre + offs, tl.load(x_pre + offs, mask=m) + s, mask=m)
        tl.store(y_post + offs, tl.load(y_post + offs, mask=m) + s, mask=m)
        if TRIPLET:
            tl.store(y_slow + offs, tl.load(y_slow + offs, mask=m) + s, mask=m)
        if FAST:
            tl.store(x_fast + offs, tl.load(x_fast + offs, mask=m) + s, mask=m)
    else:
        tl.store(x_pre + offs, tl.load(x_pre + offs, mask=m) * dec_p, mask=m)
        tl.store(y_post + offs, tl.load(y_post + offs, mask=m) * dec_m, mask=m)
        if TRIPLET:
            tl.store(y_slow + offs, tl.load(y_slow + offs, mask=m) * dec_s, mask=m)
        if FAST:
            tl.store(x_fast + offs, tl.load(x_fast + offs, mask=m) * dec_f, mask=m)


@triton.jit
def _stdp_apply(syn, m, sp_pre, sp_post, pre_idx, post_idx, w_ptr, a_vals, a_pos,
                plastic, syn_exc, exc, w_cap, x_pre, y_post, y_slow, x_fast, alpha,
                a_plus, a_minus, w_ref, fast_a, istdp_eta, w_max,
                MULT: tl.constexpr, TRIPLET: tl.constexpr, REV: tl.constexpr, FAST: tl.constexpr,
                ISTDP: tl.constexpr, IE_ONLY: tl.constexpr):
    w = tl.load(w_ptr + syn, mask=m, other=0.0)
    yp = tl.load(y_post + post_idx, mask=m, other=0.0)
    xp = tl.load(x_pre + pre_idx, mask=m, other=0.0)
    dep = (a_minus * yp) * sp_pre
    if MULT:
        dep = dep * (w * w_ref)
    pot = (a_plus * xp) * sp_post
    if TRIPLET:
        pot = pot * tl.load(y_slow + post_idx, mask=m, other=0.0)
    if REV:
        dw = dep - pot
    else:
        dw = pot - dep
    if FAST:
        dw = dw + (fast_a * tl.load(x_fast + pre_idx, mask=m, other=0.0)) * sp_post
    pl = (tl.load(plastic + syn, mask=m, other=0) != 0).to(tl.float32)
    dw = dw * pl
    if ISTDP:
        al = tl.load(alpha + post_idx, mask=m, other=0.0)
        dw_i = sp_pre * (yp - al) + sp_post * xp
        se = tl.load(syn_exc + syn, mask=m, other=1)
        if IE_ONLY:
            ie = (se == 0) & (tl.load(exc + post_idx, mask=m, other=0) != 0)
        else:
            ie = se == 0
        dw = tl.where(ie, dw + istdp_eta * dw_i, dw)
    wn = tl.minimum(tl.maximum(w + dw * w_max, 0.0), tl.load(w_cap + syn, mask=m, other=w_max))
    tl.store(w_ptr + syn, wn, mask=m)
    tl.store(a_vals + tl.load(a_pos + syn, mask=m, other=0), wn, mask=m)


@triton.jit
def _stdp_fired(sp_ptr, ord_pre, ptr_pre, ord_post, ptr_post, pre_arr, post_arr, w_ptr, a_vals, a_pos,
                plastic, syn_exc, exc, w_cap, x_pre, y_post, y_slow, x_fast, alpha,
                a_plus, a_minus, w_ref, fast_a, istdp_eta, w_max,
                MULT: tl.constexpr, TRIPLET: tl.constexpr, REV: tl.constexpr, FAST: tl.constexpr,
                ISTDP: tl.constexpr, IE_ONLY: tl.constexpr, SBLK: tl.constexpr):
    pid = tl.program_id(0)
    if tl.load(sp_ptr + pid) == 0:
        return
    p0 = tl.load(ptr_post + pid)
    p1 = tl.load(ptr_post + pid + 1)
    k = p0
    while k < p1:
        offs = k + tl.arange(0, SBLK)
        m = offs < p1
        syn = tl.load(ord_post + offs, mask=m, other=0)
        pr = tl.load(pre_arr + syn, mask=m, other=0)
        sp_pr = (tl.load(sp_ptr + pr, mask=m, other=0) != 0).to(tl.float32)
        sp_po = tl.zeros([SBLK], dtype=tl.float32) + 1.0
        po = tl.zeros([SBLK], dtype=tl.int64) + pid
        _stdp_apply(syn, m, sp_pr, sp_po, pr, po, w_ptr, a_vals, a_pos, plastic, syn_exc, exc, w_cap,
                    x_pre, y_post, y_slow, x_fast, alpha, a_plus, a_minus, w_ref, fast_a, istdp_eta, w_max,
                    MULT, TRIPLET, REV, FAST, ISTDP, IE_ONLY)
        k += SBLK
    q0 = tl.load(ptr_pre + pid)
    q1 = tl.load(ptr_pre + pid + 1)
    k = q0
    while k < q1:
        offs = k + tl.arange(0, SBLK)
        m = offs < q1
        syn = tl.load(ord_pre + offs, mask=m, other=0)
        po = tl.load(post_arr + syn, mask=m, other=0)
        m = m & (tl.load(sp_ptr + po, mask=m, other=1) == 0)
        sp_pr = tl.zeros([SBLK], dtype=tl.float32) + 1.0
        sp_po = tl.zeros([SBLK], dtype=tl.float32)
        pr = tl.zeros([SBLK], dtype=tl.int64) + pid
        _stdp_apply(syn, m, sp_pr, sp_po, pr, po, w_ptr, a_vals, a_pos, plastic, syn_exc, exc, w_cap,
                    x_pre, y_post, y_slow, x_fast, alpha, a_plus, a_minus, w_ref, fast_a, istdp_eta, w_max,
                    MULT, TRIPLET, REV, FAST, ISTDP, IE_ONLY)
        k += SBLK


@triton.jit
def _het_fired(sp_ptr, z_ptr, ord_ep, ptr_ep, w_ptr, w0_ptr, a_vals, a_pos, beta, power,
               CUBE: tl.constexpr, SBLK: tl.constexpr):
    pid = tl.program_id(0)
    if tl.load(sp_ptr + pid) == 0:
        return
    zv = tl.load(z_ptr + pid)
    zp = (zv * zv) * zv if CUBE else libdevice.pow(zv, power)
    kv = tl.minimum(beta * zp, 1.0)
    p0 = tl.load(ptr_ep + pid)
    p1 = tl.load(ptr_ep + pid + 1)
    k = p0
    while k < p1:
        offs = k + tl.arange(0, SBLK)
        m = offs < p1
        syn = tl.load(ord_ep + offs, mask=m, other=0)
        w = tl.load(w_ptr + syn, mask=m, other=0.0)
        w0 = tl.load(w0_ptr + syn, mask=m, other=0.0)
        wn = w - kv * (w - w0)
        tl.store(w_ptr + syn, wn, mask=m)
        tl.store(a_vals + tl.load(a_pos + syn, mask=m, other=0), wn, mask=m)
        k += SBLK


@triton.jit
def _het_z(z_ptr, sp_ptr, n, dec, ADD: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    if ADD:
        tl.store(z_ptr + offs, tl.load(z_ptr + offs, mask=m) + (tl.load(sp_ptr + offs, mask=m) != 0).to(tl.float32), mask=m)
    else:
        tl.store(z_ptr + offs, tl.load(z_ptr + offs, mask=m) * dec, mask=m)


def _ensure_syn_lookup(cu):
    if getattr(cu, "_syn_lookup", None) is None:
        cu.synapses_of(torch.zeros(0, dtype=torch.long, device=cu.device))
    return cu._syn_lookup


def stdp_step_v2(rule, cu, spikes: torch.Tensor) -> None:
    A = cu._delivery_matrix()
    a_pos = cu._A_cache[2][3]
    (ord_pre, ptr_pre), (ord_post, ptr_post) = _ensure_syn_lookup(cu)
    n, sp = cu.n, spikes.view(torch.int8)
    dummy = rule.x_pre
    trip, fast = bool(rule.triplet_tau_ms), bool(rule.fast_a)
    ys = rule.y_slow if trip else dummy
    xf = rule.x_fast if fast else dummy
    ds = _f32(rule.dec_slow) if trip else _f32(1.0)
    df = _f32(rule.dec_fast) if fast else _f32(1.0)
    grid_n = (triton.cdiv(n, BLOCK),)
    _stdp_traces[grid_n](rule.x_pre, rule.y_post, ys, xf, sp, n, _f32(rule.dec_plus), _f32(rule.dec_minus), ds, df,
                         ADD=False, TRIPLET=trip, FAST=fast, BLOCK=BLOCK, enable_fp_fusion=False)
    _stdp_fired[(n,)](sp, ord_pre, ptr_pre, ord_post, ptr_post, cu.pre, cu.post, cu.w, A.values(), a_pos,
                      rule.plastic.view(torch.int8), cu.syn_exc.view(torch.int8), cu.excitatory.view(torch.int8),
                      rule.w_cap, rule.x_pre, rule.y_post, ys, xf, rule.alpha,
                      _f32(rule.a_plus), _f32(rule.a_minus), _f32(1.0 / rule.w_ref), _f32(rule.fast_a),
                      _f32(rule.istdp_eta), _f32(cu.cfg.w_max),
                      MULT=bool(rule.multiplicative), TRIPLET=trip, REV=bool(rule.reversed), FAST=fast,
                      ISTDP=bool(rule.istdp_eta), IE_ONLY=bool(rule.istdp_ie_only), SBLK=64, enable_fp_fusion=False)
    _stdp_traces[grid_n](rule.x_pre, rule.y_post, ys, xf, sp, n, _f32(rule.dec_plus), _f32(rule.dec_minus), ds, df,
                         ADD=True, TRIPLET=trip, FAST=fast, BLOCK=BLOCK, enable_fp_fusion=False)
    k = rule.forget_every
    if rule.forget and int(round(cu.t_ms / cu.cfg.dt_ms)) % k == k - 1:
        cu.w += (cu.w0 - cu.w) * (1.0 - (1.0 - rule.forget) ** k)


def het_step_v2(rule, cu, spikes: torch.Tensor) -> None:
    A = cu._delivery_matrix()
    a_pos = cu._A_cache[2][3]
    if getattr(cu, "_exc_post_lookup", None) is None:
        exc_syn = cu.syn_exc.nonzero(as_tuple=True)[0]
        p = cu.post[exc_syn]
        order = exc_syn[torch.argsort(p, stable=True)]
        ptr = torch.zeros(cu.n + 1, dtype=torch.long, device=cu.device)
        ptr[1:] = torch.cumsum(torch.bincount(p, minlength=cu.n), 0)
        cu._exc_post_lookup = (order, ptr)
    ord_ep, ptr_ep = cu._exc_post_lookup
    n, sp = cu.n, spikes.view(torch.int8)
    grid_n = (triton.cdiv(n, BLOCK),)
    _het_z[grid_n](rule.z, sp, n, _f32(rule.dec), ADD=False, BLOCK=BLOCK, enable_fp_fusion=False)
    _het_fired[(n,)](sp, rule.z, ord_ep, ptr_ep, cu.w, cu.w0, A.values(), a_pos, _f32(rule.beta), _f32(rule.power),
                     CUBE=(rule.power == 3.0), SBLK=64, enable_fp_fusion=False)
    _het_z[grid_n](rule.z, sp, n, _f32(rule.dec), ADD=True, BLOCK=BLOCK, enable_fp_fusion=False)
