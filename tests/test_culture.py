import numpy as np
import pytest
import torch

from biocompute.culture.network import OrganoidCulture, make_config
from biocompute.device import SimulatedBiocomputer
from biocompute.mea.electrodes import make_mea_config


def izhikevich_single(a, b, c, d, current, ms=500.0, dt=0.5):
    v, u, spikes = -65.0, b * -65.0, []
    for s in range(int(ms / dt)):
        for _ in range(2):
            v += dt / 2 * (0.04 * v * v + 5 * v + 140 - u + current)
        u += dt * a * (b * v - u)
        if v >= 30:
            spikes.append(s * dt)
            v, u = c, u + d
    return np.array(spikes)


def test_neuron_types_fire_as_izhikevich_describes():
    rs = izhikevich_single(0.02, 0.2, -65, 8, 10)
    fs = izhikevich_single(0.1, 0.2, -65, 2, 10)
    ch = izhikevich_single(0.02, 0.2, -50, 2, 10)
    assert len(fs) > 2 * len(rs)
    isi_rs = np.diff(rs)
    assert isi_rs[-1] > isi_rs[0]
    assert np.diff(ch).min() < 10 and np.diff(ch).max() > 2 * np.diff(ch).min()


def small_culture(**kw):
    return OrganoidCulture(make_config("cpu_2k", n_neurons=400, synapses_per_neuron=30, radius_um=500, **kw))


def test_same_seed_same_spikes():
    a, b = small_culture(seed=3), small_culture(seed=3)
    ra, rb = a.run(200.0), b.run(200.0)
    assert torch.equal(ra, rb)
    c = small_culture(seed=4)
    assert not torch.equal(ra, c.run(200.0))


def test_short_term_depression_depletes_and_recovers():
    c = small_culture()
    spikes = torch.zeros(c.n, dtype=torch.bool)
    spikes[0] = True
    for _ in range(5):
        c.stp_x = c.stp_x - c.cfg.stp_u * c.stp_x * spikes
    depleted = c.stp_x[0].item()
    assert depleted < 0.4
    for _ in range(int(3 * c.cfg.stp_tau_rec_ms / c.cfg.dt_ms)):
        c.substep()
    assert c.stp_x[0].item() > depleted


def test_stimulation_reaches_only_nearby_neurons():
    dev = SimulatedBiocomputer(
        make_config("cpu_2k", n_neurons=1000, radius_um=800, background_rate_hz=0.0, noise_std=0.0),
        make_mea_config("mcs60"),
        keep_raster=True,
    )
    dev.culture.w.zero_()
    ch = 27
    dev.stimulate([ch], [0.0], [1.0])
    dev.step(10.0)
    fired = dev.last_raster.any(0).cpu()
    dist = (dev.culture.pos[:, :2] - torch.tensor(dev.mea.xy[ch])).norm(dim=1)
    assert fired.sum() > 0
    assert dist[fired].max() < 250.0


def test_recording_is_blanked_after_a_pulse():
    dev = SimulatedBiocomputer(make_config("cpu_2k", n_neurons=600, radius_um=800), make_mea_config("mcs60"))
    dev.mea.cfg.false_positive_hz = 5000.0
    dev.stimulate(np.arange(10), np.zeros(10), np.full(10, 0.5))
    block = dev.step(10.0)
    assert len(block.times_ms) > 0
    assert block.times_ms.min() >= dev.mea.cfg.blank_ms - 1e-9


def test_rate_limit_drops_excess_pulses():
    dev = SimulatedBiocomputer(make_config("cpu_2k", n_neurons=300, radius_um=800), make_mea_config("mcs60"))
    dev.stimulate([5] * 4, [0.0, 1.0, 2.0, 5.0], [0.5] * 4)
    dev.step(10.0)
    assert dev.pulses_delivered == 2 and dev.pulses_dropped == 2


def test_gpu_sparse_delivery_matches_per_synapse_reference():
    if not torch.cuda.is_available():
        import pytest

        pytest.skip("no GPU")
    c = OrganoidCulture(make_config("cpu_2k", n_neurons=1500, device="cuda", wells=2, seed=5))
    c.run(50.0)
    c.history = torch.rand_like(c.history) * (torch.rand_like(c.history) < 0.1)
    k = c.cfg.delay_buckets + 1
    released = c.history[(c.head - c.delay + 1) % k, c.pre]
    ref_e = torch.zeros(c.n, device="cuda").index_add_(0, c.post[c.syn_exc], (c.w * released)[c.syn_exc])
    ref_i = torch.zeros(c.n, device="cuda").index_add_(0, c.post[~c.syn_exc], (c.w * released)[~c.syn_exc])
    slots = [(c.head - d + 1) % k for d in range(1, k)]
    out = (c._delivery_matrix() @ c.history[slots].reshape(-1, 1)).squeeze(1)
    assert torch.allclose(out[: c.n], ref_e, atol=1e-3) and torch.allclose(out[c.n :], ref_i, atol=1e-3)
    c.w.mul_(0.5)
    out2 = (c._delivery_matrix() @ c.history[slots].reshape(-1, 1)).squeeze(1)
    assert torch.allclose(out2[: c.n], ref_e * 0.5, atol=1e-3)
    assert not ((c.pre < c.n_per_well) ^ (c.post < c.n_per_well)).any()


def test_saved_state_resumes_spike_for_spike():
    from biocompute.culture.plasticity import STDP

    def make():
        dev = SimulatedBiocomputer(make_config("cpu_2k", n_neurons=400, synapses_per_neuron=30, radius_um=500, seed=5),
                                   make_mea_config("mcs60", seed=5))
        dev.culture.plasticity = STDP(istdp_eta=0.01, w_max_inh=30.0)
        return dev

    a = make()
    a.stimulate([10, 20], [5.0, 50.0], [1.0, 1.0])
    a.step(300.0)
    st, pst = a.state(), a.culture.plasticity.state()
    a.stimulate([10], [7.0], [1.0])
    ref = a.step(300.0)
    b = make()
    b.load_state(st)
    b.culture.plasticity.load_state(b.culture, pst)
    b.stimulate([10], [7.0], [1.0])
    out = b.step(300.0)
    assert np.array_equal(ref.channels, out.channels) and np.array_equal(ref.times_ms, out.times_ms)
    assert torch.equal(a.culture.w, b.culture.w)


def test_inhibitory_plasticity_adds_inhibition_to_neurons_above_target():
    from biocompute.culture.plasticity import STDP

    c = small_culture(seed=6)
    c.plasticity = STDP(a_plus=0.0, a_minus=0.0, istdp_eta=0.01, target_hz=0.1, w_max_inh=30.0)
    raster = c.run(2000.0)
    rate = raster.float().sum(0) / 2.0
    inh = ~c.syn_exc
    dw = (c.w - c.w0)[inh]
    target_rate = rate[c.post[inh]]
    busy = target_rate > 5 * 0.1
    assert busy.any() and dw[busy].mean() > 0
    assert torch.equal(c.w[c.syn_exc], c.w0[c.syn_exc]) or (c.w - c.w0)[c.syn_exc].abs().max() < 1e-3


def _plastic_device(device="cpu", **stdp):
    from biocompute.culture.plasticity import STDP

    dev = SimulatedBiocomputer(make_config("cpu_2k", n_neurons=400, synapses_per_neuron=30, radius_um=500, seed=5,
                                           device=device), make_mea_config("mcs60", seed=5))
    dev.culture.plasticity = STDP(**stdp)
    return dev


def test_sparse_stdp_matches_dense_bit_for_bit():
    for kw in ({"istdp_eta": 0.01, "w_max_inh": 30.0}, {"multiplicative": True}, {}):
        runs = []
        for sparse in (False, True):
            dev = _plastic_device(sparse=sparse, tau_forget_s=float("inf"), **kw)
            ch, n = [], 0.0
            for _ in range(20):
                dev.stimulate(list(range(10, 60, 5)), [0.0] * 10, [1.0] * 10)
                b = dev.step(20.0)
                ch.append(b.channels)
                n += dev.oracle_counts
            runs.append((np.concatenate(ch), None, n, dev.culture.w.clone()))
        (c0, _, n0, w0), (c1, _, n1, w1) = runs
        assert n0.sum() > 100 and (w0 != dev.culture.w0).sum() > 100, kw
        assert np.array_equal(c0, c1) and np.array_equal(n0, n1), kw
        assert torch.equal(w0, w1), kw


def test_batched_forgetting_matches_decay_every_substep():
    ws = []
    for sparse in (False, True):
        dev = _plastic_device(sparse=sparse, a_plus=0.0, a_minus=0.0, tau_forget_s=1.0)
        c = dev.culture
        c.w.copy_((c.w0 * 0.5).clamp(max=c.cfg.w_max))
        dev.step(500.0)
        ws.append(c.w.clone())
    assert torch.allclose(ws[0], ws[1], rtol=1e-5, atol=1e-6)


def test_gpu_delivery_matrix_patched_in_place_equals_rebuild():
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    dev = _plastic_device(device="cuda", istdp_eta=0.01, w_max_inh=30.0)
    dev.stimulate([10, 20], [5.0, 50.0], [1.0, 1.0])
    dev.step(200.0)
    c = dev.culture
    patched = c._delivery_matrix().values().clone()
    c._A_cache = (None, None, c._A_cache[2])
    assert torch.equal(patched, c._delivery_matrix().values())


def test_guard_catches_weights_bounded_below_their_cap(tmp_path):
    import pytest

    from biocompute.culture.plasticity import STDP
    from biocompute.runguard import Guard, GuardFail

    c = small_culture(seed=6)
    stdp = STDP(istdp_eta=0.01, w_max_inh=30.0)
    g = Guard("t", tmp_path)
    inh = (~c.syn_exc).nonzero(as_tuple=True)[0]
    c.w[inh] = torch.minimum(c.w0[inh] * 3.0, torch.full_like(c.w0[inh], 30.0))
    g.culture(c, stdp, rate_hz=5.0)
    c.w[inh] = torch.minimum(c.w0[inh] * 3.0, torch.full_like(c.w0[inh], c.cfg.w_max))
    with pytest.raises(GuardFail):
        g.culture(c, stdp)
    c.w[inh] = c.w0[inh]
    c.v[0] = float("nan")
    with pytest.raises(GuardFail):
        g.culture(c, stdp)


def test_synaptic_scaling_scales_only_ee_weights_onto_neurons_off_target():
    from biocompute.culture.plasticity import SynapticScaling

    c = small_culture(seed=7)
    s = SynapticScaling(eta=1e-3, every_ms=1.2, tau_rate_ms=1e9)
    s.set_targets(c, torch.full((c.n,), 5.0))
    s.on_substep(c, torch.zeros(c.n, dtype=torch.bool))
    q = c.n // 4
    s.rate[:q], s.rate[q:2 * q] = 15.0, 5005.0
    s.on_substep(c, torch.zeros(c.n, dtype=torch.bool))
    ee = c.syn_exc & c.excitatory[c.post]
    for lo, rate in ((0, 15.0), (q, 5005.0)):
        m = ee & (c.post >= lo) & (c.post < lo + q)
        assert m.any()
        torch.testing.assert_close(c.w[m], c.w0[m] * float(np.exp(1e-3 * 1.0 * (5.0 - rate))))
    at = ee & (c.post >= 2 * q)
    torch.testing.assert_close(c.w[at], c.w0[at], rtol=1e-6, atol=0.0)
    assert torch.equal(c.w[~ee], c.w0[~ee])


def test_synaptic_scaling_rate_estimate_tracks_firing():
    from biocompute.culture.plasticity import SynapticScaling

    c = small_culture(seed=7)
    s = SynapticScaling(eta=0.0, tau_rate_ms=500.0)
    s.set_targets(c, torch.zeros(c.n))
    fire = torch.zeros(c.n, dtype=torch.bool)
    for k in range(10000):
        fire[:50] = k % 100 == 0
        s.on_substep(c, fire)
    assert torch.allclose(s.rate[:50], torch.tensor(20.0), rtol=0.1)
    assert float(s.rate[50:].abs().max()) == 0.0
    assert torch.equal(c.w, c.w0)


def test_chain_of_stdp_and_scaling_resumes_exactly():
    import pytest

    from biocompute.culture.plasticity import STDP, Chain, SynapticScaling

    def rules():
        return Chain(STDP(), SynapticScaling(eta=1e-4, every_ms=20.0))

    a = small_culture(seed=8)
    a.plasticity = rules()
    a.plasticity.rules[1].set_targets(a, torch.full((a.n,), 0.5))
    a.run(190.0)
    cst, pst = a.state(), a.plasticity.state()
    a.run(200.0)
    b = small_culture(seed=8)
    b.load_state(cst)
    b.plasticity = rules()
    b.plasticity.load_state(b, pst)
    b.run(200.0)
    assert torch.equal(a.w, b.w)
    stdp_only = small_culture(seed=8)
    stdp_only.plasticity = STDP()
    stdp_only.run(390.0)
    assert not torch.equal(a.w, stdp_only.w)
    with pytest.raises(ValueError):
        Chain(STDP()).load_state(b, pst)


def test_excitatory_input_is_a_fixed_order_sum():
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        c = OrganoidCulture(make_config("cpu_2k", n_neurons=1500, device=device, wells=2, seed=5))
        e = c.syn_exc
        ref = torch.zeros(c.n, dtype=torch.float64, device=device).index_add_(0, c.post[e], c.w[e].double())
        got = c.excitatory_input()
        assert torch.allclose(got.double(), ref, rtol=1e-6, atol=0.0)
        assert all(torch.equal(got, c.excitatory_input()) for _ in range(10))


def test_gpu_plastic_run_repeats_bit_for_bit():
    import pytest

    from biocompute.culture.plasticity import STDP, Chain, SynapticScaling

    if not torch.cuda.is_available():
        pytest.skip("no GPU")

    def run():
        dev = _plastic_device(device="cuda")
        c = dev.culture
        c.plasticity = Chain(STDP(), SynapticScaling(eta=1e-3, every_ms=10.0))
        w_in0 = c.excitatory_input()
        for i in range(8):
            dev.stimulate([10, 20], [5.0, 30.0], [1.0, 1.0])
            dev.step(50.0)
            w_in = c.excitatory_input()
            f = torch.where(w_in > 0, w_in0 / w_in.clamp(min=1e-6), torch.ones_like(w_in))
            c.w[c.syn_exc] *= f[c.post[c.syn_exc]]
        return c.w.clone(), c.v.clone()

    (w1, v1), (w2, v2) = run(), run()
    assert torch.equal(w1, w2) and torch.equal(v1, v2)


def _fingerprint(device, nmda, rule):
    import hashlib

    from biocompute.culture.plasticity import STDP, Chain, SynapticScaling

    dev = SimulatedBiocomputer(make_config("cpu_2k", n_neurons=400, synapses_per_neuron=30, radius_um=500, seed=5,
                                           device=device, nmda_ratio=nmda), make_mea_config("mcs60", seed=5))
    c = dev.culture
    if rule == "add":
        c.plasticity = Chain(STDP(istdp_eta=0.01, w_max_inh=30.0), SynapticScaling(eta=1e-3, every_ms=10.0))
    else:
        c.plasticity = Chain(STDP(multiplicative=True), SynapticScaling(eta=1e-4, every_ms=20.0))
    c.plasticity.rules[1].set_targets(c, torch.full((c.n,), 2.0))
    h = hashlib.sha256()
    for _ in range(10):
        dev.stimulate([10, 20, 30], [5.0, 30.0, 60.0], [1.0, 1.0, 1.0])
        b = dev.step(100.0)
        h.update(b.channels.astype(np.int64).tobytes())
        h.update(b.times_ms.astype(np.float64).tobytes())
    for t in (c.w, c.v, c.u, c.stp_x, c.i_nmda):
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def test_defaults_reproduce_the_runs_before_track_f():
    want = {("cpu", 0.0, "add"): "5ce46fc3e7065238", ("cpu", 0.4, "mult"): "4db11792677215cd",
            ("cuda", 0.0, "add"): "bb198ba6bed066d0", ("cuda", 0.4, "mult"): "5284ced172b48934"}
    for (device, nmda, rule), h in want.items():
        if device == "cuda" and not torch.cuda.is_available():
            continue
        assert _fingerprint(device, nmda, rule) == h, (device, nmda, rule)


def test_fused_gpu_step_equals_the_torch_step_bit_for_bit():
    if not torch.cuda.is_available():
        import pytest

        pytest.skip("no GPU")
    keys = ("v", "u", "i_exc", "i_inh", "i_nmda", "i_adapt", "stp_x", "stp_uf", "history")
    for nmda, adapt, stf in [(0.0, 0.0, 0.0), (0.2, 0.7, 680.0), (0.2, 0.0, 0.0), (0.0, 0.7, 680.0)]:
        cfg = make_config("cpu_2k", device="cuda", seed=3, wells=2, nmda_ratio=nmda, adapt_inc=adapt,
                          stf_tau_ms=stf, background_rate_hz=4.0)
        fused, plain = OrganoidCulture(cfg), OrganoidCulture(cfg)
        plain.fused = False
        assert fused.fused
        for c in (fused, plain):
            c.kill(0.05)
            c.excitability += torch.linspace(-1, 2, c.n, device="cuda")
        ext = torch.zeros(fused.n, device="cuda")
        ext[:300] = 25.0
        n_spikes = 0
        for s in range(1500):
            e = ext if s % 400 < 3 else None
            a, b = fused.substep(e), plain.substep(e)
            n_spikes += int(a.sum())
            assert torch.equal(a, b), (nmda, adapt, stf, s)
        assert n_spikes > 1000
        assert all(torch.equal(getattr(fused, k), getattr(plain, k)) for k in keys), (nmda, adapt, stf)


def _forced_spikes(c, neuron, steps):
    i_ext = torch.zeros(c.n)
    i_ext[neuron] = 1e4
    return [bool(c.substep(i_ext)[neuron]) for _ in range(steps)]


def test_facilitation_leaves_the_first_release_and_boosts_the_next():
    rel = {}
    for tau in (0.0, 500.0):
        c = small_culture(seed=9, stf_tau_ms=tau, background_rate_hz=0.0, noise_std=0.0)
        assert all(_forced_spikes(c, 0, 2))
        first = c.history[(c.head - 1) % c.history.shape[0], 0].item()
        second = c.history[c.head, 0].item()
        rel[tau] = (first, second, c)
    assert rel[0.0][0] == rel[500.0][0] == 1.0
    assert rel[500.0][1] > 1.7 * rel[0.0][1]
    c = rel[500.0][2]
    assert c.stp_uf[0].item() > c.cfg.stp_u
    c.run(2000.0)
    assert abs(c.stp_uf[0].item() - c.cfg.stp_u) < 0.01
    assert torch.equal(rel[0.0][2].stp_uf, torch.full((c.n,), c.cfg.stp_u))


def test_slow_adaptation_lowers_firing():
    drive = torch.full((400,), 6.0)
    counts = [small_culture(seed=10, adapt_inc=a).run(1500.0, lambda s: drive).sum().item() for a in (0.0, 2.0)]
    assert counts[0] > 1000 and counts[1] < 0.8 * counts[0]


def _ee_synapse(c):
    j = int((c.syn_exc & c.excitatory[c.post]).nonzero(as_tuple=True)[0][0])
    return j, int(c.pre[j]), int(c.post[j])


def _spike(c, *neurons):
    s = torch.zeros(c.n, dtype=torch.bool)
    s[list(neurons)] = True
    return s


def test_triplet_potentiation_needs_a_recent_postsynaptic_spike():
    from biocompute.culture.plasticity import STDP

    dws = []
    for y in (0.0, 2.0):
        c = small_culture(seed=11)
        r = STDP(triplet_tau_ms=114.0, tau_forget_s=float("inf"))
        r._setup(c)
        j, a, b = _ee_synapse(c)
        r.x_pre[a], r.y_slow[b] = 1.0, y
        w0 = c.w[j].item()
        r.on_substep(c, _spike(c, b))
        dws.append(c.w[j].item() - w0)
    assert dws[0] == 0.0
    want = 0.01 * r.dec_plus * 2.0 * r.dec_slow * c.cfg.w_max
    assert abs(dws[1] - want) < 1e-5


def test_bcm_scales_depression_with_the_postsynaptic_rate():
    from biocompute.culture.plasticity import STDP

    dws = []
    for rate in (2.0, 4.0):
        c = small_culture(seed=11)
        r = STDP(bcm_tau_ms=1e9, bcm_power=2.0, tau_forget_s=float("inf"))
        r.set_targets(c, torch.full((c.n,), 2.0))
        r._setup(c)
        j, a, b = _ee_synapse(c)
        r.y_post[b], r.bcm_rate[b] = 1.0, rate
        w0 = c.w[j].item()
        r.on_substep(c, _spike(c, a))
        dws.append(c.w[j].item() - w0)
    assert dws[0] < 0 and abs(dws[1] / dws[0] - 4.0) < 1e-3


def test_reversed_window_weakens_pre_before_post_and_strengthens_post_before_pre():
    from biocompute.culture.plasticity import STDP

    def dw(order, **kw):
        c = small_culture(seed=11)
        r = STDP(reversed=True, tau_forget_s=float("inf"), **kw)
        r._setup(c)
        j, a, b = _ee_synapse(c)
        if order == "pre_first":
            r.x_pre[a] = 1.0
            if kw.get("fast_a"):
                r.x_fast[a] = 1.0
            fire = b
        else:
            r.y_post[b] = 1.0
            fire = a
        w0 = c.w[j].item()
        r.on_substep(c, _spike(c, fire))
        return c.w[j].item() - w0

    assert dw("pre_first") < 0 and dw("post_first") > 0
    assert dw("pre_first", fast_a=0.05) > 0


def test_istdp_on_i_to_e_only_leaves_i_to_i_synapses():
    from biocompute.culture.plasticity import STDP

    c = small_culture(seed=6)
    c.plasticity = STDP(a_plus=0.0, a_minus=0.0, istdp_eta=0.01, target_hz=0.1, w_max_inh=30.0, istdp_ie_only=True)
    c.run(1000.0)
    inh = ~c.syn_exc
    ii, ie = inh & ~c.excitatory[c.post], inh & c.excitatory[c.post]
    assert ii.any() and torch.equal(c.w[ii], c.w0[ii])
    assert (c.w[ie] != c.w0[ie]).any()


def test_heterosynaptic_pulls_a_busy_neurons_inputs_toward_w0():
    from biocompute.culture.plasticity import Heterosynaptic

    for z, k_want in ((0.0, 0.0), (3.0, None), (100.0, 1.0)):
        c = small_culture(seed=12)
        h = Heterosynaptic(beta=0.01, tau_ms=33.7, power=3.0)
        h._setup(c)
        _, _, b = _ee_synapse(c)
        into = (c.post == b) & c.syn_exc
        c.w[into] = c.w0[into] * 1.5
        before = c.w.clone()
        h.z[b] = z
        h.on_substep(c, _spike(c, b))
        k = k_want if k_want is not None else min(0.01 * (z * h.dec) ** 3, 1.0)
        torch.testing.assert_close(c.w[into], before[into] - k * (before[into] - c.w0[into]))
        assert torch.equal(c.w[~into], before[~into])


def test_transmitter_induced_adds_delta_per_presynaptic_spike():
    from biocompute.culture.plasticity import TransmitterInduced

    c = small_culture(seed=12)
    _, a, _ = _ee_synapse(c)
    inh_neuron = int((~c.excitatory).nonzero(as_tuple=True)[0][0])
    before = c.w.clone()
    TransmitterInduced(delta=0.05).on_substep(c, _spike(c, a, inh_neuron))
    out = (c.pre == a) & c.syn_exc
    torch.testing.assert_close(c.w[out], (before[out] + 0.05).clamp(max=c.cfg.w_max))
    assert torch.equal(c.w[~out], before[~out])


def test_intrinsic_homeostasis_moves_excitability_toward_target_within_bounds():
    from biocompute.culture.plasticity import IntrinsicHomeostasis

    for max_shift, want in ((10.0, -0.01), (0.005, -0.005)):
        c = small_culture(seed=7)
        ih = IntrinsicHomeostasis(eta=1e-3, every_ms=1.0, tau_rate_ms=1e9, max_shift=max_shift)
        ih.set_targets(c, torch.full((c.n,), 5.0))
        quiet = torch.zeros(c.n, dtype=torch.bool)
        ih.on_substep(c, quiet)
        q = c.n // 4
        ih.rate[:q] = 15.0
        ih.on_substep(c, quiet)
        torch.testing.assert_close(c.excitability[:q], torch.full((q,), want), atol=1e-6, rtol=0)
        assert float(c.excitability[q:].abs().max()) < 1e-6


def test_track_f_rules_and_culture_resume_exactly():
    from biocompute.culture.plasticity import STDP, Chain, Heterosynaptic, IntrinsicHomeostasis, TransmitterInduced

    def make():
        c = small_culture(seed=13, stf_tau_ms=300.0, adapt_inc=0.5)
        c.plasticity = Chain(STDP(triplet_tau_ms=114.0, bcm_tau_ms=5000.0, reversed=True, fast_a=0.02,
                                  istdp_eta=0.01, w_max_inh=30.0, istdp_ie_only=True),
                             Heterosynaptic(beta=1e-3), TransmitterInduced(delta=1e-4),
                             IntrinsicHomeostasis(eta=1e-4, every_ms=20.0))
        return c

    a = make()
    a.run(190.0)
    cst, pst = a.state(), a.plasticity.state()
    assert {"stp_uf", "i_adapt"} <= set(cst)
    a.run(200.0)
    b = make()
    b.load_state(cst)
    b.plasticity.load_state(b, pst)
    b.run(200.0)
    assert torch.equal(a.w, b.w) and torch.equal(a.v, b.v) and torch.equal(a.excitability, b.excitability)
    assert not torch.equal(a.w, a.w0)


def test_new_timing_terms_refuse_the_dense_update():
    import pytest

    from biocompute.culture.plasticity import STDP

    c = small_culture(seed=11)
    c.plasticity = STDP(triplet_tau_ms=114.0, sparse=False)
    with pytest.raises(ValueError):
        c.run(5.0)


def test_fs_organoid_on_fs8_is_four_organoids_of_eight_electrodes():
    dev = SimulatedBiocomputer(make_config("fs_organoid", n_neurons=600, synapses_per_neuron=30, device="cpu", seed=3),
                               make_mea_config("fs8", seed=3))
    m = dev.mea
    assert dev.n_channels == 32 and m.channels_per_well == 8 and m.wells == 4
    assert sorted(np.unique(m.xy[:8, 1], return_counts=True)[1].tolist()) == [2, 2, 4]
    assert (m.detect3.sum(2) > 0).all() and (m.drive3.sum(2) > 0).all()
    xy = m.xy.reshape(4, 8, 2) - m.xy.reshape(4, 8, 2).mean(1, keepdims=True)
    gaps = np.hypot(*(xy[0][:, None] - xy[0][None]).transpose(2, 0, 1))
    assert np.isclose(gaps[gaps > 0].min(), 200.0)
    c = dev.culture
    assert not ((c.pre // c.n_per_well) != (c.post // c.n_per_well)).any()


def _organoid(**kw):
    return OrganoidCulture(make_config("cpu_2k", n_neurons=1200, synapses_per_neuron=40, radius_um=400.0, wells=2, seed=3, **kw))


def test_groups_are_spatial_and_closed_when_the_link_is_zero():
    plain = _organoid()
    c = _organoid(groups=3, group_link=0.0)
    assert torch.equal(plain.pos, c.pos) and torch.equal(plain.excitatory, c.excitatory)
    pre, post = c.pre.cpu(), c.post.cpu()
    assert (c.group[pre] == c.group[post]).all()
    for well in range(2):
        g = c.group[well * 1200 : (well + 1) * 1200]
        sizes = torch.bincount(g, minlength=3)
        assert (sizes > 150).all()
        xy = c.pos[well * 1200 : (well + 1) * 1200, :2]
        own = torch.stack([xy[g == j].mean(0) for j in range(3)])
        assert (torch.cdist(xy, own).argmin(1) == g).float().mean() > 0.95
    assert not torch.equal(c.group[:1200], c.group[1200:])
    assert abs(len(c.pre) / len(plain.pre) - 1) < 0.1
    assert torch.equal(c.group, _organoid(groups=3).group)
    assert not torch.equal(c.group[:1200], OrganoidCulture(make_config("cpu_2k", n_neurons=1200, synapses_per_neuron=40,
                                                                     radius_um=400.0, wells=2, seed=4, groups=3)).group[:1200])


def test_clumps_move_only_the_clumped_neurons_and_modules_nest_inside_groups():
    import hashlib

    def fingerprint(c):
        h = hashlib.sha256()
        for k in ("pos", "group", "pre", "post", "w", "delay"):
            h.update(getattr(c, k).cpu().numpy().tobytes())
        return h.hexdigest()[:16]

    plain = _organoid(groups=3, group_link=0.0)
    assert fingerprint(plain) == "21ff8ca7584b0f93" and fingerprint(_organoid(groups=3, group_link=0.0, group_gap_um=60.0)) == "0a01968de69de78e"
    assert (plain.clump == -1).all() and torch.equal(plain.module, plain.group)
    c = _organoid(groups=3, group_link=0.0, clump_share=0.5, clumps=4, clump_um=30.0)
    assert all(torch.equal(getattr(c, k), getattr(plain, k)) for k in ("excitatory", "a", "b", "c", "d"))
    moved = c.clump >= 0
    assert [int(moved[w * 1200:(w + 1) * 1200].sum()) for w in range(2)] == [600, 600]
    assert torch.equal(c.pos[~moved], plain.pos[~moved]) and torch.equal(c.pos[:, 2], plain.pos[:, 2])
    spread = []
    for w in range(2):
        sl = slice(w * 1200, (w + 1) * 1200)
        xy, own = c.pos[sl, :2] - torch.tensor([w * 10000.0, 0.0]), c.clump[sl]
        assert float(xy.norm(dim=1).max()) <= 400.001
        spread += [(xy[own == j] - xy[own == j].mean(0)).norm(dim=1) / 30.0 for j in range(4)]
    spread = torch.cat(spread)
    assert 0.9 < float(spread.median()) < 1.5 and float((spread > 3).float().mean()) < 0.03
    indeg = torch.bincount(c.post.cpu(), minlength=c.n).float()
    assert indeg[moved].mean() > 1.1 * indeg[~moved].mean()
    m = _organoid(groups=3, group_link=0.0, modules=2, module_link=0.0)
    assert torch.equal(m.pos, plain.pos) and torch.equal(m.group, plain.group) and torch.equal(m.module // 2, m.group)
    assert all((torch.bincount(m.module[w * 1200:(w + 1) * 1200], minlength=6) > 50).all() for w in range(2))
    assert (m.module[m.pre] == m.module[m.post]).all()
    weak = _organoid(groups=3, group_link=0.0, modules=2, module_link=0.05)
    cross = (weak.module[weak.pre] != weak.module[weak.post]).sum()
    assert (weak.group[weak.pre] == weak.group[weak.post]).all() and 0 < cross < 0.05 * len(weak.pre)
    assert fingerprint(_organoid(groups=3, group_link=0.0, modules=2, module_link=1.0)) == fingerprint(plain)


def test_dome_and_density_shells_reshape_only_the_positions():
    plain = _organoid(groups=3, group_link=0.0)
    assert torch.equal(_organoid(groups=3, group_link=0.0, dome_um=0.0, density_shells=()).pos, plain.pos)
    dome = _organoid(groups=3, group_link=0.0, dome_um=250.0)
    assert all(torch.equal(getattr(dome, k), getattr(plain, k)) for k in ("excitatory", "a", "b", "c", "d"))
    assert torch.equal(dome.pos, _organoid(groups=3, group_link=0.0, dome_um=250.0).pos)
    rs = (400.0**2 + 250.0**2) / 500.0
    for w in range(2):
        p = dome.pos[w * 1200:(w + 1) * 1200] - torch.tensor([w * 10000.0, 0.0, 0.0])
        assert float(p[:, 2].min()) >= 0 and float(p[:, 2].max()) <= 250.0
        assert float((p[:, 0] ** 2 + p[:, 1] ** 2 + (p[:, 2] - (250.0 - rs)) ** 2).max()) <= rs * rs + 1e-3
        assert float(p[:, :2].norm(dim=1).max()) <= 400.001
    assert abs(float((dome.pos[:, 2] > 150).float().mean()) - 0.182) < 0.03
    inner = lambda c: float((c.depth(c.pos[:1200]) < 0.5).float().mean())  # noqa: E731
    core = _organoid(groups=3, group_link=0.0, dome_um=250.0, density_shells=(1.0, 0.1))
    assert abs(inner(dome) - 0.125) < 0.03 and abs(inner(core) - 0.125 / 0.2125) < 0.05
    assert len(core.pos) == len(plain.pos) and torch.equal(core.excitatory, plain.excitatory)
    flat = _organoid(groups=3, group_link=0.0, density_shells=(1.0, 0.1))
    assert float(flat.pos[:1200, 2].max()) <= 150.0 and abs(inner(flat) - 0.125 / 0.2125) < 0.05
    edge = torch.tensor([[400.0, 0.0, 0.0], [0.0, 0.0, 250.0], [0.0, 0.0, 0.0], [0.0, 0.0, 125.0]])
    assert torch.allclose(dome.depth(edge), torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=torch.float64), atol=1e-6)


def test_neurons_moved_in_a_dome_stay_inside_at_their_relative_height():
    rs = (400.0**2 + 250.0**2) / 500.0
    dome = _organoid(groups=3, group_link=0.0, dome_um=250.0)
    for kw in (dict(clump_share=0.8, clumps=4, clump_um=30.0), dict(group_gap_um=60.0)):
        c = _organoid(groups=3, group_link=0.0, dome_um=250.0, **kw)
        moved = (c.pos[:, :2] != dome.pos[:, :2]).any(1)
        assert int(moved.sum()) > 100 and torch.equal(c.pos[~moved], dome.pos[~moved])
        for w in range(2):
            p = c.pos[w * 1200:(w + 1) * 1200] - torch.tensor([w * 10000.0, 0.0, 0.0])
            assert float(p[:, 2].min()) >= 0
            assert float((p[:, 0] ** 2 + p[:, 1] ** 2 + (p[:, 2] - (250.0 - rs)) ** 2).max()) <= rs * rs + 1e-2
        off = torch.tensor([10000.0, 0.0]) * (torch.arange(len(c.pos)) >= 1200)[:, None]
        before = dome.pos[moved, 2] / c._top(dome.pos[moved, :2] - off[moved])
        after = c.pos[moved, 2] / c._top(c.pos[moved, :2] - off[moved])
        assert torch.allclose(before.clamp(0, 1), after, atol=1e-3)


def test_group_gap_keeps_neurons_away_from_the_border_and_changes_nothing_else():
    def nearest_across(c):
        out = []
        for w in range(2):
            xy, g = c.pos[w * 1200:(w + 1) * 1200, :2], c.group[w * 1200:(w + 1) * 1200]
            out.append(float(torch.cdist(xy, xy)[g[:, None] != g[None, :]].min()))
            assert len(g.unique()) == 3
            assert float((xy - torch.tensor([w * 10000.0, 0.0])).norm(dim=1).max()) <= 400.001
        return min(out)

    plain, gapped = _organoid(groups=3), _organoid(groups=3, group_gap_um=60.0)
    assert torch.equal(_organoid(groups=3, group_gap_um=0.0).pos, plain.pos)
    assert nearest_across(plain) < 20.0 and nearest_across(gapped) >= 59.99
    assert gapped.pos.shape == plain.pos.shape and torch.equal(gapped.pos[:, 2], plain.pos[:, 2])
    assert torch.equal(gapped.excitatory, plain.excitatory)
    assert torch.equal(gapped.pos, _organoid(groups=3, group_gap_um=60.0).pos)
    cross = gapped.group[gapped.pre.long()] != gapped.group[gapped.post.long()]
    assert not bool(cross.any())
    with pytest.raises(ValueError):
        _organoid(groups=3, group_gap_um=2000.0)


def _one_electrode(**kw):
    from biocompute.mea.electrodes import MEA, MEAConfig

    pos = torch.tensor([[-300.0, 0.0, 10.0], [300.0, 0.0, 10.0], [0.0, 100.0, 0.0], [0.0, 200.0, 0.0], [12.0, 0.0, 0.0]])
    pre, post = torch.tensor([0, 2], dtype=torch.int32), torch.tensor([1, 3], dtype=torch.int32)
    cfg = MEAConfig(rows=1, cols=1, skip_corners=False, stim_current=100.0, **kw)
    return MEA(cfg, pos, torch.device("cpu"), axons=(pre, post))


def test_axon_pulse_fires_the_neurons_whose_axon_or_body_passes_the_electrode():
    m = _one_electrode(stim_mode="axon", axon_reach_um=15.0)
    assert torch.allclose(m.axon_dist3[0, 0], torch.tensor([10.0, 300.17, 100.0, 200.0, 12.0]), atol=0.01)
    fired = lambda a: m.stim_current(torch.tensor([a])).tolist()  # noqa: E731
    assert fired(1.0) == [100.0, 0.0, 0.0, 0.0, 100.0]
    assert fired(0.5) == [100.0, 0.0, 0.0, 0.0, 0.0]
    assert fired(0.25) == [0.0] * 5 and fired(0.0) == [0.0] * 5


def test_axon_pulse_is_off_by_default_and_refuses_bad_settings():
    from biocompute.mea.electrodes import MEAConfig

    assert MEAConfig().stim_mode == "soma"
    m = _one_electrode()
    assert m.axon_dist3 is None and m.stim_current(torch.tensor([1.0]))[4] > 0
    with pytest.raises(ValueError):
        _one_electrode(stim_mode="axons")
    from biocompute.mea.electrodes import MEA

    with pytest.raises(ValueError):
        MEA(MEAConfig(rows=1, cols=1, skip_corners=False, stim_mode="axon"), torch.zeros(3, 3), torch.device("cpu"))


def test_axon_pulse_stays_inside_closed_groups_with_a_gap():
    dev = SimulatedBiocomputer(make_config("fs_organoid", n_neurons=1500, synapses_per_neuron=40, device="cpu", seed=5,
                                           groups=3, group_link=0.0, group_gap_um=100.0),
                               make_mea_config("fs8", seed=5, stim_mode="axon", axon_reach_um=30.0))
    c, m, n = dev.culture, dev.mea, dev.culture.cfg.n_neurons
    used = 0
    for ch in range(m.n_channels):
        amps = torch.zeros(m.n_channels)
        amps[ch] = 1.0
        hit = m.stim_current(amps).nonzero(as_tuple=True)[0]
        assert ((hit // n) == ch // 8).all()
        assert len(c.group[hit].unique()) <= 1
        used += bool(len(hit))
        amps[ch] = 0.25
        assert set(m.stim_current(amps).nonzero(as_tuple=True)[0].tolist()) <= set(hit.tolist())
    assert used >= 24
    soma = SimulatedBiocomputer(make_config("fs_organoid", n_neurons=1500, synapses_per_neuron=40, device="cpu", seed=5,
                                            groups=3, group_link=0.0, group_gap_um=100.0), make_mea_config("fs8", seed=5))
    assert soma.mea.axon_dist3 is None and torch.equal(soma.mea.drive3, m.drive3)


def test_group_link_sets_how_many_connections_cross():
    cross = []
    for link in (0.05, 0.3, 1.0):
        c = _organoid(groups=3, group_link=link)
        pre, post = c.pre.cpu(), c.post.cpu()
        cross.append((c.group[pre] != c.group[post]).float().mean().item())
    assert 0 < cross[0] < cross[1] < cross[2]
    ungrouped = _organoid()
    g = _organoid(groups=3).group
    pre, post = ungrouped.pre.cpu(), ungrouped.post.cpu()
    assert abs(cross[2] - (g[pre] != g[post]).float().mean().item()) < 0.02


def test_inhibition_can_reach_further_than_excitation():
    c = _organoid(length_um=100.0, length_inh_um=300.0)
    pre, post = c.pre.cpu(), c.post.cpu()
    d = (c.pos[pre] - c.pos[post]).norm(dim=1)
    exc = c.excitatory.cpu()[pre]
    assert d[~exc].mean() > 1.3 * d[exc].mean()
    out = torch.bincount(pre, minlength=c.n).float()
    e, i = out[c.excitatory.cpu()].mean(), out[~c.excitatory.cpu()].mean()
    assert abs(i / e - 1) < 0.15


def _v2(**kw):
    from biocompute.culture.organoid_v2 import OrganoidV2, make_config_v2

    return OrganoidV2(make_config_v2("cpu_v2", **({"n_neurons": 400, "radius_um": 200.0, "dome_um": 150.0} | kw)))


def test_v2_fused_gpu_step_equals_the_torch_step_bit_for_bit():
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    from biocompute.culture.organoid_v2 import OrganoidV2

    for kw in ({}, {"nmda_ratio": 0.0, "gaba_b_ratio": 0.0, "adapt_exc_ns": 0.0}, {"delta_t_mv": 2.0, "background_rate_hz": 5.0},
               {"adapt_inh_ns": 0.3, "stp_ee": (0.2, 300.0, 400.0)}):
        a, b = _v2(device="cuda", seed=3, wells=2, n_neurons=1200, **kw), _v2(device="cuda", seed=3, wells=2, n_neurons=1200, **kw)
        b.fused = False
        assert a.fused
        for c in (a, b):
            c.kill(0.05)
            c.excitability += torch.linspace(-50.0, 100.0, c.n, device="cuda")
        ext = torch.zeros(a.n, device="cuda")
        ext[:150] = 30000.0
        n_spikes = 0
        for s in range(1500):
            e = ext if s % 400 < 2 else None
            x, y = a.substep(e), b.substep(e)
            n_spikes += int(x.sum())
            assert torch.equal(x, y), (kw, s)
        assert n_spikes > 1000
        assert all(torch.equal(getattr(a, k), getattr(b, k)) for k in OrganoidV2.STATE_V2), kw
    assert set(a.firing_quantiles(torch.ones(a.n), 1.0)) == {"exc", "inh"}


def test_v2_delivery_matches_per_synapse_release_channels():
    c = _v2(seed=5, wells=2)
    c.run(20.0)
    c.history = torch.rand_like(c.history) * (torch.rand_like(c.history) < 0.2)
    k, n = c.cfg.delay_buckets + 1, c.n
    released = c.history[(c.head - c.delay + 1) % k, c.pre + n * c.syn_to_inh.long()].double()
    ref = np.zeros(2 * n)
    np.add.at(ref, (c.post + n * (~c.syn_exc).long()).numpy(), (c.w.double() * released).numpy())
    slots = [(c.head - d + 1) % k for d in range(1, k)]
    out = (c._delivery_matrix() @ c.history[slots].reshape(-1, 1)).squeeze(1)
    assert np.allclose(out.double().numpy(), ref, rtol=1e-5, atol=1e-5)
    assert not ((c.pre < c.n_per_well) ^ (c.post < c.n_per_well)).any()
    assert set(torch.unique(c.excitatory[c.pre].long() * 2 + c.excitatory[c.post].long()).tolist()) == {0, 1, 2, 3}


def test_v2_excitatory_release_depresses_onto_e_and_facilitates_onto_i():
    c = _v2(seed=2, noise_mv=0.0, tonic_exc=0.0, tonic_inh=0.0)
    c.w.zero_()
    ext = torch.zeros(c.n)
    ext[0] = 1e5
    first = None
    for s in range(200):
        sp = c.substep(ext if s % 20 == 0 else None)
        if s == 0:
            assert sp[0]
            first = c.history[c.head, [0, c.n]].clone()
    assert torch.allclose(first, torch.tensor([c.cfg.stp_ee[0], c.cfg.stp_ei[0]]))
    assert c.x_e[0] < 0.5 and c.u_i[0] > 2 * c.cfg.stp_ei[0] and c.u_e[0] == c.cfg.stp_ee[0]


def test_v2_conductances_pull_toward_their_reversal_and_gaba_b_rises_slowly():
    from biocompute.culture.organoid_v2 import peak_norm

    c = _v2(seed=1, noise_mv=0.0)
    c.w.zero_()
    c.g_gaba_a[:] = 1e4
    c.v[:] = 20.0
    c.ref[:] = 0.0
    c.substep()
    assert torch.allclose(c.v, torch.full_like(c.v, c.cfg.e_gaba_a_mv), atol=0.5)
    c = _v2(seed=1, noise_mv=0.0, tonic_exc=0.0, tonic_inh=0.0)
    i = int(torch.nonzero(~c.excitatory)[0])
    keep = (c.pre == i) & c.excitatory[c.post]
    c.w.mul_(keep.float())
    j = int(c.post[keep][0])
    ext = torch.zeros(c.n)
    ext[i] = 1e5
    gb, ga = [], []
    for s in range(400):
        c.substep(ext if s == 0 else None)
        gb.append(float((c.gaba_b_a[j] - c.gaba_b_b[j]) * peak_norm(c.cfg.tau_gaba_b_rise_ms, c.cfg.tau_gaba_b_ms)))
        ga.append(float(c.g_gaba_a[j]))
    w = float(c.w[keep].sum() if (c.post[keep] == j).all() else c.w[keep & (c.post == j)].sum())
    assert 40.0 <= np.argmax(gb) * c.cfg.dt_ms <= 140.0 and np.argmax(ga) * c.cfg.dt_ms < 5.0
    assert np.isclose(max(gb), c.cfg.gaba_b_ratio * c.cfg.stp_ie[0] * w * c.cfg.tau_gaba_b_ms / c.cfg.tau_gaba_b_ms, rtol=0.05)
    with pytest.raises(ValueError):
        peak_norm(10.0, 10.0)
    ex = _v2(seed=1, noise_mv=0.0, delta_t_mv=2.0)
    ex.v[:] = 200.0
    ex.substep(torch.full((ex.n,), 1e6))
    assert bool(torch.isfinite(ex.v).all())


def test_v2_runs_every_plasticity_rule_unchanged_and_patches_the_matrix_in_place():
    from biocompute.culture.plasticity import (STDP, Chain, Heterosynaptic, IntrinsicHomeostasis, SynapticScaling,
                                               TransmitterInduced)

    c = _v2(seed=4)
    c.plasticity = Chain(STDP(istdp_eta=0.01, istdp_ie_only=True, multiplicative=True, triplet_tau_ms=40.0, w_max_inh=30.0),
                         Heterosynaptic(beta=1e-2), SynapticScaling(eta=1e-3, every_ms=10.0), IntrinsicHomeostasis(every_ms=10.0),
                         TransmitterInduced(delta=1e-3))
    w0 = c.w.clone()
    c.run(300.0)
    assert not torch.equal(c.w, w0) and bool((c.w >= 0).all()) and bool(c.excitability.abs().sum() > 0)
    A = c._delivery_matrix()
    assert torch.equal(A.values(), c.w[c._A_cache[2][0]].float())
    syn = c.synapses_of(torch.arange(5))
    c.write_weights(syn, c.w[syn] * 0.5)
    assert c._delivery_matrix() is A and torch.equal(A.values(), c.w[c._A_cache[2][0]].float())
    rev = STDP(reversed=True, fast_a=0.01)
    c.plasticity = rev
    c.run(50.0)
    st = rev.state()
    assert st["ready"]


def test_v2_saved_state_resumes_spike_for_spike_with_the_amplitude_detector():
    from biocompute.culture.organoid_v2 import make_config_v2
    from biocompute.culture.plasticity import STDP, Chain, Heterosynaptic

    def make():
        dev = SimulatedBiocomputer(make_config_v2("cpu_v2", n_neurons=300, radius_um=200.0, dome_um=150.0, wells=4, seed=5),
                                   make_mea_config("fs8_v2", seed=5, noise_uv=1.0))
        dev.culture.plasticity = Chain(STDP(istdp_eta=0.01, istdp_ie_only=True, w_max_inh=30.0), Heterosynaptic())
        return dev

    a = make()
    a.stimulate([1, 9], [5.0, 50.0], [1.0, 1.0])
    a.step(300.0)
    st, pst = a.state(), a.culture.plasticity.state()
    assert "detector" in st
    a.stimulate([2, 10], [7.0, 9.0], [1.0, 1.0])
    ref = a.step(300.0)
    b = make()
    b.load_state(st)
    b.culture.plasticity.load_state(b.culture, pst)
    b.stimulate([2, 10], [7.0, 9.0], [1.0, 1.0])
    out = b.step(300.0)
    assert len(ref.channels) > 20
    assert np.array_equal(ref.channels, out.channels) and np.array_equal(ref.times_ms, out.times_ms)
    assert torch.equal(a.culture.w, b.culture.w) and torch.equal(a.culture.v, b.culture.v)


def test_v2_dome_holds_every_neuron_and_the_bridge_is_a_smooth_dial():
    flat = _v2(seed=6, synapses_per_neuron=30.0)
    p, h, r = flat.pos, flat.cfg.dome_um, flat.cfg.radius_um
    rs = (r * r + h * h) / (2 * h)
    assert bool((p[:, 2] >= 0).all()) and bool((p[:, 0] ** 2 + p[:, 1] ** 2 + (p[:, 2] - (h - rs)) ** 2 <= rs * rs + 1e-3).all())
    same = _v2(seed=6, clusters=3, bridge=1.0, synapses_per_neuron=30.0)
    assert torch.equal(same.pre, flat.pre) and torch.equal(same.post, flat.post) and torch.equal(same.w, flat.w)
    assert len(torch.unique(same.cluster)) == 3
    cross = lambda c: float((c.cluster[c.pre] != c.cluster[c.post]).float().mean())  # noqa: E731
    weak = _v2(seed=6, clusters=3, bridge=0.1, synapses_per_neuron=30.0)
    assert 0.0 < cross(weak) < 0.35 * cross(same)
    assert abs(weak.n_synapses / weak.n - weak.cfg.synapses_per_neuron) < 0.15 * weak.cfg.synapses_per_neuron


def test_amplitude_detector_sums_near_cells_and_keeps_half_within_its_dead_time():
    from biocompute.mea.electrodes import MEA

    xy = MEA(make_mea_config("fs8"), torch.zeros((4, 3)), torch.device("cpu")).xy[:8]
    e0, e1 = [float(v) for v in xy[0]], [float(v) for v in xy[1]]
    pos = torch.tensor([[*e0, 5.0], [*e1, 300.0]] + [[*e1, 60.0]] * 6 + [[2000.0, 0.0, 2000.0]] * 4)
    pos = torch.cat([pos + torch.tensor([10000.0 * k, 0.0, 0.0]) for k in range(4)])
    cfg = dict(amp_spread=0.0, noise_uv=4.0, stim_mode="soma")
    m = MEA(make_mea_config("fs8_v2", seed=1, **cfg), pos, torch.device("cpu"))
    assert torch.equal(m.amp3, m.amp3.round())
    assert float(m.amp3[0, 1, 1]) == 0.0 and bool((m.amp3[0, 1, 2:8] > 0.0).all())
    steps = 400
    raster = torch.zeros(steps, pos.shape[0], dtype=torch.bool)
    raster[::40, 0] = True
    raster[20::40, 2:8] = True
    raster[20::40, 1] = True
    ch, st = m.record_step(raster, torch.zeros(steps, dtype=torch.bool), 0.5)
    assert set(ch[st % 40 == 0].tolist()) == {0} and set(ch[st % 40 == 20].tolist()) == {1}
    one = torch.zeros(steps, pos.shape[0], dtype=torch.bool)
    one[2:, 0] = True
    m2 = MEA(make_mea_config("fs8_v2", seed=2, **cfg), pos, torch.device("cpu"))
    ch2, st2 = m2.record_step(one[:200], torch.zeros(200, dtype=torch.bool), 0.5)
    ch3, st3 = m2.record_step(one[200:], torch.zeros(200, dtype=torch.bool), 0.5)
    kept = np.r_[st2[ch2 == 0], st3[ch3 == 0] + 200]
    assert set(ch2) | set(ch3) == {0} and 0.4 < len(kept) / (steps - 2) < 0.65 and np.diff(kept).max() * 0.5 <= 3.0
    ch0, st0 = m.record_step(torch.zeros((0, pos.shape[0]), dtype=torch.bool), torch.zeros(0, dtype=torch.bool), 0.5)
    assert len(ch0) == len(st0) == 0
    with pytest.raises(ValueError):
        m.record(torch.zeros(pos.shape[0], dtype=torch.bool), 0.5)


def test_probabilistic_axon_pulse_recruits_more_with_charge_and_takes_both_kinds():
    from biocompute.culture.organoid_v2 import make_config_v2

    dev = SimulatedBiocomputer(make_config_v2("cpu_v2", n_neurons=1500, wells=4, seed=3), make_mea_config("fs8_v2", seed=3))
    m, c = dev.mea, dev.culture
    amps = torch.zeros(m.n_channels)
    amps[[0, 8]] = 0.2
    low = torch.stack([m.axon_fired(amps).any(1).reshape(-1) for _ in range(20)]).float()
    amps[[0, 8]] = 1.0
    high = torch.stack([m.axon_fired(amps).any(1).reshape(-1) for _ in range(20)]).float()
    assert 0 < low.sum(1).mean() < high.sum(1).mean()
    hit = high.mean(0) > 0
    assert bool(hit[c.excitatory].any()) and bool(hit[~c.excitatory].any())
    assert bool(((high.mean(0) > 0) & (high.mean(0) < 1)).any())


def test_v2_fused_plasticity_equals_plain_step_bit_for_bit():
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    from biocompute.culture.plasticity import STDP, Chain, Heterosynaptic, IntrinsicHomeostasis

    rules = (
        lambda: Chain(STDP(a_plus=5e-4, a_minus=6e-4, multiplicative=True, istdp_eta=0.01, istdp_ie_only=True, w_max_inh=30.0),
                      Heterosynaptic(beta=1e-3)),
        lambda: Chain(STDP(a_plus=5e-4, a_minus=6e-4, reversed=True, fast_a=0.01, istdp_eta=0.01, istdp_ie_only=True, w_max_inh=30.0),
                      Heterosynaptic(beta=1e-3)),
        lambda: Chain(STDP(a_plus=5e-4, a_minus=6e-4, triplet_tau_ms=114.0, istdp_eta=0.01, istdp_ie_only=True, w_max_inh=30.0),
                      Heterosynaptic(beta=1e-3), IntrinsicHomeostasis(eta=1e-3, max_shift=50.0)),
        lambda: STDP(a_plus=5e-4, a_minus=6e-4, istdp_eta=0.01, istdp_ie_only=False),
    )
    for mk in rules:
        a, b = _v2(device="cuda", seed=3, wells=2, n_neurons=800), _v2(device="cuda", seed=3, wells=2, n_neurons=800)
        b.fused = False
        a.plasticity, b.plasticity = mk(), mk()
        ext = torch.zeros(a.n, device="cuda")
        ext[:120] = 30000.0
        for s in range(600):
            e = ext if s % 200 < 2 else None
            assert torch.equal(a.substep(e), b.substep(e)), s
        assert torch.equal(a.w, b.w) and torch.equal(a.v, b.v) and not torch.equal(a.w, a.w0)


def test_v2_two_scale_excitatory_wiring_adds_long_tracts_and_keeps_zero_bit_exact():
    kw = dict(seed=7, n_neurons=1200, radius_um=450.0, dome_um=250.0, synapses_per_neuron=20.0,
              clusters=3, bridge=0.01, length_um=55.0, length_inh_um=200.0)
    base, z = _v2(**kw), _v2(**kw, long_exc_frac=0.0, long_exc_um=260.0)
    assert torch.equal(base.pre, z.pre) and torch.equal(base.post, z.post) and torch.equal(base.w, z.w)
    ts = _v2(**kw, long_exc_frac=0.25, long_exc_um=260.0)
    d_b = (base.pos[base.pre] - base.pos[base.post]).norm(dim=1)
    d_t = (ts.pos[ts.pre] - ts.pos[ts.post]).norm(dim=1)
    eb, et = base.syn_exc, ts.syn_exc
    fb, ft = float((d_b[eb] >= 180.0).float().mean()), float((d_t[et] >= 180.0).float().mean())
    assert ft > fb + 0.08
    assert abs(int(et.sum()) / int(base.excitatory.sum()) - 20.0) < 4.0
    assert float((ts.cluster[ts.pre[et]] != ts.cluster[ts.post[et]]).float().mean()) < 0.05


def test_v2_ib_plateau_fused_matches_torch_bit_for_bit_and_resumes_exactly():
    from biocompute.culture.organoid_v2 import OrganoidV2

    base = _v2(seed=4, n_neurons=600, ib_frac=0.0)
    assert float(base.ib_mask.sum()) == 0.0
    base.run(50.0)
    assert float(base.ib_p.abs().max()) == 0.0 and float(base.ib_s.abs().max()) == 0.0

    kw = dict(seed=4, wells=2, n_neurons=800, nmda_ratio=0.9, ib_frac=0.15, ib_gn_thr=1.5, ib_plat_pa=220.0)
    a = _v2(**kw)
    assert 0.08 < float(a.ib_mask[a.excitatory].mean()) < 0.22 and float(a.ib_mask[~a.excitatory].sum()) == 0.0
    ext = torch.zeros(a.n)
    ext[:120] = 30000.0
    for s in range(400):
        a.substep(ext if s < 4 else None)
    assert float(a.ib_p.max()) > 0.2 and float(a.ib_s.max()) > 0.01
    st = a.state()
    ref = torch.stack([a.substep() for _ in range(100)])
    b = _v2(**kw)
    b.load_state(st)
    out = torch.stack([b.substep() for _ in range(100)])
    assert torch.equal(ref, out) and all(torch.equal(getattr(a, k), getattr(b, k)) for k in OrganoidV2.STATE_V2)

    if torch.cuda.is_available():
        f, p = _v2(device="cuda", **kw), _v2(device="cuda", **kw)
        p.fused = False
        ext_g = torch.zeros(f.n, device="cuda")
        ext_g[:120] = 30000.0
        for s in range(600):
            e = ext_g if s % 200 < 3 else None
            assert torch.equal(f.substep(e), p.substep(e)), s
        assert float(f.ib_p.max()) > 0.2
        assert all(torch.equal(getattr(f, k), getattr(p, k)) for k in OrganoidV2.STATE_V2)


def test_v2_ib_mg_and_gaba_b_gating_suppress_plateaus_and_match_fused_bit_for_bit():
    from biocompute.culture.organoid_v2 import OrganoidV2

    base = dict(seed=4, wells=2, n_neurons=600, nmda_ratio=0.9, gaba_b_ratio=0.05, ib_frac=0.2, ib_plat_pa=220.0)
    d0, d1 = _v2(**base, ib_gn_thr=1.5), _v2(**base, ib_gn_thr=1.5, ib_mg_gate=False, ib_gb_shunt=0.0, ib_self_kick=0.45)
    for _ in range(100):
        assert torch.equal(d0.substep(), d1.substep())
    assert all(torch.equal(getattr(d0, k), getattr(d1, k)) for k in OrganoidV2.STATE_V2)

    s0 = _v2(seed=4, n_neurons=200, nmda_ratio=0.0, ib_frac=0.5, ib_self_kick=0.0, noise_mv=0.0)
    s1 = _v2(seed=4, n_neurons=200, nmda_ratio=0.0, ib_frac=0.5, ib_self_kick=0.45, noise_mv=0.0)
    s0.w.zero_()
    s1.w.zero_()
    ext = torch.full((s0.n,), 1e5)
    s0.substep(ext)
    s1.substep(ext)
    assert float(s0.ib_d.max()) == 0.0 and torch.allclose(s1.ib_d, s1.ib_mask * 0.45)

    m_lo = _v2(seed=4, n_neurons=200, nmda_ratio=0.9, gaba_b_ratio=0.05, ib_frac=0.5, ib_gn_thr=0.2,
               ib_mg_gate=True, ib_self_kick=0.0, noise_mv=0.0, tonic_exc=0.0, tonic_inh=0.0)
    m_hi = _v2(seed=4, n_neurons=200, nmda_ratio=0.9, gaba_b_ratio=0.05, ib_frac=0.5, ib_gn_thr=0.2,
               ib_mg_gate=True, ib_self_kick=0.0, noise_mv=0.0, tonic_exc=0.0, tonic_inh=0.0)
    for c, v0 in ((m_lo, -80.0), (m_hi, -48.0)):
        c.w.zero_()
        c.v[:] = v0
        c.nmda_a[:] = 4.0
        c.substep()
    assert float(m_hi.ib_d.mean()) > 3.0 * float(m_lo.ib_d.mean()) > 0.0

    g0 = _v2(seed=4, n_neurons=200, nmda_ratio=0.9, gaba_b_ratio=0.05, ib_frac=0.5, ib_gn_thr=0.15,
             ib_mg_gate=True, ib_gb_shunt=0.0, ib_self_kick=0.0, noise_mv=0.0, tonic_exc=0.0, tonic_inh=0.0)
    g1 = _v2(seed=4, n_neurons=200, nmda_ratio=0.9, gaba_b_ratio=0.05, ib_frac=0.5, ib_gn_thr=0.15,
             ib_mg_gate=True, ib_gb_shunt=6.0, ib_self_kick=0.0, noise_mv=0.0, tonic_exc=0.0, tonic_inh=0.0)
    for c in (g0, g1):
        c.w.zero_()
    for _ in range(300):
        for c in (g0, g1):
            c.v[:] = -52.0
            c.nmda_a[:] = 5.0
            c.gaba_b_a[:] = 1.5
            c.substep()
    assert float(g0.ib_p.mean()) > 0.4 and float(g1.ib_p.mean()) < 0.05 * float(g0.ib_p.mean())

    rk = dict(**base, ib_gn_thr=0.15, ib_mg_gate=True, ib_gb_shunt=6.0, ib_self_kick=0.1)
    a = _v2(**rk)
    pulse = torch.zeros(a.n)
    pulse[:120] = 30000.0
    for s in range(300):
        a.substep(pulse if s < 4 else None)
    st = a.state()
    ref = torch.stack([a.substep() for _ in range(100)])
    b = _v2(**rk)
    b.load_state(st)
    out = torch.stack([b.substep() for _ in range(100)])
    assert torch.equal(ref, out) and all(torch.equal(getattr(a, k), getattr(b, k)) for k in OrganoidV2.STATE_V2)

    if torch.cuda.is_available():
        cases = (
            dict(ib_gn_thr=0.15, ib_mg_gate=True, ib_gb_shunt=6.0, ib_self_kick=0.1),
            dict(ib_gn_thr=0.15, ib_mg_gate=True, ib_gb_shunt=0.0, ib_self_kick=0.0),
            dict(ib_gn_thr=1.5, ib_mg_gate=False, ib_gb_shunt=4.0, ib_self_kick=0.2),
        )
        for ck in cases:
            f, p = _v2(device="cuda", **base, **ck), _v2(device="cuda", **base, **ck)
            p.fused = False
            ext_g = torch.zeros(f.n, device="cuda")
            ext_g[:150] = 30000.0
            for s in range(500):
                e = ext_g if s % 200 < 3 else None
                assert torch.equal(f.substep(e), p.substep(e)), (ck, s)
            assert float(f.ib_p.max()) > 0.1, ck
            assert all(torch.equal(getattr(f, k), getattr(p, k)) for k in OrganoidV2.STATE_V2), ck


def test_mea_inh_reach_scale_reduces_only_inhibitory_recruitment_and_keeps_one_exact():
    from biocompute.culture.organoid_v2 import make_config_v2
    from biocompute.mea.electrodes import MEA, MEAConfig

    assert MEAConfig().inh_reach_scale == 1.0
    pos = torch.tensor([[10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [50.0, 0.0, 0.0], [50.0, 0.0, 0.0]])
    ax = (torch.tensor([0, 1], dtype=torch.int32), torch.tensor([2, 3], dtype=torch.int32))
    exc = torch.tensor([True, False, True, False])
    with pytest.raises(ValueError):
        MEA(MEAConfig(rows=1, cols=1, skip_corners=False, stim_mode="axon", inh_reach_scale=0.0),
            pos, torch.device("cpu"), axons=ax, excitatory=exc)
    with pytest.raises(ValueError):
        MEA(MEAConfig(rows=1, cols=1, skip_corners=False, stim_mode="axon", inh_reach_scale=0.5),
            pos, torch.device("cpu"), axons=ax)
    m_def = MEA(MEAConfig(rows=1, cols=1, skip_corners=False, stim_mode="axon", axon_reach_um=15.0, stim_current=100.0),
                pos, torch.device("cpu"), axons=ax)
    m_one = MEA(MEAConfig(rows=1, cols=1, skip_corners=False, stim_mode="axon", axon_reach_um=15.0, stim_current=100.0,
                          inh_reach_scale=1.0), pos, torch.device("cpu"), axons=ax, excitatory=exc)
    m_half = MEA(MEAConfig(rows=1, cols=1, skip_corners=False, stim_mode="axon", axon_reach_um=15.0, stim_current=100.0,
                           inh_reach_scale=0.5), pos, torch.device("cpu"), axons=ax, excitatory=exc)
    assert torch.equal(m_def.axon_dist3, m_one.axon_dist3)
    assert torch.allclose(m_half.axon_dist3[0, 0], torch.tensor([10.0, 20.0, 50.0, 100.0]))
    assert m_one.stim_current(torch.tensor([1.0])).tolist() == [100.0, 100.0, 0.0, 0.0]
    assert m_half.stim_current(torch.tensor([1.0])).tolist() == [100.0, 0.0, 0.0, 0.0]

    d_one = SimulatedBiocomputer(make_config_v2("cpu_v2", n_neurons=1000, wells=4, seed=3),
                                 make_mea_config("fs8_v2", seed=3, inh_reach_scale=1.0))
    d_half = SimulatedBiocomputer(make_config_v2("cpu_v2", n_neurons=1000, wells=4, seed=3),
                                  make_mea_config("fs8_v2", seed=3, inh_reach_scale=0.5))
    exc_m = d_one.culture.excitatory.reshape(4, 1, 1000)
    assert torch.equal(d_one.mea.axon_dist3[exc_m.expand_as(d_one.mea.axon_dist3)],
                       d_half.mea.axon_dist3[exc_m.expand_as(d_half.mea.axon_dist3)])
    torch.testing.assert_close(d_half.mea.axon_dist3[(~exc_m).expand_as(d_half.mea.axon_dist3)],
                               2.0 * d_one.mea.axon_dist3[(~exc_m).expand_as(d_one.mea.axon_dist3)])
    amps = torch.zeros(d_one.mea.n_channels)
    amps[[0, 8, 16, 24]] = 0.8
    h_one = torch.stack([d_one.mea.axon_fired(amps).any(1).reshape(-1) for _ in range(40)]).float().mean(0)
    h_half = torch.stack([d_half.mea.axon_fired(amps).any(1).reshape(-1) for _ in range(40)]).float().mean(0)
    assert float(h_half[~d_one.culture.excitatory].sum()) < 0.5 * float(h_one[~d_one.culture.excitatory].sum())
    assert abs(float(h_half[d_one.culture.excitatory].sum()) - float(h_one[d_one.culture.excitatory].sum())) < 0.2 * float(h_one[d_one.culture.excitatory].sum())


def test_mea_axon_term_um_removes_terminal_pinhole_and_soma_p_uses_soma_distance():
    from biocompute.culture.organoid_v2 import make_config_v2
    from biocompute.mea.electrodes import MEA, MEAConfig

    assert MEAConfig().axon_term_um == 0.0
    pos = torch.tensor([[100.0, 0.0, 0.0], [100.0, 20.0, 0.0], [2.0, 0.0, 0.0], [15.0, 0.0, 0.0]])
    ax = (torch.tensor([0, 1], dtype=torch.int32), torch.tensor([2, 2], dtype=torch.int32))
    exc = torch.tensor([True, True, True, False])
    with pytest.raises(ValueError):
        MEA(MEAConfig(rows=1, cols=1, skip_corners=False, stim_mode="axon_p", axon_term_um=-1.0),
            pos, torch.device("cpu"), axons=ax)
    m0 = MEA(MEAConfig(rows=1, cols=1, skip_corners=False, stim_mode="axon", axon_reach_um=10.0, stim_current=100.0),
             pos, torch.device("cpu"), axons=ax)
    m0_ex = MEA(MEAConfig(rows=1, cols=1, skip_corners=False, stim_mode="axon", axon_reach_um=10.0, stim_current=100.0,
                          axon_term_um=0.0), pos, torch.device("cpu"), axons=ax)
    assert torch.equal(m0.axon_dist3, m0_ex.axon_dist3)
    assert float(m0.axon_dist3[0, 0, 0]) < 3.0 and float(m0.axon_dist3[0, 0, 1]) < 3.0
    m40 = MEA(MEAConfig(rows=1, cols=1, skip_corners=False, stim_mode="axon", axon_reach_um=10.0, stim_current=100.0,
                        axon_term_um=40.0), pos, torch.device("cpu"), axons=ax)
    assert float(m40.axon_dist3[0, 0, 0]) > 40.0 and float(m40.axon_dist3[0, 0, 1]) > 40.0
    assert float(m40.axon_dist3[0, 0, 2]) == pytest.approx(2.0, abs=1e-5)
    assert m0.stim_current(torch.tensor([1.0])).tolist() == [100.0, 100.0, 100.0, 0.0]
    assert m40.stim_current(torch.tensor([1.0])).tolist() == [0.0, 0.0, 100.0, 0.0]

    ms = MEA(MEAConfig(rows=1, cols=1, skip_corners=False, stim_mode="soma_p", axon_reach_um=20.0, stim_current=100.0,
                       inh_reach_scale=0.5), pos, torch.device("cpu"), excitatory=exc)
    assert torch.allclose(ms.axon_dist3[0, 0], torch.tensor([100.0, float(np.hypot(100.0, 20.0)), 2.0, 30.0]), atol=1e-4)

    d_def = SimulatedBiocomputer(make_config_v2("cpu_v2", n_neurons=800, wells=2, seed=4),
                                 make_mea_config("fs8_v2", wells=2, seed=4))
    d_zero = SimulatedBiocomputer(make_config_v2("cpu_v2", n_neurons=800, wells=2, seed=4),
                                  make_mea_config("fs8_v2", wells=2, seed=4, axon_term_um=0.0))
    assert torch.equal(d_def.mea.axon_dist3, d_zero.mea.axon_dist3)
    d_term = SimulatedBiocomputer(make_config_v2("cpu_v2", n_neurons=800, wells=2, seed=4),
                                  make_mea_config("fs8_v2", wells=2, seed=4, axon_term_um=40.0))
    assert bool((d_term.mea.axon_dist3 >= d_def.mea.axon_dist3 - 1e-6).all())
    assert bool((d_term.mea.axon_dist3 > d_def.mea.axon_dist3 + 1.0).any())
    d_soma = SimulatedBiocomputer(make_config_v2("cpu_v2", n_neurons=800, wells=2, seed=4),
                                  make_mea_config("fs8_v2", wells=2, seed=4, stim_mode="soma_p", axon_reach_um=60.0))
    amps = torch.zeros(d_soma.mea.n_channels)
    amps[[0, 8]] = 0.5
    h = torch.stack([d_soma.mea.axon_fired(amps).any(1).reshape(-1) for _ in range(20)]).float().mean(0)
    assert float(h.sum()) > 1.0


def test_inhibitory_scaling_scales_ie_by_rate_and_matches_fused_and_resume():
    from biocompute.culture.plasticity import STDP, Chain, Heterosynaptic, InhibitoryScaling

    c = _v2(device="cpu", seed=7, n_neurons=300)
    rule = InhibitoryScaling(eta=5e-5, tau_rate_ms=500.0, every_ms=20.0, target_hz=2.0, w_max_inh=12.0)
    ee_m = c.syn_exc & c.excitatory[c.post]
    ie_m = (~c.syn_exc) & c.excitatory[c.post]
    ii_m = (~c.syn_exc) & (~c.excitatory[c.post])
    w_ee0, w_ie0, w_ii0 = c.w[ee_m].clone(), c.w[ie_m].clone(), c.w[ii_m].clone()
    c.plasticity = rule
    hot = torch.zeros(c.n, dtype=torch.bool)
    hot[c.excitatory.nonzero(as_tuple=True)[0][:40]] = True
    for _ in range(120):
        rule.on_substep(c, hot)
    assert torch.equal(c.w[ee_m], w_ee0) and torch.equal(c.w[ii_m], w_ii0)
    hot_ie = ie_m & hot[c.post]
    cold_ie = ie_m & (~hot[c.post])
    assert float(c.w[hot_ie].mean()) > float(w_ie0[hot[c.post[ie_m]]].mean())
    assert float(c.w[hot_ie].max()) <= 12.0 + 1e-6
    assert float(c.w[cold_ie].mean()) < float(w_ie0[~hot[c.post[ie_m]]].mean())

    c_rel = _v2(device="cpu", seed=7, n_neurons=300)
    r_rel = InhibitoryScaling(eta=5e-5, tau_rate_ms=500.0, every_ms=20.0, target_hz=2.0,
                              w_max_inh=30.0, min_scale=1.0, max_scale=2.5)
    w_ie0_rel = c_rel.w[ie_m].clone()
    c_rel.plasticity = r_rel
    for _ in range(120):
        r_rel.on_substep(c_rel, hot)
    assert bool((c_rel.w[ie_m] >= w_ie0_rel - 1e-6).all())
    assert bool((c_rel.w[ie_m] <= (w_ie0_rel * 2.5).clamp(max=30.0) + 1e-6).all())
    assert torch.equal(c_rel.w[cold_ie], w_ie0_rel[~hot[c_rel.post[ie_m]]])

    def mk_chain(dev_str, fused):
        cu = _v2(device=dev_str, seed=5, wells=2, n_neurons=600)
        cu.fused = fused
        ch = Chain(STDP(a_plus=0.005, a_minus=0.006, multiplicative=True), Heterosynaptic(beta=1e-3),
                   InhibitoryScaling(eta=2e-5, tau_rate_ms=1000.0, every_ms=50.0, target_hz=0.5, w_max_inh=14.0))
        cu.plasticity = ch
        return cu, ch

    a, _ = mk_chain("cpu", False)
    b, ch_b = mk_chain("cpu", False)
    for _ in range(200):
        a.substep()
    for _ in range(100):
        b.substep()
    st_c, st_p = b.state(), ch_b.state()
    b2, ch_b2 = mk_chain("cpu", False)
    b2.load_state(st_c)
    ch_b2.load_state(b2, st_p)
    for _ in range(100):
        b2.substep()
    assert torch.equal(a.w, b2.w) and torch.equal(a.v, b2.v)

    if torch.cuda.is_available():
        g_t, _ = mk_chain("cuda", False)
        g_f, _ = mk_chain("cuda", True)
        for _ in range(200):
            s_t = g_t.substep()
            s_f = g_f.substep()
            assert torch.equal(s_t, s_f)
        assert torch.equal(g_t.w, g_f.w) and torch.equal(g_t.v, g_f.v)


def test_v2_stdp_exc_target_bit_exact_and_masks():
    from biocompute.culture.plasticity import STDP, Chain, Heterosynaptic, InhibitoryScaling

    with pytest.raises(ValueError):
        STDP(exc_target="bad")

    def mk(dev_str, fused, target):
        cu = _v2(device=dev_str, seed=5, wells=2, n_neurons=500)
        cu.fused = fused
        cu.plasticity = Chain(
            STDP(a_plus=0.006, a_minus=0.005, reversed=True, multiplicative=False, w_max_inh=30.0, exc_target=target),
            Heterosynaptic(beta=1e-3),
            InhibitoryScaling(eta=1e-5, tau_rate_ms=1000.0, every_ms=50.0, target_hz=0.5, w_max_inh=30.0, min_scale=0.88, max_scale=2.5),
        )
        return cu

    for target in ("all", "ee", "ei"):
        cu = mk("cpu", False, target)
        ee_m = cu.syn_exc & cu.excitatory[cu.post]
        ei_m = cu.syn_exc & ~cu.excitatory[cu.post]
        w_ee0, w_ei0 = cu.w[ee_m].clone(), cu.w[ei_m].clone()
        for _ in range(250):
            cu.substep()
        if target == "ee":
            assert not torch.equal(cu.w[ee_m], w_ee0)
            assert torch.equal(cu.w[ei_m], w_ei0)
        elif target == "ei":
            assert torch.equal(cu.w[ee_m], w_ee0)
            assert not torch.equal(cu.w[ei_m], w_ei0)
        else:
            assert not torch.equal(cu.w[ee_m], w_ee0)
            assert not torch.equal(cu.w[ei_m], w_ei0)

    c_def = mk("cpu", False, "all")
    c_raw = _v2(device="cpu", seed=5, wells=2, n_neurons=500)
    c_raw.fused = False
    c_raw.plasticity = Chain(
        STDP(a_plus=0.006, a_minus=0.005, reversed=True, multiplicative=False, w_max_inh=30.0),
        Heterosynaptic(beta=1e-3),
        InhibitoryScaling(eta=1e-5, tau_rate_ms=1000.0, every_ms=50.0, target_hz=0.5, w_max_inh=30.0, min_scale=0.88, max_scale=2.5),
    )
    for _ in range(120):
        assert torch.equal(c_def.substep(), c_raw.substep())
    assert torch.equal(c_def.w, c_raw.w)

    if torch.cuda.is_available():
        for target in ("all", "ee", "ei"):
            gt = mk("cuda", False, target)
            gf = mk("cuda", True, target)
            for _ in range(200):
                assert torch.equal(gt.substep(), gf.substep())
            assert torch.equal(gt.w, gf.w) and torch.equal(gt.v, gf.v)


def test_v2_weight_transplant_updates_delivery_matrix_and_branches():
    from biocompute.culture.organoid_v2 import make_config_v2

    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    ccfg = make_config_v2("cpu_v2", n_neurons=500, wells=2, seed=4, device=dev_str)
    mcfg = make_mea_config("fs8_v2", wells=2, seed=4)
    a = SimulatedBiocomputer(ccfg, mcfg)
    a.step(100.0)
    st0 = a.state()
    a.step(50.0)
    st50 = a.state()
    b_tail = a.step(50.0)

    b = SimulatedBiocomputer(ccfg, mcfg)
    b.load_state(st0)
    b.step(50.0)
    b.load_state(st50)
    b_branch = b.step(50.0)
    assert np.array_equal(b_tail.channels, b_branch.channels)
    assert np.array_equal(b_tail.times_ms, b_branch.times_ms)

    b.load_state(st0)
    w_zero = torch.zeros_like(b.culture.w)
    b.culture.w.copy_(w_zero)
    A = b.culture._delivery_matrix()
    assert float(A.values().abs().max()) == 0.0
    w_scaled = (st0["culture"]["w"] * 1.75).clamp(max=ccfg.w_max).to(b.device)
    b.culture.w.copy_(w_scaled)
    A2 = b.culture._delivery_matrix()
    order = b.culture._A_cache[2][0]
    assert torch.equal(A2.values(), w_scaled[order].float())


def test_v2_full_resume_with_plasticity_and_rng():
    from biocompute.culture.organoid_v2 import make_config_v2
    from biocompute.culture.plasticity import STDP, Chain, Heterosynaptic, InhibitoryScaling

    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    ccfg = make_config_v2("cpu_v2", n_neurons=500, wells=2, seed=6, device=dev_str)
    mcfg = make_mea_config("fs8_v2", wells=2, seed=6)

    def mk():
        d = SimulatedBiocomputer(ccfg, mcfg)
        d.culture.plasticity = Chain(
            STDP(a_plus=0.006, a_minus=0.005, reversed=True, multiplicative=False, w_max_inh=30.0),
            Heterosynaptic(beta=1e-3),
            InhibitoryScaling(eta=1e-5, tau_rate_ms=1000.0, every_ms=50.0, target_hz=0.5, w_max_inh=30.0, min_scale=0.88, max_scale=2.5),
        )
        return d, np.random.default_rng(1234)

    a, rng_a = mk()
    b, rng_b = mk()
    for _ in range(3):
        ch = int(rng_a.integers(16))
        a.stimulate([ch], [0.0], [0.5])
        a.step(40.0)
        ch_b = int(rng_b.integers(16))
        b.stimulate([ch_b], [0.0], [0.5])
        b.step(40.0)

    ckpt_dev = b.state()
    ckpt_plast = b.culture.plasticity.state()
    ckpt_rng = rng_b.bit_generator.state

    plast_saved = b.culture.plasticity
    b.culture.plasticity = None
    b.stimulate([0, 8], [0.0, 0.0], [0.5, 0.5])
    b.step(120.0)

    b.load_state(ckpt_dev)
    b.culture.plasticity = plast_saved
    b.culture.plasticity.load_state(b.culture, ckpt_plast)
    rng_b.bit_generator.state = ckpt_rng

    for _ in range(4):
        ch = int(rng_a.integers(16))
        a.stimulate([ch], [0.0], [0.5])
        ba = a.step(40.0)
        ch_b = int(rng_b.integers(16))
        b.stimulate([ch_b], [0.0], [0.5])
        bb = b.step(40.0)
        assert ch == ch_b
        assert np.array_equal(ba.channels, bb.channels)
        assert np.array_equal(ba.times_ms, bb.times_ms)
    assert torch.equal(a.culture.w, b.culture.w)
    assert torch.equal(a.culture.v, b.culture.v)


def test_v3_frozen_params_tail_drift_and_abs_companions():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import exp3_endurance_v3 as E3
    import exp4_deviance_v3 as E4
    import stage2b_polish_v2 as S2B
    import tier2_opt1_v2 as TO1
    import v3_common as V3

    assert V3.ARM_PARAMS == dict(S2B.B2_BASE)
    assert {k: v for k, v in V3.PLAST_BASE.items() if k != "exc_target"} == dict(TO1.PLAST_OPT1["rev_mir_is3"])

    tr60 = [{"ie_ratio": 1.0 + 0.001 * i} for i in range(60)]
    d20_60, d3_60 = E3.ie_tail_contrasts(tr60, 20)
    assert d20_60 == pytest.approx(0.02, abs=1e-4)
    assert d3_60 == pytest.approx(0.02, abs=1e-4)

    tr180 = [{"ie_ratio": 1.0 + 0.001 * i} for i in range(180)]
    d20_180, d3_180 = E3.ie_tail_contrasts(tr180, 20)
    assert d20_180 == pytest.approx(0.02, abs=1e-4)
    assert d3_180 == pytest.approx(0.06, abs=1e-4)

    G = np.zeros((8, 8), float)
    G[0, 1] = 2.5
    G[7, 1] = -0.2895
    G[2, 1] = 0.05
    G[3, 1] = 0.04
    G[4, 1] = 0.03
    G[5, 1] = 0.02
    G[6, 1] = 0.10
    q = {"enc": [0, 2], "dec": [1, 3]}
    sel = E4.select_companions_abs(G, q, target_b=0, n_comp=4)
    assert 7 not in sel["companions"]
    assert sel["all_le_015"] is True
    assert sel["max_abs_cross"] == pytest.approx(0.05, abs=1e-4)

    seqs = E4.make_exp4_sequences(300, 5, seed=0, target_b=0)
    b_or = [i for i, x in enumerate(seqs["odd_rand"]) if x == 0]
    b_ms = [i for i, x in enumerate(seqs["many_std"]) if x == 0]
    assert b_or == b_ms and len(b_or) == 60
    assert [seqs["many_std"].count(c) for c in range(5)] == [60, 60, 60, 60, 60]
    assert all(g >= 2 for g in seqs["gaps_odd_rand"] if g > 0)
    assert all(g == 5 for g in seqs["gaps_odd_pred"] if g > 0)

    tost = V3.tost_equivalence(np.array([0.01, -0.02, 0.02, -0.01, 0.0, 0.01, -0.01, 0.02]), bound=0.25)
    assert tost["equivalent"] is True
    holm = V3.holm_adjust({"a": 0.01, "b": 0.02, "c": 0.20})
    assert holm["a"] == pytest.approx(0.03) and holm["b"] == pytest.approx(0.04) and holm["c"] == pytest.approx(0.20)


def test_v3_stats_unrounded_p_and_exact_wilcoxon_ties():
    import sys
    from pathlib import Path
    from scipy import stats

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import v3_common as V3

    big = np.array([0.30, 0.31, 0.29, 0.32, 0.31, 0.30, 0.33, 0.28, 0.31, 0.30, 0.32, 0.29])
    st = V3.paired_stats_2s(big)
    assert 0.0 < st["p_2s"] < 1e-8
    h = V3.holm_adjust({"tiny": st["p_2s"], "other": 0.2})
    assert h["tiny"] == pytest.approx(2.0 * st["p_2s"]) and h["tiny"] > 0.0

    tied = np.array([0.0, 0.0, 1 / 30, 1 / 30, 2 / 30, -1 / 30, 1 / 30, 2 / 30, 3 / 30, 1 / 30, 2 / 30, 4 / 30])
    noisy = tied + np.array([0.0, 0.0, 1e-17, -2e-17, 3e-17, 0.0, 2e-17, -1e-17, 0.0, -3e-17, 1e-17, 0.0])
    st_clean = V3.paired_stats_2s(tied)
    st_noisy = V3.paired_stats_2s(noisy)
    assert st_clean["wilcoxon_p_2s"] == st_noisy["wilcoxon_p_2s"]
    nz = np.round(tied, 12)
    nz = nz[np.abs(nz) > 0.0]
    exp_wp = float(stats.wilcoxon(
        nz, zero_method="wilcox", alternative="two-sided",
        method=stats.PermutationMethod(n_resamples=np.inf),
    ).pvalue)
    assert st_noisy["wilcoxon_p_2s"] == pytest.approx(exp_wp)


def test_v3_signflip_counts_tied_sums_of_thirtieths():
    import sys
    from itertools import product
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import v3_common as V3

    delta = np.array([1, 2, -2, 1, 2, 4, 2, 1, -3, -5, -2, -8])
    signs = np.array(list(product((-1, 1), repeat=len(delta))))
    p_exact = np.mean(np.abs(signs @ delta) >= abs(delta.sum()))
    assert p_exact == 2618 / 4096
    assert V3.paired_stats_2s(delta / 30)["signflip_p_2s"] == p_exact


def test_v3_exp5_exact_trial_duration_with_and_without_feedback(tmp_path):
    import sys
    from pathlib import Path
    from biocompute.runguard import Guard

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import v3_common as V3

    class _DummyCulture:
        def __init__(self):
            self.t_ms = 0.0
            self.v = torch.zeros(4)
            self.w = torch.zeros(4)

    class _DummyBlock:
        times_ms = np.zeros(0, float)
        channels = np.zeros(0, int)

    class _DummyDev:
        def __init__(self):
            self.dt = 0.5
            self.culture = _DummyCulture()

        def step(self, ms: float):
            steps = int(round(ms / self.dt))
            self.culture.t_ms += steps * self.dt
            return _DummyBlock()

    dev_fb = _DummyDev()
    g = Guard("t_fb", tmp_path / "hb")
    dev_fb.step(200.0)
    for _ in range(15):
        dev_fb.step(500.0)
    V3.step_quiet_keep_tail(dev_fb, 15.3, 1000.0, g, "t_fb", "w")
    dev_fb.step(1000.0)

    dev_no = _DummyDev()
    dev_no.step(200.0)
    V3.step_quiet_keep_tail(dev_no, 22.8, 1000.0, g, "t_no", "w")
    dev_no.step(1000.0)

    assert dev_fb.culture.t_ms == 24000.0
    assert dev_no.culture.t_ms == 24000.0






