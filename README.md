# Biocomputing — GPU Spiking Organoid Simulator Engine & Digital Twin v2.0

Open-source biophysical simulator engine for human cortical organoids interfaced with multi-electrode arrays (MEAs), together with its latest calibrated model (**Digital Twin v2.0**, `b2_a6_mid + fs8_v2 + rev_mir_05`) built for the preprint:

> **Stable Synaptic Plasticity and Causal Memory in Simulated Human Cortical Organoids**  
> Denis Cera (2026)  
> **Project website:** [`dene33.github.io/organoid-digital-twin`](https://dene33.github.io/organoid-digital-twin/) · **7-min explainer film:** [YouTube](https://youtu.be/bE9lq2xd47k)  
> **Manuscript, vector figures, raw synthetic tables & CPU-only verifier:** [`Dene33/organoid-digital-twin`](https://github.com/Dene33/organoid-digital-twin)

- **Frozen simulation & rescore commit cited in the paper:** [`d03b651`](https://github.com/Dene33/biocomputing/tree/d03b651) (tagged `v2.0-frozen`)
- **Automated test suite:** `196` tests (`194` run with zero robotics dependencies; unit, determinism, Triton==PyTorch parity, ledger integrity)
- **License:** [MIT License](LICENSE)

---

## 1. The Simulator Engine (`src/biocompute/`)

`biocompute` is a general-purpose, deterministic PyTorch/Triton simulator for closed-loop *in silico* electrophysiology on 3D spiking organoids and virtual MEAs—usable independently of our specific FinalSpark parameter set:

- **Conductance-based 3D spiking culture (`OrganoidV2`, `CultureV2Config`):** Multi-well 3D domes with configurable neuron count, E/I ratio, Voronoi clustering, distance- and cluster-gated wiring, conduction-delay buckets, AMPA / Mg²⁺-gated NMDA / GABA_A / GABA_B synapses, two-channel Tsodyks–Markram STP, spike-frequency adaptation, and opt-in Layer-5 intrinsically bursting (IB) dendritic plateaus (`dt = 0.5 ms`).
- **Bit-exact GPU + CPU execution (`fused_v2.py`):** Fused Triton CUDA kernels run a 4-organoid chip (24,000 neurons, ~3.6M synapses) at ~0.32 s per simulated second with deterministic ordered sparse delivery (zero GPU atomic float sums) and automatic PyTorch CPU fallback for small/smoke runs.
- **Modular virtual MEA (`MEA`, `MEAConfig`):** Configurable electrode layouts, passing-axon stimulation with terminal exclusion and artifact blanking, inverse-cube extracellular spike detection, and empirical detector dead time.
- **Composable plasticity (`plasticity.py`):** Plug-and-play `STDP` (standard, reversed, triplet, BCM; additive or multiplicative; selectable synaptic-class target mask `exc_target = "all" | "ee" | "ei"`), cubic `Heterosynaptic` pull, passive forgetting, slow rate-based `InhibitoryScaling`, `SynapticScaling`, and `Chain`.
- **Hardware-agnostic interface & checkpointing (`device.py`):** Minimal `Biocomputer` protocol (`stimulate(channels, times_ms, amplitudes)` + `step(ms) -> SpikeBlock`) and complete device + plasticity + RNG state snapshotting (`dev.state()` / `load_state()`) for exact replay or causal state/weight interventions. *(The legacy v1 Izhikevich planar engine in `network.py` / `fused.py` remains untouched and bit-exact for historical comparisons.)*

---

## 2. Latest Calibrated Model — Digital Twin v2.0 (`b2_a6_mid + fs8_v2 + rev_mir_05`)

On top of the engine, our latest frozen model (**Digital Twin v2.0**) is calibrated at the population level to active FinalSpark Neuroplatform forebrain organoids (`fs369` quiet/evoked/mapping + 44 public TU Munich organoids):

| Layer | Frozen Specification (`ARM_PARAMS`, `PLAST_BASE` in `scripts/v3_common.py`) |
|---|---|
| **Chip & Network (`b2_a6_mid`)** | 4 independent virtual organoids × 6,000 neurons (80% E / 20% I) in 900 × 250 µm 3-cluster domes (`bridge = 0.004`, 150 synapses/neuron, 18 delay buckets), AMPA + Mg²⁺-NMDA + GABA_A/GABA_B + STP |
| **Burst Generator** | 25% of excitatory neurons express NMDA-gated, GABA_B-shunted Layer-5 IB dendritic plateaus (`ib_plat_pa = 560`, `ib_tau_dur_ms = 700`, slow AHP `ib_tau_s_ms = 16 s`) producing realistic sparse bursts |
| **MEA Physics (`fs8_v2`)** | 8 electrodes/organoid (2–4–2 layout, 200 µm pitch; 32 ch/chip), terminal-free passing-axon recruitment (`axon_term_um = 40`, `inh_reach_scale = 0.55`, 2 ms blanking), $d_0 = 50\text{ }\mu\text{m}$ detector + 3 ms dead time |
| **Plasticity (`rev_mir_05`)** | Reversed additive pair-STDP (`a_plus = 0.012`, `a_minus = 0.010`, `stdp_scale = 0.05`, `tau = 20 ms`; Verhoog et al., 2013) + heterosynaptic pull (`beta = 1e-3`) + passive forgetting (`tau = 2700 s`) + slow multiplicative `InhibitoryScaling` (`eta = 3e-7`, `min_scale = 0.88`, targeting each E neuron's unfloored 600 s resting rate) |

---

## 3. Quickstart & Using It for Your Own Research

```sh
uv sync
```

### Minimal Python Quickstart (Latest Model, GPU or CPU)

```python
import sys, numpy as np, torch

sys.path.insert(0, "scripts")
from stage19_v2 import configs_of
from v3_common import ARM_PARAMS, PLAST_BASE, make_v3_rules
from biocompute.device import SimulatedBiocomputer

# 1. Build Digital Twin v2.0 (1 well = 6,000 neurons / 8 ch; use wells=4 for a 32-ch chip)
ccfg, mcfg = configs_of(ARM_PARAMS, wells=1, seed=18, model_override={"device": "cuda"})  # auto CPU fallback
dev = SimulatedBiocomputer(ccfg, mcfg)

# 2. Measure per-neuron resting rates (paper uses 30 s warm-up + 600 s rest) & attach rev_mir_05
counts = np.zeros(dev.culture.n, dtype=np.float64)
for _ in range(5):
    dev.step(1000.0)
    counts += dev.oracle_counts
dev.culture.plasticity = make_v3_rules(PLAST_BASE, dev.culture, torch.as_tensor(counts / 5.0, dtype=torch.float32))

# 3. Deliver a 400 pC doublet (amp = charge_pc / 800.0, 10 ms gap) on ch 0 & read SpikeBlock
dev.stimulate(channels=[0, 0], times_ms=[0.0, 10.0], amplitudes=[0.5, 0.5])
block = dev.step(100.0)
print(f"{dev.device} | {len(block.times_ms)} spikes across {block.n_channels} ch")
```

### Adapting the Engine for Your Own Experiments

| Research Goal | How to Do It (Exact Entrypoints) |
|---|---|
| **Customize biology or MEA** | Copy `ARM_PARAMS` (or instantiate `CultureV2Config` / `MEAConfig` directly) to vary neuron count, `wells`, `ib_frac=0.0` (disable IB plateaus), `bridge`, receptor ratios, or electrode pitch/dead time. |
| **Test new plasticity rules & ablations** | Override keys in `PLAST_BASE` (`reversed=False`, `exc_target="ee"` or `"ei"`, `stdp_scale=0.0`, `inh_scaling_eta=0.0`) or assemble a custom `Chain(...)` from `src/biocompute/culture/plasticity.py`. |
| **Checkpoint & run causal transplants** | Snapshot full state via `save_full_checkpoint(dev)` / `load_full_checkpoint(dev, ckpt)` (`scripts/v3_common.py`), then swap `dev.culture.w.copy_(w_donor)` independently of membrane/plateau state (see `scripts/exp1_transplant_v3.py`). |
| **Build custom closed-loop tasks** | Write any environment or decoder against the minimal `Biocomputer` protocol (`stimulate` + `step` in `src/biocompute/device.py`); see `scripts/exp5_reversal_v3.py` for an end-to-end closed-loop template with yoked controls. |
| **Recalibrate to your own MEA wetware** | Replace the quiet/evoked target bands in `scripts/twin_card.py` with your own recording distributions and evaluate candidate parameter sets using the 19-metric scorecard (`scripts/stage19_v2.py`, `scripts/stage2ab_bracket_v2.py`). |

---

## 4. Frozen-Model Experimental Summary (Paper v4, `v2.0-frozen` @ `d03b651`)

All confirmatory studies ran with **zero retuning**, **zero chip-wide runaways**, and **100% within-study hardware homogeneity** across fresh virtual chips (seeds `18–29`, untouched during calibration):

| Study | Script | Scale | Headline Outcome | Key Qualification |
|---|---|---|---|---|
| **Calibration & Hold-Out** | `stage2ab_bracket_v2.py`, `stage2c_holdout_v2.py` | 2 tuning + 2 unseen chips | `18/19` (s0), `17/19` (s1), `16/19` (unseen); `9/9` pooled TU Munich medians | `2/8` individual wells meet all 9 TU Munich; `1/9` near-silent `fs437`; calibration ≠ wetware validation |
| **Exp 3 — 60 m Endurance** | `exp3_endurance_v3.py` | 8 unseen chips (32 orgs) | `0/8` runaways (well max `2.91×`); `192/192` blocks `0.83–1.06×`; `26/32` composite (`27/32` ret.) @ 50% (`24/32` @ 55%) | Near-cap I→E `0.00000`; CFP strict untestable, 20 m fallback PASS, evoked FAIL |
| **Exp 3B — 3 h Extension** | `exp3_endurance_v3.py --mode 180m` | 2 nested chips (8 orgs, *exploratory*) | `0/2` runaways; `144/144` blocks `0.79–1.03×`; `6/8` (75%) @ 50% & 55%; late drift `≤ 0.0012` | Exploratory ($n = 2$ chips); asymptotic convergence not established |
| **Exp 1 — Weight Transplant** | `exp1_transplant_v3.py` | 12 fresh chips, 6 conditions | 60 s sufficiency `+1.1339` (`12/12`), necessity `+0.9182` (`12/12`), opposite inversion `-1.1000` (`12/12`); persists 5 min | 300 s AUC `< 0.5` on `11/12` (raw `< 0` `12/12`); does not claim all memory is exclusively synaptic |
| **Exp 2 — 7-Arm Ablation** | `exp2_ablation_v3.py` | 12 fresh chips (144 runs) | Reversed STDP main `+0.1593` ($p_{\text{Holm}} = 3.39\times 10^{-6}$); E→E `0.703` > Full `0.632` > Conv. `0.319` > E→I `0.177` | E→I (`3.43×` mean rate) & Conv. reverse polarity (repetition boost); `0.0%` ablated-class change verified |
| **Exp 4 — Deviance Control** | `exp4_deviance_v3.py` | 12 fresh chips, 5 conditions | Local SSA `+0.4443` (`12/12`); target-site $\Delta_{\text{DD}} = +0.0622$ equivalent inside `±0.25` ($p_{\text{TOST}} = 0.00332$) | Excludes mean target-site deviance `≥ 0.25` spikes; all-7 `±0.35` passes (`p = 0.047`); gap-5 regularity inconclusive |
| **Exp 5 — Multi-Reversal** | `exp5_reversal_v3.py` | 12 fresh chips, 5 arms | Primary last-15-trial reversal: coached `56.1%` vs controls `48.1–50.8%` ($\max p_{\text{Holm}} \approx 0.03454$); sec. 60 s ret. `+0.0964 z` | Open-loop yoked replay `58.1%` (`-1.94 pp`, `p = 0.573`): no coaching gain detected; `+4.5 ms` timing disclosed & fixed |

Full statistical tables and 119,400 synthetic event/trial rows are archived in [`Dene33/organoid-digital-twin`](https://github.com/Dene33/organoid-digital-twin).

---

## 5. Testing & Reproducing Paper Runs

```sh
# Core simulator & experiment-script tests (194 tests; zero external robotics dependencies):
uv run pytest --ignore=tests/test_robot.py -k "not test_ledger_records_are_consistent"
# Full 196-test suite (when optional CYCLOTRON_DIR is configured):
uv run pytest

# Fast smoke test or byte-exact CPU rescoring of any Paper v4 experiment:
uv run python scripts/exp1_transplant_v3.py --smoke
uv run python scripts/exp1_transplant_v3.py --score-only   # also exp2, exp3 (--mode 60m|180m), exp4, exp5

# Query the full experimental ledger (all tracks, including all 38 Track V entries):
uv run python -I scripts/ledger.py
uv run python -I scripts/ledger.py --full V-exp1-transplant
```

Long GPU sweeps use `scripts/launch.py` and `scripts/watch.py` (smoke test + detached `systemd` unit + `biocompute.runguard.Guard` watchdog + parameter-hashed `job_key` checkpointing).

---

## 6. Repository Structure

| Path | Description |
|---|---|
| `src/biocompute/culture/organoid_v2.py`, `fused_v2.py` | v2 simulator engine (`OrganoidV2`) and bit-exact fused Triton GPU kernels |
| `src/biocompute/culture/plasticity.py` | Modular `STDP`, `Heterosynaptic`, `InhibitoryScaling`, `SynapticScaling`, `Chain` |
| `src/biocompute/mea/electrodes.py`, `device.py`, `runguard.py` | Virtual MEA (`fs8_v2`), `Biocomputer` protocol, full checkpointing, deterministic `job_key` & guards |
| `scripts/v3_common.py`, `scripts/exp1..5_*_v3.py` | Frozen `ARM_PARAMS` / `PLAST_BASE` and Paper v4 Experiments 1–5 + 3B with exact permutation/sign-flip stats |
| `scripts/twin_card.py`, `scripts/stage*_v2.py`, `scripts/tier*_v2.py` | 19-metric biophysical scorecard and Track V calibration / Tier 1–2 scripts |
| `scripts/ledger.py`, `docs/route-to-computation.md` | Complete experiment ledger (consistency-tested) and chronological research log |
| `src/biocompute/culture/network.py`, `fused.py` | Legacy v1 Izhikevich planar culture engine (untouched, bit-exact) |
| `src/biocompute/robot/`, `interface/`, `train/`, `scripts/app*_v2.py`, `view_v2.py` | Archived Asimov 1 / Cart-Pole MuJoCo benchmarks and 3D viewer (Paper Supplementary Section S2) |
| `tests/` | 196 automated tests (determinism, Triton==PyTorch parity, no GPU atomic float sums, ledger & hygiene) |

**Optional robotics env vars (archived Asimov 1 MuJoCo episodes only):** Core engine and Experiments 1–5 need zero robotics dependencies. Re-running `scripts/app1_*`, `app2_*`, `app4b_*`, or `view_v2.py` requires Menlo Research's external `cyclotron` interface and teacher `policy.onnx` via `CYCLOTRON_DIR` (default `../cyclotron`), `ASIMOV_POLICY_DIR` (default `../denebots/site/learn-sim/policies/menlo-reference`), and `ASIMOV_XML`.

---

## Data, Scope & Engineering Conventions

- **Wetware data:** Public TU Munich spontaneous recordings ([Zenodo 10.5281/zenodo.22755004](https://doi.org/10.5281/zenodo.22755004), CC BY 4.0; Itatani & Zavaglia, 2026) and confidential FinalSpark Neuroplatform exports (`fs369`/`fs437`; Jordan et al., 2024). Confidential raw recordings are **never tracked** here (enforced by tests); only derived calibration summaries appear under `outputs/`.
- **Scope:** All simulated findings are *in silico* hypotheses calibrated at the population level and awaiting independent validation on living human cortical organoids.
- **Code conventions:** Source `.py` files intentionally omit docstrings and prose comments (facts live in code, commit messages, `scripts/ledger.py`, and `docs/`); tests enforce code hygiene and zero GPU atomic float sums.

## Citation & License

If you use the `biocompute` simulator engine or Digital Twin v2.0 in your research, please cite:

```bibtex
@misc{cera2026organoidtwin,
  author       = {Denis Cera},
  title        = {Stable Synaptic Plasticity and Causal Memory in Simulated Human Cortical Organoids},
  year         = {2026},
  howpublished = {Preprint; code and verification package at GitHub},
  url          = {https://github.com/Dene33/biocomputing}
}
```

Released under the [MIT License](LICENSE) (`Copyright (c) 2026 Denis Cera`).
