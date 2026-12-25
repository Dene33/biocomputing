# Biocomputing: a digital organoid driving Asimov 1

We want to control a humanoid robot (Menlo Research's Asimov 1) with a biocomputer: living neurons grown on a multi-electrode array (MEA), as offered by Cortical Labs (CL1), FinalSpark (Neuroplatform) or MaxWell Biosystems. We have no culture yet, so this project simulates one. It is a **digital organoid** that the robot reaches only as it would reach real hardware: by stimulating electrodes and reading the spikes they detect.

The culture drives **all 23 joints of Asimov 1 at 50 Hz** in MuJoCo. Two ways to make that work are built and compared:

- **(A) Reservoir.** The culture is a fixed dynamical system. A linear readout from electrode activity to joint actions is trained to imitate the trained walking policy, by DAgger and ridge regression (as in Brainoware, *Nature Electronics* 2023).
- **(B) DishBrain feedback.** The decoder is fixed and only the culture learns, through STDP shaped by feedback. Predictable stimulation follows good outcomes and unpredictable stimulation follows falls (Kagan et al., *Neuron* 2022).

## Layout

| Path | What |
| --- | --- |
| `src/biocompute/device.py` | `Biocomputer` protocol (`stimulate`, `step` → `SpikeBlock`) and `SimulatedBiocomputer`. A real CL1/FinalSpark adapter implements the same protocol. |
| `src/biocompute/culture/network.py` | `OrganoidCulture`: Izhikevich neurons (Izhikevich 2003; 80 % excitatory RS/IB/CH, 20 % inhibitory FS/LTS), a flattened organoid lying on the array, distance-dependent sparse connectivity with axonal delays, Tsodyks–Markram short-term depression, Poisson background, optional slow NMDA-type excitation (`nmda_ratio`, gated by the magnesium block, Jahr & Stevens 1990), optional short-term facilitation (`stf_tau_ms`; a rested synapse still releases U, as in Markram et al. 1998) and slow spike-frequency adaptation (`adapt_inc`, `tau_adapt_ms`). Preset `fs_organoid`: 4 organoids of 10,000 neurons, each a 350 µm disc 150 µm thick (a ~500 µm ball flattened on the array), like one FinalSpark MEA. `wells=K`: K independent organoids, as on a multi-well plate. Torch, CPU or GPU (synaptic delivery as one sparse matrix–vector product per 0.5 ms substep, 32-bit indices; on the GPU the neuron update is one Triton kernel, `culture/fused.py`, equal bit for bit to the torch step, which `fused = False` restores), seeded. |
| `src/biocompute/culture/plasticity.py` | `STDP` (additive, or weight-dependent with `multiplicative=True`; optional inhibitory plasticity with `istdp_eta`, Vogels et al. 2011), `RewardSTDP` (eligibility trace plus a global reward, Izhikevich 2007: an in-silico upper bound, since no such signal can be delivered through electrodes), forgetting towards baseline weights, `SynapticScaling` (per-neuron homeostatic scaling, Turrigiano 2008, bl1's rule with two fixes: each neuron's own resting rate as target, and the exact exponential step instead of bl1's Euler step, which goes negative far above target), `InhibitoryScaling` (opt-in slow rate-based multiplicative I→E homeostatic scaling per excitatory neuron with relative `min_scale`/`max_scale` bounds and `w_max_inh` cap, avoiding Vogels 20 ms spike-pair coaching interference), `Chain` (several rules in order), rest. Track F's options, all off by default: on `STDP`, a triplet term (`triplet_tau_ms`, Pfister & Gerstner 2006), depression scaled by (rate / target)^p (`bcm_tau_ms`, `bcm_power`, their BCM form), the reversed window of adult human cortex (`reversed`, Verhoog et al. 2013) with an optional fast potentiation term (`fast_a`, `fast_tau_ms`), and inhibitory plasticity on I→E synapses only (`istdp_ie_only`). As separate rules: `Heterosynaptic` (on a neuron's spike, its excitatory inputs move toward their starting weights by β·z³, z its own trace, as in Zenke et al. 2015), `TransmitterInduced` (each presynaptic spike adds δ to its excitatory outputs, Zenke et al. 2015) and `IntrinsicHomeostasis` (each neuron's excitability moves toward its target rate, within ± `max_shift`) |
| `src/biocompute/culture/aging.py` | Excitability drift and cell loss over days |
| `src/biocompute/culture/organoid_v2.py` | `OrganoidV2` (track V, the biophysical Digital Twin v2.0, frozen as `b2_a6_mid` + `rev_mir_05`, beside untouched v1): conductance-based leaky integrate-and-fire neurons (C, g_L, E_L, refractory period; optional AdEx exponential term `delta_t_mv`, off), log-normal tonic drive per neuron (`tonic_exc`, `tonic_spread`), membrane noise, conductance-based spike-frequency adaptation on excitatory cells (inhibitory cells fast-spiking, not adapting by default), AMPA, NMDA with a rise time and the magnesium block, GABA-A and slow GABA-B (rise 40 ms, decay 200 ms) conductances with their reversal potentials, two release channels per cell so E->E synapses can depress while E->I synapses facilitate (efficacy u·x, no division by U), optional two-scale intra-group excitatory tracts (`long_exc_frac`, `long_exc_um`), and optional Layer-5 intrinsically bursting dendritic plateaus (`ib_frac`, `ib_gn_thr`, `ib_plat_pa`, `ib_sahp_pa`, `ib_tau_d_ms`, `ib_tau_dur_ms`, `ib_tau_s_ms`, plus opt-in `ib_mg_gate`, `ib_gb_shunt`, `ib_self_kick`; off by default). A dome on the array (`radius_um`, `dome_um`), distance wiring with separate excitatory and inhibitory lengths, optional rosette clusters joined by a smooth `bridge` factor (1 = no clusters' effect; no hard walls). Same plasticity interface as v1 (`w`, `pre`, `post`, `syn_exc`, `write_weights`, `synapses_of`), with bit-exact fused Triton plasticity (`stdp_step_v2`, `het_step_v2`) in `culture/fused_v2.py`. Delivery is one ordered sparse product on CPU and GPU; on the GPU the neuron update is one Triton kernel (`culture/fused_v2.py`) equal bit for bit to the torch step. Presets `cpu_v2`, `fs_organoid_v2` (4 organoids of 6,000 neurons, 900 µm base, 250 µm high). `SimulatedBiocomputer` picks v1 or v2 from the config. |
| `src/biocompute/mea/electrodes.py` | MEA: multi-unit detection with distance-dependent probability, false positives, dead channels, stimulation that falls off with distance (or, with `stim_mode="axon"`, fires every neuron whose axon passes within `axon_reach_um`·√amplitude of the electrode, as short pulses do in cortex; off by default), rate and amplitude limits, artifact blanking. Presets `mcs60` (60 channels, 200 µm), `grid256`, `hd1024` (MaxWell-like), `fs8` (FinalSpark: 8 electrodes per organoid at 200 µm in rows of 2, 4 and 2, 30 µm across, 4 wells, as the TU Munich record of FinalSpark organoids describes the chips). One grid per well. Preset `fs8_v2` (track V): `detect_mode="amplitude"`, multi-unit threshold detection (each cell's spike amplitude falls off as 1/(1+(d/`amp_d0_um`)²)^(`amp_falloff`/2) with a log-normal size, amplitudes of cells firing in the same step add exactly, Gaussian noise, threshold `threshold_sd`·`noise_uv`, FinalSpark's 3 ms rule applied in the detector and carried across blocks and saved state), and `stim_mode="axon_p"` (or `"soma_p"`): excitatory and inhibitory axons (with optional `axon_term_um` stopping straight segments before the postsynaptic soma to avoid terminal convergence) or local somata recruited with a probability that rises smoothly around the reach (`recruit_softness`, optional `inh_reach_scale`). |
| `src/biocompute/interface/` | Encoders (observation → pulses; amplitude or rate coding; identity, PCA, supervised or random projection), spike features, ridge readout (`LinearReadout`, GPU for thousands of features), trained nonlinear decoder (`MLPReadout`), the fixed motor-map decoder, DishBrain feedback (Kagan et al. 2022: predictable stimulation, 100 Hz for 100 ms on every sensory electrode, for staying up; unpredictable, 5 Hz for 4 s at random electrodes, for a fall) |
| `src/biocompute/robot/asimov.py` | `AsimovEnv`: Asimov 1 stepped one 20 ms control step at a time, built on cyclotron's `sim2sim` |
| `src/biocompute/robot/teacher.py` | The trained walking policy (ONNX): the teacher and the ceiling |
| `src/biocompute/loop.py` | The closed loop. The culture needs 20 ms of its own time to answer, so an action applies one step late. |
| `src/biocompute/train/` | Tasks, DAgger (serial, and `parallel.py`: several copies of the same dish in worker processes), feedback sessions |
| `scripts/` | `characterise_culture.py`, `baselines.py`, `train_reservoir.py`, `train_dagger.py` (parallel DAgger, ridge or MLP decoder), `eval_readout.py` (many seeds, ablations), `train_feedback.py`, `evaluate.py`, `view.py`, `view_v2.py` (real-time interactive MuJoCo 3D viewer with embedded organoid HUD, state cache, and side-by-side MP4 renderer for Digital Twin v2.0 App 1 & App 2), `film/` (narrated explainer film pipeline built from stored result JSONs + MuJoCo replays, verified by `numbers_check.py`), `train_expert.py` / `program_expert.py` (stance-only balance experts: they cannot pass `stand_push`), `run_suite.sh` (the reservoir comparison: every readout source and MEA size in parallel) |
| `scripts/` (experiments) | `reflex_oracle.py`, `blind_teacher.py`, `no_imu_student.py`, `vestibular_probe.py`, `trigger_probe.py`, `adaptation_slot.py`, `struggle_signal.py`, `coach_probe.py`, `dish_regimes.py`, `burst_probe.py`, `cartpole_replication.py`, `cebra_probe.py`, `bl1_drift.py` (with `bl1_checks.py`, `bl1_rep_analysis.py`; runs in bl1's own venv), `closed_loop_vestibular.py` (with `closed_loop_falls.py`), `closed_loop_sessions.py`, `public_data_targets.py`, `real_drift.py`, `realism_scorecard.py` (with `burst_spread.py`), `takeover_rerun.py`, `weak_synapses.py`, `day_drift.py`, `real_pathways.py`, `organoid_scorecard.py` (the last three on FinalSpark's exports, read by `finalspark_data.py`), `spikehub_fetch.py` (SpikeHub audit/fetch helper), and Track V (`twin_card.py`, `stage1_v2.py`–`stage2c_holdout_v2.py`, `tier1_v2.py`, `tier1_b2_v2.py`, `tier2_v2.py`–`tier2_pre3b_v2.py`, `app1_asimov_adapt_v2.py`, `app2_ssa_push_v2.py`, `app4a_cartpole_v2.py`, `app4b_vestibular_v2.py`, `app2_confirm_v2.py`, `app1_confirm_v2.py`): one experiment each; results in [docs/route-to-computation.md](docs/route-to-computation.md), `scripts/ledger.py`, and the commit log |
| `scripts/launch.py`, `scripts/watch.py`, `src/biocompute/runguard.py` | Guarded long runs: smoke test, detached systemd unit, in-run checks, watchdog, result files named by their settings (`job_key`) |
| `scripts/ledger.py` | The experiment ledger: every experiment arm by arm (question, settings changed, outcome, verdict, commit, result files) and the findings drawn from them (works / dead end / open, with their evidence). A test fails on a setting name the model doesn't have, a missing commit or result file, or a tracked result no record cites |
| `src/biocompute/eval/dish_channel.py` | A dish as a statistical channel (delay, update rate, noise, gain), the stand-in for the culture in Phases 2 and 3.1 |
| `wsp/controller/` | Weight-space programming of the robot-side controller (Phase 2). `track_a.py` needs `teacher_weights.npz`, written from the teacher's ONNX by `export_teacher.py` |

## Setup

```sh
uv sync
uv run pytest
```

The robot side is reused, not copied. The following paths are read from sibling checkouts, and each can be overridden with an environment variable:

| Variable | Default | What |
| --- | --- | --- |
| `CYCLOTRON_DIR` | `../cyclotron` | Menlo's training repo, tested at `285ed7d`. Only `source/cyclotron/cyclotron/sim2sim.py` is imported, which needs no Isaac Sim. |
| `ASIMOV_POLICY_DIR` | `../denebots/site/learn-sim/policies/menlo-reference` | Teacher `policy.onnx` and its `env.yaml` (78 inputs, 23 outputs) |
| `ASIMOV_XML` | `$CYCLOTRON_DIR/third_party/asimov-1/sim-model/xmls/asimov_1.xml` | Asimov 1 MJCF |

`tests/test_robot.py` checks that the stepwise `AsimovEnv` driven by the teacher reproduces `cyclotron.sim2sim.play_velocity` exactly.

**Data from FinalSpark.** The whole-life datasets fs369 and fs437 come from FinalSpark's Neuroplatform
(finalspark.com; Jordan et al. 2024, *Front. Artif. Intell.* 7:1376042). They are confidential and used here for
research with FinalSpark cited as the data source. Neither the datasets nor the per-day, per-session or
per-electrode tables derived from them are in this repository (`outputs/public_data/raw/finalspark/` and the derived
outputs are gitignored, and a test fails if one is tracked). Only summary results appear here and in the commit log.

## Running

```sh
uv run scripts/characterise_culture.py --seconds 30             # spontaneous + evoked activity, raster PNG
uv run scripts/baselines.py                                     # teacher (ceiling) and zero action (floor) per task
uv run scripts/train_reservoir.py --task stand_push --source mea --mea hd1024
uv run scripts/train_reservoir.py --task stand_push --source none   # control: no culture (linear policy)
uv run scripts/train_reservoir.py --task stand_push --source dead   # control: culture without recurrent synapses
uv run scripts/train_reservoir.py --task stand_push --source oracle # control: read every neuron
uv run scripts/train_feedback.py --protocol scratch --task stand_push --condition dishbrain --minutes 10
uv run scripts/train_feedback.py --protocol adapt --readout outputs/reservoir/<run> --perturb weak_knees
uv run scripts/evaluate.py                                      # outputs/report.md
uv run scripts/view.py outputs/reservoir/<run>                  # live MuJoCo viewer
uv run scripts/view.py outputs/reservoir/<run> --video run.mp4  # robot + MEA heatmap + raster

# The current best design (17/20 on stand_push): 6 wells as the sensory path, MLP decoder with efference copy
uv run scripts/train_dagger.py --culture gpu_20k --mea grid256 --wells 6 --diverse-wells \
    --projection identity --n-stim 52 --encoder-gain 0.5 --efference --readout mlp \
    --mea-set stim_length_um=120 --slots 0 5 10 15 --workers 4 --threads 1 --rounds 16 --episodes 12
uv run scripts/train_dagger.py --source none --projection identity --n-stim 52 --encoder-gain 0.5 \
    --efference --readout mlp --workers 6 --rounds 14 --episodes 12           # control: no culture
uv run scripts/eval_readout.py outputs/dagger/<run> --seeds 20                # fresh push seeds
uv run scripts/eval_readout.py outputs/dagger/<run> --control silent          # ablations: silent | dead | zero
uv run scripts/reflex_oracle.py                                               # stance + recovery primitives, oracle choice
```

Long runs go through `scripts/launch.py`: it smoke-tests the script (`--smoke`, the whole pipeline at tiny scale),
then starts it as a detached systemd unit, so an editor crash can't kill it. `scripts/watch.py` follows the log and
stops the unit on an error, a failed in-run check (`biocompute.runguard.Guard`) or a stall. Its exit code is the
alarm: 3 for an error or failed check, 4 for a stall (no log output or heartbeat for `--stall-min`), 0 for a clean
end, 2 for an unclean one. `Guard.culture` checks that the state is finite, weights stay within [0, cap] and don't
pile up at any other value, and electrode rates are plausible:

```sh
uv run scripts/launch.py --unit bio-X --log outputs/X/run.log -- scripts/foo.py <args>
uv run scripts/watch.py --unit bio-X --log outputs/X/run.log
```

With several GPU worker processes, `--mps` runs them through CUDA MPS (a `bio-mps` unit, stopped by hand afterwards), so they share the GPU instead of taking turns: on `fs_organoid`, 3 workers then give 0.26 s per simulated second in total, against 0.39 without MPS and 0.35 for one worker alone.

`train_dagger.py` checkpoints every round and `cartpole_replication.py` saves when stopped; both resume when the same
command is run again. Finished jobs and checkpoints are named by every setting they depend on
(`biocompute.runguard.job_key`), so a rerun with a setting changed computes anew instead of reusing other settings'
results; code changes are not in the name, so after one, run into a fresh `--out`. Runs repeat bit for bit: the same
seed gives the same result on the GPU, also across a stop and resume. Sums go through ordered operations
(`OrganoidCulture.excitatory_input`, the delivery matrix), and a test fails on any new atomic float sum.

The code carries no docstrings or prose comments: facts live in the code, the commit messages and these .md
files, and no new .md file is added. A test fails on any docstring, on any comment other than `# noqa` or a reviewed
one-line warning (`REVIEWED_COMMENTS` in `tests/test_scripts.py`), and on any .md file beyond the existing ones.

What was tried and what came of it is in `scripts/ledger.py`. Query it before proposing a run, and commit a new
result together with its record (a new record may leave its commit empty: the query finds the commit that added it).

```sh
uv run python -I scripts/ledger.py                            # findings by status, then one line per experiment
uv run python -I scripts/ledger.py stp_tau_rec_ms w_exc       # findings and every arm that changes these settings
uv run python -I scripts/ledger.py --full F-pretest-2         # one whole record; --json for everything
```

The commands behind the committed experiment results. Each run's numbers are in its commit, cited in the route doc's
results table. Each script's original description (design, gates, controls, results) was taken out of the code
after commit d3c85c4 and stays readable with `git show d3c85c4:<path>`. Long runs use the `launch.py` / `watch.py` pair above with the same unit and log, and
`systemctl --user stop <unit>` stops one gracefully; relaunching the same command resumes it.

```sh
uv run scripts/blind_teacher.py; uv run scripts/no_imu_student.py                    # Phase 1.1, Gate G1
uv run scripts/vestibular_probe.py; uv run scripts/trigger_probe.py collect           # Phase 3.1, push trigger
uv run scripts/trigger_probe.py run --n-stim 32 --wells 6 --encoding axis
uv run scripts/adaptation_slot.py; uv run scripts/struggle_signal.py                  # Phase 4 sims
uv run scripts/coach_probe.py; uv run scripts/coach_probe.py --dose --seeds 0 1
uv run scripts/dish_regimes.py; uv run scripts/dish_regimes.py --nmda 0.4 --live-only
uv run scripts/burst_probe.py
uv run scripts/launch.py --unit bio-cebra --log outputs/cebra_probe/run.log --with cebra -- scripts/cebra_probe.py
uv run scripts/cartpole_replication.py                                                # cart-pole protocol
uv run scripts/launch.py --unit bio-cp --log outputs/cartpole_replication/run.log -- \
    scripts/cartpole_replication.py --drift --drift-scales 1 --drift-pairs 0.01:30 --drift-seconds 600
uv run scripts/launch.py --unit bio-bl1-rep --log outputs/bl1_drift/rep/run.log -- \
    --project /mnt/datadisk/repos/bl1 --no-sync python scripts/bl1_drift.py --variant shipped fixed \
    --seed 42 43 44 45 46 --pulse-ms 20 0.5 --controls --workers 3 --root outputs/bl1_drift/rep
uv run --project /mnt/datadisk/repos/bl1 --no-sync python scripts/bl1_checks.py      # the port against bl1's code
python3 scripts/bl1_rep_analysis.py
# Track A
uv run scripts/launch.py --unit bio-a1 --log outputs/closed_loop_vestibular/run.log -- \
    scripts/closed_loop_vestibular.py --workers 3                                     # A1, run 1
#   A1b: the same command plus --edit affine --seed-base 9100 --out outputs/closed_loop_vestibular_affine
uv run scripts/closed_loop_falls.py --traces                                          # A1b falls (GPU, ~3 min)
uv run scripts/launch.py --unit bio-a2 --log outputs/closed_loop_sessions/run.log -- \
    scripts/closed_loop_sessions.py --workers 3                                       # A2
uv run scripts/launch.py --unit bio-a2c --log outputs/closed_loop_sessions_refit/run.log -- \
    scripts/closed_loop_sessions.py --arms refit60 refit30 refit10 recal ideal_imu zero_action \
    --seed-base 9300 --out outputs/closed_loop_sessions_refit --workers 3              # A2c
uv run scripts/launch.py --unit bio-a2d --log outputs/day_drift/run.log -- python -I scripts/day_drift.py --workers 3
uv run scripts/launch.py --unit bio-a2d-cal --log outputs/day_drift/run_calibrate.log -- \
    python -I scripts/day_drift.py --calibrate --workers 3                            # A2d part 2
uv run scripts/launch.py --unit bio-a2d-run --log outputs/closed_loop_sessions_a2d/run.log -- \
    scripts/closed_loop_sessions.py --conds day0 day1_down day1_up day3_down day3_up day7_down day7_up \
    day7_stress --arms refit60 stale ideal_imu zero_action --seed-base 9400 \
    --out outputs/closed_loop_sessions_a2d --workers 3                                # A2d
# Track B and public data
uv run python -I scripts/public_data_targets.py fetch analyze                        # B0 (downloads are gitignored)
uv run scripts/launch.py --unit bio-b1 --log outputs/drift_scaling/run.log -- \
    scripts/cartpole_replication.py --drift --drift-seeds 0 1 2 --drift-scales 0 1 \
    --drift-homeo 0 1e-5 1e-4 --drift-seconds 600 --workers 4 --out outputs/drift_scaling        # B1
uv run scripts/launch.py --unit bio-b1m --log outputs/drift_scaling/run_multiplicative.log -- \
    scripts/cartpole_replication.py --drift --stdp-rule multiplicative --drift-seeds 0 1 2 \
    --drift-scales 0 1 --drift-homeo 0 1e-5 1e-4 --drift-seconds 600 --workers 4 --out outputs/drift_scaling   # the check
uv run scripts/launch.py --unit bio-realdrift --log outputs/real_drift/run.log -- python -I scripts/real_drift.py
uv run scripts/launch.py --unit bio-takeover --log outputs/takeover_rerun/run.log -- scripts/takeover_rerun.py --workers 3
uv run scripts/launch.py --unit bio-real --log outputs/realism_scorecard/run.log -- scripts/realism_scorecard.py --workers 3
uv run python -I scripts/burst_spread.py model; uv run python -I scripts/burst_spread.py wagenaar
uv run scripts/launch.py --unit bio-weak --log outputs/weak_synapses/run_realism.log -- \
    scripts/weak_synapses.py --part realism --workers 3                               # step 4 (part 2 never ran)
uv run python -I scripts/real_pathways.py; uv run python -I scripts/real_pathways.py --fs fs437
uv run python -I scripts/organoid_scorecard.py                                       # organoid column, part A
uv run scripts/launch.py --unit bio-orgsc --log outputs/organoid_scorecard/run.log -- \
    python -I scripts/organoid_scorecard.py --evoked --workers 3                      # part B
# Track F
uv run python -I scripts/public_data_targets.py tum                                  # F3 hold-out: TU Munich organoids
uv run scripts/launch.py --unit bio-fit --log outputs/fit_organoid/run.log -- \
    python -I scripts/fit_organoid.py --workers 3                                     # F3 fit (~48 GPU-hours)
uv run python -I scripts/fit_organoid.py --score-only                                # F3 gate from the stored runs
uv run scripts/launch.py --mps --unit bio-refit --log outputs/refit_organoid/run.log -- \
    python -I scripts/refit_organoid.py --workers 3                                   # F3b guided refit (~48 GPU-hours)
uv run python -I scripts/refit_organoid.py --score-only                              # F3b gate from the stored runs
uv run scripts/launch.py --mps --unit bio-f4check --log outputs/drift_organoid/check.log -- \
    python -I scripts/drift_organoid.py --check --workers 3                           # F4's plasticity-off check (~45 min)
uv run scripts/launch.py --mps --unit bio-f4 --log outputs/drift_organoid/run.log -- \
    python -I scripts/drift_organoid.py --workers 3                                   # F4, only if F3 passed
uv run scripts/launch.py --mps --unit bio-structure --log outputs/structure_organoid/run.log -- \
    python -I scripts/structure_organoid.py --workers 3                               # structure pre-test (~2.8 h)
uv run scripts/launch.py --mps --unit bio-structure2 --log outputs/structure_organoid/run2.log -- \
    python -I scripts/structure_organoid.py --second --workers 3                      # second pre-test, 12 runs (~1.1 h)
uv run scripts/launch.py --mps --unit bio-fade --log outputs/reply_fade/run.log -- \
    python -I scripts/reply_fade.py --workers 3                                       # reply fade, 18 runs (~35 min)
uv run scripts/launch.py --mps --unit bio-structure3 --log outputs/structure_organoid/run3.log -- \
    python -I scripts/structure_organoid.py --third --workers 3                       # gap between groups, 14 runs (~1.3 h)
uv run scripts/launch.py --mps --unit bio-structure4 --log outputs/structure_organoid/run4.log -- \
    python -I scripts/structure_organoid.py --fourth --workers 3                      # smaller reach, weaker inhibition, 12 runs (~65 min)
uv run scripts/launch.py --mps --unit bio-structure5 --log outputs/structure_organoid/run5.log -- \
    python -I scripts/structure_organoid.py --fifth --workers 3                       # pulse that fires axons, 12 runs (~65 min)
uv run scripts/launch.py --mps --unit bio-trace --log outputs/structure_organoid/trace.log -- \
    python -I scripts/structure_organoid.py --trace --workers 3                       # replies per pulse, 6 replayed runs (~35 min)
uv run scripts/launch.py --mps --unit bio-recovery --log outputs/structure_organoid/recovery.log -- \
    python -I scripts/structure_organoid.py --recovery --workers 3                    # synapse recovery and release, 8 runs (~50 min)
uv run scripts/launch.py --mps --unit bio-reach --log outputs/structure_organoid/reach.log -- \
    python -I scripts/structure_organoid.py --reach --workers 3                       # smaller axon reach, recovery 0.3 s, 6 runs (~35 min)
uv run scripts/launch.py --mps --unit bio-excitation --log outputs/structure_organoid/excitation.log -- \
    python -I scripts/structure_organoid.py --excitation --workers 3                  # weaker excitation at 12 µm, 12 µm on seeds 2-3, 6 runs (~35 min)
uv run scripts/launch.py --mps --unit bio-excitation-fine --log outputs/structure_organoid/excitation_fine.log -- \
    python -I scripts/structure_organoid.py --excitation-fine --workers 3             # excitation 0.85-0.95x at 12 µm, 6 runs (~35 min)
uv run python -I scripts/structure_organoid.py --score-only                          # its readings from the stored runs
uv run scripts/launch.py --mps --unit bio-pretest --log outputs/refit_grouped/pretest.log -- \
    python -I scripts/refit_grouped.py --pretest --workers 3                          # pre-test under the replayed real sequence, 12 runs (~100 min)
uv run scripts/launch.py --mps --unit bio-pretest2 --log outputs/refit_grouped/pretest2.log -- \
    python -I scripts/refit_grouped.py --pretest 2 --workers 3                        # second pre-test: slow, shallow synapse store, 12 runs (~105 min)
uv run scripts/launch.py --mps --unit bio-refit-grouped --log outputs/refit_grouped/run.log -- \
    python -I scripts/refit_grouped.py --workers 3                                    # step 4 refit, first 24 of 48 GPU-hours, then a review
uv run scripts/launch.py --mps --unit bio-refit-grouped2 --log outputs/refit_grouped/run2.log -- \
    python -I scripts/refit_grouped.py --workers 3 --until-h 48                       # its second half and confirmation, only on a new yes
uv run python -I scripts/refit_grouped.py --score-only                               # its readings from the stored runs
uv run python -I scripts/refit_grouped.py --pretest --score-only                     # the pre-test's readings from the stored runs
uv run python -I scripts/refit_grouped.py --pretest 2 --score-only                   # the second pre-test's, with replies by rest time, real and model
# Track V
uv run scripts/launch.py --mps --unit bio-v2-s1a --log outputs/stage1_v2/run_1a.log -- \
    python -I scripts/stage1_v2.py --phase 1a --workers 3                             # Stage 1A: 64-arm v2 regime scout (~1 GPU-h)
uv run scripts/launch.py --mps --unit bio-v2-s1 --log outputs/stage1_v2/run_all.log -- \
    python -I scripts/stage1_v2.py --phase all --workers 3                            # Stage 1A + refine + 1B card & plasticity (<= 10 GPU-h)
uv run scripts/launch.py --mps --unit bio-v2-s18 --log outputs/stage18_v2/stage18.log -- \
    scripts/stage18_v2.py --phase all --workers 3                                     # Stage 1.8: fused IBPlateau search + 4-well card/plast (<= 4.5 GPU-h)
uv run scripts/launch.py --unit bio-v2-s18n --log outputs/stage18_v2/stage18_nudge.log -- \
    scripts/stage18_v2.py --phase nudge --workers 1                                   # Stage 1.8B nudge: 3 IB bridge arms (<= 2.5 GPU-h)
uv run python scripts/stage18_v2.py --phase all --score-only                          # Stage 1.8 byte-exact rescore (also --phase nudge --score-only)
uv run python scripts/stage19_v2.py --workers 1                                       # Stage 1.9: dual-seed (0, 1) unlock run (<= 3.5 GPU-h)
uv run python scripts/stage19_v2.py --score-only                                      # Stage 1.9 byte-exact rescore
uv run python scripts/tier1_v2.py --workers 1                                         # Tier 1: 60-min endurance + le Feber T1 on m1_r155 (<= 10 GPU-h)
uv run python scripts/tier1_v2.py --score-only                                        # Tier 1 byte-exact rescore
uv run python scripts/tier2_v2.py --workers 1                                         # Tier 2: Eytan SSA, paired conditioning, closed-loop reversal (<= 7 GPU-h)
uv run python scripts/tier2_v2.py --score-only                                        # Tier 2 byte-exact rescore
uv run python scripts/tier2b_is_v2.py --workers 1                                     # Tier 2B: rate-based InhibitoryScaling proof suite (<= 4.5 GPU-h)
uv run python scripts/tier2b_is_v2.py --score-only                                    # Tier 2B byte-exact rescore
uv run python scripts/tier2c_fix_v2.py --workers 1                                    # Tier 2C: bounded InhibitoryScaling + 16 s recovery fix (<= 4.2 GPU-h)
uv run python scripts/tier2c_fix_v2.py --score-only                                   # Tier 2C byte-exact rescore
uv run python scripts/stage2a_scout_v2.py --workers 1                                 # Stage 2A: 6-arm biophysical reply-SNR scout (<= 4.0 GPU-h)
uv run python scripts/stage2a_scout_v2.py --score-only                                # Stage 2A byte-exact rescore
uv run python scripts/stage2ab_bracket_v2.py --workers 1                              # Stage 2A-bis: 6-arm a1/a2-to-a6 axon_p bracket (<= 4.2 GPU-h)
uv run python scripts/stage2ab_bracket_v2.py --score-only                             # Stage 2A-bis byte-exact rescore
uv run python scripts/stage2b_polish_v2.py --workers 1                                # Stage 2B: 3-arm locality polish + non-ratcheting plasticity gate (<= 4.2 GPU-h)
uv run python scripts/stage2b_polish_v2.py --score-only                               # Stage 2B byte-exact rescore
uv run python scripts/stage2b2_v2.py --workers 1                                      # Stage 2B-bis Option A: zero-tonic polish + 0.5 Hz stab & dual-seed 2B LTP (<= 4.0 GPU-h)
uv run python scripts/stage2b2_v2.py --score-only                                     # Stage 2B-bis byte-exact rescore
uv run python scripts/stage2c_holdout_v2.py --workers 1                               # Stage 2C: frozen b2_a6_mid unseen seeds 2-3 + TU Munich hold-out & 0.25 Hz stab (<= 2.6 GPU-h)
uv run python scripts/stage2c_holdout_v2.py --score-only                              # Stage 2C byte-exact rescore
uv run python scripts/tier2_b2_v2.py --workers 1                                      # Step 3A: Tier 2 (2A SSA, 2B LTP/LTD, 2C reversal) on frozen b2_a6_mid + is_s3 (<= 4.2 GPU-h)
uv run python scripts/tier2_b2_v2.py --score-only                                     # Step 3A byte-exact rescore
uv run python scripts/tier2_opt1_v2.py --workers 1                                    # Step 3A-bis Option 1: rev_mir_is3 (2A+2B+2C) + pair_ltd_is3 (2B) on b2_a6_mid (<= 4.6 GPU-h)
uv run python scripts/tier2_opt1_v2.py --score-only                                   # Option 1 byte-exact rescore
uv run python scripts/tier2_pre3b_v2.py --workers 1                                   # Step 3A-ter Pre-Tier-1 gate: rev_mir 0.05 vs 0.08 10-min 0.25 Hz stab + 0.08 2C (<= 3.6 GPU-h)
uv run python scripts/tier2_pre3b_v2.py --score-only                                  # Pre-Tier-1 gate byte-exact rescore
uv run python scripts/tier1_b2_v2.py --workers 1                                      # Step 3B final stamp: 60-min 0.25 Hz Tier 1 + le Feber T1 on b2_a6_mid + rev_mir_05 (<= 7.0 GPU-h)
uv run python scripts/tier1_b2_v2.py --score-only                                     # Step 3B byte-exact rescore
uv run python scripts/app1_asimov_adapt_v2.py --workers 1                             # App #1 (Route 1): 6-chip v2.0 coached adaptation on live Asimov 1 in MuJoCo (<= 8.5 GPU-h)
uv run python scripts/app1_asimov_adapt_v2.py --score-only                            # App #1 byte-exact rescore
uv run python scripts/app2_ssa_push_v2.py --workers 1                                 # App #2 (Route 2): 6-chip v2.0 unsupervised SSA push/anomaly detector (<= 3.2 GPU-h)
uv run python scripts/app2_ssa_push_v2.py --score-only                                # App #2 byte-exact rescore
uv run python scripts/app4b_vestibular_v2.py --workers 1                              # App #4B (Track A on fs8_v2): 50/200 Hz vestibular relay + dead/plastic controls (<= 3.0 GPU-h)
uv run python scripts/app4b_vestibular_v2.py --score-only                             # App #4B byte-exact rescore
uv run python scripts/app4a_cartpole_v2.py --workers 1                                # App #4A: Robbins Cart-Pole + 10-min drift on frozen v2.0 (<= 4.6 GPU-h)
uv run python scripts/app4a_cartpole_v2.py --score-only                               # App #4A byte-exact rescore
uv run python scripts/app2_confirm_v2.py --workers 1                                  # Confirmatory Study 1 (primary): 12 fresh chips s6-17 + stdp_off control (<= 8.0 GPU-h)
uv run python scripts/app2_confirm_v2.py --score-only                                 # Confirmatory Study 1 byte-exact rescore
uv run python scripts/app1_confirm_v2.py --workers 1                                  # Confirmatory Study 2 (secondary): 12 fresh chips s6-17 live Asimov 1 adapt (<= 16.0 GPU-h)
uv run python scripts/app1_confirm_v2.py --score-only                                 # Confirmatory Study 2 byte-exact rescore
uv run python -I scripts/view_v2.py --mode app2 --seed 14 --std-k 0 --control stdp_off  # Real-time 3D MuJoCo viewer + live organoid HUD (append --video out.mp4 for MP4)
uv run python -I scripts/view_v2.py --mode app1 --seed 11                             # Real-time 3D MuJoCo coached adaptation & reversal showcase
uv run python scripts/film/numbers_check.py                                           # Verify explainer film on-screen numbers against stored result JSONs
```

Tasks (`src/biocompute/train/tasks.py`):

| Task | What it asks |
| --- | --- |
| `stand` | Stand for 20 s |
| `stand_push` | Stand while 120–200 N pushes arrive every 3 s |
| `walk` | Walk at 0.4 m/s |
| `walk_schedule` | Walk, turn and stop on a schedule |

**Zero action stands on flat ground**: holding the default pose with PD keeps Asimov 1 up for 20 s. So `stand` alone proves nothing, and `stand_push` is the first rung where a controller has to do something.

## Culture realism

The `cpu_2k` preset is tuned so that spontaneous activity looks like a cortical organoid or culture on an MEA:

- sparse firing of about 0.6 Hz on average, with interneurons faster than excitatory cells;
- network bursts every ~2–3 s (interval CV ≈ 0.3; measured against real cultures, the `gpu_20k` culture bursts
  every 1.4 s and too regularly: see the realism scorecard under Next);
- most spikes inside bursts (~75 %).

Against FinalSpark's organoids (26 November, `scripts/organoid_scorecard.py`, scored on organoid-sized blocks of
8 electrodes) the `gpu_20k` culture is in range on none of five measures: it fires 5.3 Hz against 1.6, bursts 39 times
a minute against 0.85, for 41 ms against 752, regularly (CV 0.32 against 1.08), with 80% of spikes in bursts against
35%. A single pulse drives only the electrode it is given on; in the organoids it reaches 2–3 neighbours (11–17 of 56
electrode pairs respond, about 1.4 spikes each).

It also responds to single-electrode stimulation. Bursts end because short-term depression uses up synaptic resources, as in culture models. These are plausible ranges, not a fit to one dataset: reports for organoids (e.g. Trujillo et al., *Cell Stem Cell* 2019) and dissociated cultures (Wagenaar et al., *BMC Neuroscience* 2006) vary with age and protocol. The realism dials are neuron count, electrode count and pitch, detection radius, noise, dead channels, stimulation limits, latency, forgetting time constant and aging.

## Current status (25 December 2026 — Final Pre-Paper Experimental State)

Track V's population-level biophysical **Digital Twin v2.0** (`OrganoidV2` + `fs8_v2` **`b2_a6_mid`** with **`rev_mir_05`** reversed STDP + slow non-ratcheting `InhibitoryScaling`, frozen at `b9695ab` beside untouched bit-exact v1; `183` passing culture + script tests including `test_ledger_records_are_consistent`) has completed calibration, 60-minute endurance, pilot applications (`#1, #2, #4A, #4B`), two 12-chip confirmatory studies (`seeds = 6–17`, `48/48` usable organoids, `0` runaways, two-sided), and real-time MuJoCo visualization:

- **19-row biophysical card & unseen hold-out (`V-stage2a-bis`, `V-stage2c-holdout`):** calibrated to FinalSpark `fs369` and TU Munich (`twin_card.py` pools both in its quiet bands; evoked reply bands rest on `2` `fs369` organoids; near-silent `fs437` matches `1/9`), clearing `18/19` on `seed = 0` (first official `twin_card` PASS), `17/19` on `seed = 1` & pooled (`10/10` evoked rows), **`16/19` on unseen `seeds = 2, 3`** (`72/72 = 100%` usable quads across all `18` chips `s0–17`), and **`5/5` gated / `9/9` (`100%`) ALL standalone TU Munich (`44` FinalSpark organoids)** inside `p5–p95` (`5/9` IQR).
- **60-minute Tier 1 endurance & le Feber T1 (`V-tier1-b2`):** **FULL PASS** (`pass = True`, `pass_with_moved = True`, `0` runaways): `6/8 (75%)` organoids passed `hour_rel_core`, `hour_rel_f4` (`moved <= 1`), and `all_blocks_passing` (`48/48` calm 10-min blocks `0.826–1.029× off`, `16/16` separated live wires `1.55–4.10` spikes), `5/5` `weights_ok` (`ee_gt10 = 6.17%` [`5.8×` `unstim`], `ee_ratio = 0.993`, `ie_ratio = 1.030`, late 20-min `|Δie| = 0.0057`, `ie_cap = 0`), and `4/4` `t1_full_persist` PASS.
- **Tier 2 directed learning (`V-tier2-opt1`, `V-tier2-pre3b`):** **first official `2A` Eytan SSA PASS** (`+0.133` online `p = 0.0033`, `+0.087` `30 s` post `p = 0.013`, `6/8+`), `8/8` causal `2B` depression (`p = 0.016`), **`61.7%` online `2C` reversal** (`B0 = 57.5%`, `B1 = 65.8%`, `p = 0.006–0.012` vs `random`/`frozen`), and significant **`60 s` frozen synaptic reversal vs all 3 controls** (`p = 0.011–0.034` at `stdp_scale = 0.08`, `94%` persistence at `0.05`); companion Hebbian preset `is_s3` holds `8/8` timing-specific `2B` LTP (`p = 0.0011` vs `off`, `p = 0.010` vs `unpaired`).
- **Confirmatory Study 1 — Primary (`V-app2-confirm`, `outputs/app2_confirm_v2/app2_confirm.json`, `7.071 GPU-h`, `seeds = 6–17` = `12` fresh chips / `48/48` usable organoids, `0` runaways, specified in advance at local commit `c1b174a`):** **`2A_primary_and_stdp` PASS on `12/12` chips** under two-sided paired tests. `live_plastic` online novelty `on_auc_a7 = 0.6367` (`30 s` post `0.6514`, `tpr15 = 32.7%`, live Asimov 1 MuJoCo push survival `6.88 s`) beat **`frozen` (`0.4924`, `p_2s < 1e-6`, `12/12`)**, **`dead` CNQX+APV (`0.5079`, `p_2s = 9e-6`, `12/12`)**, AND **`stdp_off` (`stdp_scale = 0.0`, `24/24` bit-exact zero excitatory change, `0.5168`, `p_2s = 1e-6`, `12/12`)** — decomposing novelty detection into **`83%` reversed E→E STDP (`+0.1199`) + `17%` `InhibitoryScaling` (`+0.0244` vs `frozen`, `p_2s = 0.011`)**. (Replicates pilot `V-app2-ssa-push` `on_auc_a7 = 0.6468` on `s0–5`.)
- **Confirmatory Study 2 — Secondary (`V-app1-confirm`, `outputs/app1_confirm_v2/app1_confirm.json`, `12.996 GPU-h` new, same `seeds = 6–17` = `12` fresh chips / `48/48` usable organoids, `0` runaways, specified in advance at local commit `c1b174a`):** **`1A_confirmed` PASS** under two-sided paired tests. Oracle-free fall-contingent `coached` live Asimov 1 full-20 s standing (`60.28%`, `B0 = 68.3%`, unannounced `B1` reversal `= 52.2%`, `14.21 s`; `15.5×` uncorrected `3.89%`) beat **`frozen` (`51.94%`, `p_2s = 0.0148`, `9/12`; `+1.69 s p_2s = 0.0029`)**, **`random` (`47.78%`, `p_2s = 0.00036`, `11/12`; `+2.23 s p_2s = 8.4e-5`)**, and **`none` (`50.28%`, `p_2s = 0.00049`, `11/12`; `+1.70 s p_2s = 0.00039`)**, and **`60 s` frozen washout retention (`ret_full = 59.38%`, `ret_z = +0.1445 [12/12+]`)** also beat all 3 controls two-sided (`ret_full p_2s = 0.0040–0.0295`, `ret_z p_2s = 8.8e-5–0.0018`). (Biological mechanism demonstration; classical switching solves this 2-fix task at `~97%`. Replicates pilot `V-app1-asimov-adapt` `63.89%` on `s0–5`.)
- **Cautionary v2.0 benchmarks (`V-app4a-cartpole-v2`, `V-app4b-vestibular-v2`):** **App #4A** cured v1's Robbins Cart-Pole meltdown (`0` runaways over `6.3` sim-h, `rate_vs_off = 0.930`, `75–100%` proficiency) yet `frozen` (`16.69 s`) beat plastic arms (`14.87–16.00 s`) because reversed STDP gently habituates a continuous C1 reflex; **App #4B** showed a FinalSpark `4 × 8 = 32` chip fails the 50 Hz vestibular relay (`0/40`, `R² = 0.152`; v1 `A1b` read `256` electrodes vs v2's `32`), while `dead` CNQX+APV is deaf (`0.24 Hz`, `R² = -0.004`) and `rev_mir_05` stays runaway-free across 40 continuous 50 Hz episodes.
- **Visuals & interactive demos:** [view_v2.py](scripts/view_v2.py) runs cached (~5–7 s startup) real-time 3D MuJoCo viewing with embedded 4-organoid MEA/raster/readout HUD and side-by-side MP4 rendering; `scripts/film/` renders the narrated explainer film (`outputs/film/story.mp4`, verified against stored JSONs by `scripts/film/numbers_check.py`).

The historical 26 November 2026 baseline and full track-by-track log follow below.

## Status and findings (26 November 2026)

Built: everything in the layout above, with 130 passing tests. Teacher parity with cyclotron is exact.

**Baselines** (`scripts/baselines.py`, 5 seeds, 20 s, 1-step latency):

| Task | Teacher | Zero action |
| --- | --- | --- |
| `stand` | 20 s, 5/5 | 20 s, 5/5 |
| `stand_push` | 20 s, 5/5 | 4.6 s, 0/5 |
| `walk` | 6.1 m | 0 m |

### Result: the culture keeps Asimov 1 standing under pushes, as its only sensory path

Six independent organoids (wells; 20k neurons and 256 electrodes each) receive the robot's 52 sensory signals as
stimulation. A trained decoder reads their spikes, plus its own last command (efference copy), and drives all 23
joints. `stand_push`, fresh push seeds (`outputs/report.md`):

| Controller | Survived | Full 20 s |
| --- | --- | --- |
| Teacher (ceiling; stored runs on other seeds: `outputs/blind_teacher/results.json`) | 20.0 s | 40/40 |
| **Culture + MLP decoder + efference copy** | **18.5 s** | **17/20** |
| Same decoder, no culture (the encoded signals fed in directly) | 17.5 s | 15/20 |
| Culture with no sensory stimulation | 1.6 s | 0/10 |
| Culture without recurrent synapses (decoder not retrained) | 14.5 s | 6/10 |
| Zero action (floor) | 4.3 s | 0/10 |

What this says:

1. **The dish is necessary as a channel.** Silence it and the robot falls faster than standing still.
2. **The dish computes nothing extra.** No culture does as well as the culture. The decoder does the computing; the
   culture carries the state (decodable at R² ≈ 0.7). This is a biological sensory interface with a BCI-style
   decoder, not reservoir computing.
3. **The dead-culture drop is not evidence of computation.** The decoder was trained on the living culture's responses;
   a fair test retrains it on the dead one.

What it took (each step was necessary):

- **Labels.** The teacher pins the shoulder-roll joints far past their limits (actions of −15 and +10), which
  dominated the fits and R². Labels are clipped to the joint range and standardised per joint.
- **Encoding.** One stimulation channel per z-scored observation dimension (`identity`), sigmoid gain 0.5. The
  command (constant) and the last action (the decoder knows it) are not stimulated. PCA whitening, the old default,
  inflates near-constant directions and broke even an ideal reservoir; gain 1.5 saturated on pushes.
- **Culture.** Strong distributed stimulation keeps it input-driven rather than bursting. Stimulation reach is 120 µm
  (axonal activation; the preset is 60). Wells average independent noise (decodable R² 0.38 → 0.58 from 1 → 6
  wells), each well getting a different random mix of the inputs.
- **Decoder.** The efference copy matters most: the teacher tolerates state noise of 0.5–0.7 × its spread when its
  last action is exact, and only ~0.2 × otherwise. An MLP (2 × 256); push recoveries weighted × 5; 16 DAgger rounds;
  the final decoder averages the last 4.
- **Speed.** Synaptic delivery as one sparse matrix–vector product per substep on the GPU, one host sync per control
  step, ridge on the GPU: 4 wells went from 182 to 26 ms per step.

### Negative results

- **A linear readout of the culture cannot do it.** The part of the action not explained by the last action needs
  nonlinear features of the state: R² 0.64 with random nonlinear features of the observation, 0.25 linear, 0.21–0.23
  from the culture, 0.17 even reading every neuron of a well. More wells, filters, bins and encodings did not close it.
- **Standing still cannot pass `stand_push`.** Zero action falls from a single 160 N push in every direction. Linear
  balance controllers found by random search (`train_expert.py`) or written by hand (`program_expert.py`) plateau at
  ~5 s. Recovery needs steps.
- **Recorded recovery steps don't work open loop** (`reflex_oracle.py`), even when an oracle picks the right one:
  4.7 s. A closed-loop recovery triggered within 200 ms of each push survives 20/20, so a 1-bit trigger suffices if
  the recovery itself sees the state.
- **Few synergies are not enough.** The teacher's leg actions projected onto their top 3–8 principal components fall.
- **Earlier reservoir runs** (single culture, ridge readout, PCA encoding) fell before the first push; DAgger data from
  falls made validation R² negative. **DishBrain sessions** run end to end, but plain STDP runs away (mean excitatory
  weight 2.2 → 3.8 in 2 simulated minutes); synaptic scaling is needed first.

**Phase 1.1, the blind-teacher sweep** (`scripts/blind_teacher.py`, 40 seeds). Remove the teacher's IMU and it falls
in 1.0 s (zero action: 4.8 s). It tolerates IMU noise up to 1.0 × spread, 60 ms of added delay, 10 Hz updates and 8 levels,
each alone. Combined, the spec for a vestibular dish is ≤ 40 ms, ≥ 25 Hz and error ≤ 0.5 × spread (39/40). Gate G1 passes.
DAgger students retrained without the IMU fall within 2.3 s (0/40), even with memory of past joint states. With it, the
same recipe gets 40/40, and IMU plus joint positions alone 35/40 (`scripts/no_imu_student.py`). The vestibular channel
is necessary.
The table is in [docs/next-steps.md](docs/next-steps.md#11-blind-teacher-sweep).

**Phase 3.1, the vestibular probe** (`scripts/vestibular_probe.py`). Only the 6 IMU values are stimulated, open loop.
One well with 12 electrodes (CL1-sized) carries them with errors of 0.53–0.80 × spread and shrinks them to ~63%. Six
wells with 32 electrodes each: 0.27–0.58 × spread. As dish models in closed loop, 1 × 32, 6 × 12 and 6 × 32 keep the
unchanged teacher up in 58–60/60 runs; 1 × 12 in 20/60.

**Phase 2, weight-space programming** (`wsp/controller/`). Scaling the teacher's first-layer IMU weights by 1/gain
brings the CL1-sized channel to 58/60 (validation) and 40/40 (hidden test; unchanged teacher 16/40). These are
statistical channel models; the closed loop with the culture itself is Phase 3.3.

**Phase 3.3, the culture in the loop** (track A1, `scripts/closed_loop_vestibular.py`, 40 fresh seeds per arm). The
simulated culture now carries the IMU inside the robot's loop, with its decoder and weight edit fixed beforehand.
On a CL1-sized well (12 stimulation electrodes) the gate (≥ 34/40) is not reached. The planned 1/gain edit gives
0/40, because the robot stands leaning 3.6° forward and the decoder's offset becomes a false lean. An edit that
also removes the offset gives 23/40. The other 17 fall after pushes from the front: the relay misreads the pitch rate
during the recovery, and the forward lean grows past the encoder's input limit (`closed_loop_falls.py`). A well with
32 electrodes reaches 40/40. Silencing the dish is fatal (0/40), and a dead culture does as well or better
(1 × 12: 32/40), so the dish is a necessary relay that computes nothing.

**Sessions and drift** (track A2, `scripts/closed_loop_sessions.py`, 1 × 32). A new dish breaks the old decoder
completely (0/40), and one 60 s open-loop calibration plus one weight edit brings it back to 36/40. Aging the
culture by up to 7 days doesn't break the old decoder (36–39/40), so the gate (recalibration ≥ 34/40 in every
session) was tested only on the new dish. It fails by one episode at day 3 (33/40). The 60 s decoder is noisier than
the one fitted on 5 minutes (36/40 even at day 0), so the calibration's length is the weak point, not the aging.
A2c (25 November) keeps the old decoder and refits only its edit (gain and offset per IMU channel) from the session's
replay: from 60 s it holds 37–40/40 in every session, the new dish 37/40, against 30–36/40 for the recalibrated
decoder on the same seeds. 30 s is as good; 10 s leaves two new-dish gains loose (36/40). A session therefore needs
two numbers per channel, not a new decoder (shown on one new dish).
A2d (26 November) asks whether that holds when the culture changes as much as real organoids do. FinalSpark's
whole-life recordings (`scripts/day_drift.py`) change far more from day to day than our `aging.py`: each electrode's
evoked response by ×1.13 in a day and ×1.6 in a week (`aging.py`: ×1.04 and ×1.16), and organoids' spontaneous rates
fall ×2.9 in a week where the model's rise. With a shift of every neuron's excitability calibrated to the real evoked
change (1, 3 and 7 days, up and down, plus a stress dose), the 60 s edit still holds 35–40/40 in every session.
Without it, the old decoder breaks only where the culture became more excitable (day 7: 19/40).
Public data for track B (`scripts/public_data_targets.py`): 81 recordings of 29 dense cortical cultures from
Wagenaar et al. 2006, and the cart-pole organoids' Zenodo record, give the ranges the model must match. The
organoids' game logs also give the rate half of a real drift test (`scripts/real_drift.py`): under the input pulses
alone, real rates don't climb. Whether real pathways stay put can't be read from them. FinalSpark's whole-life
exports (received 26 November; data: FinalSpark, confidential, see Setup) add organoids with spike times
and every stimulation, but they can't answer it either (`scripts/real_pathways.py`): no stimulation repeats in a
usable way. Two logged sessions never reached the array at all, so every use checks for the stimulation artifact.

**Route finding** ([docs/route-to-computation.md](docs/route-to-computation.md)). Phase 4 tested in simulation and
the routes ranked against real hardware. No stimulation regime makes the dish compute. It keeps less of the recent IMU
than its own stimulation pattern and detects pushes worse than a filter (AUC ≤ 0.75 vs 0.86). Slow NMDA excitation
doesn't change that, and neither does a stronger readout: CEBRA finds less in the dish than a linear one
(`cebra_probe.py`). There is a job for a dish: weak knees and a 20 kg payload each need their own fix (0/20 → 19/20),
and each fix is fatal for the other change. But our model culture can't be coached to choose (chance), because every
probe sets off the same network burst. The flaw is the model's plasticity: under repeated stimulation it runs away
(the cart-pole organoid protocol, replicated step by step, can't be tested on it), and one time-boxed fix with
inhibitory plasticity brought rates near rest but didn't keep the inputs' pathways apart. An outside model, bl1
(github.com/m9h/bl1, run as shipped and with two of its five bugs fixed, 5 cultures), fails the same drift test:
its per-neuron synaptic scaling holds rates on its own, but with STDP on, pathways move within minutes
(`bl1_drift.py`). The same scaling in our model (`SynapticScaling`, track B1) holds rates at rest on its own, but
with our STDP on it doesn't stop the runaway (6–10× rest at bl1's rate). With weight-dependent STDP and ten times
bl1's rate it brings rates to the edge of the band (1.3–1.5×), yet one input still takes over both outputs in every
culture. Ranked routes: coached adaptation first (fits every platform, cart-pole precedent; a real dish decides),
push detection tested open loop alongside it, the inner-ear relay as hardware testbed.

**Next** (26 November 2026). We have no real culture and no physical robot for now, so the work runs in two
simulated tracks ([Order of work without a dish](docs/route-to-computation.md#order-of-work-without-a-dish)).
Track A puts the simulated culture in the robot's loop (Phase 3.3 of [docs/next-steps.md](docs/next-steps.md));
its steps A1, A2, A2c and A2d have run (above).
Track B tried to make the culture model good enough to ask learning questions of, behind gates fixed in advance.
It closed after its first step, a rate controller (B1): rates can be brought to the edge of the band, pathways
can't, so learning questions wait for a dish. On 25 November a code review of track B's scripts found 13 bugs; all
are fixed with tests, every affected run was repeated, and no verdict changed.
Real-dish and real-robot steps are parked. Ideas behind it: [docs/organoid-control-ideas.md](docs/organoid-control-ideas.md).
Four recent papers suggest a cheaper session recalibration for track A2 (keep the decoder, refit only the edit) and
a test of why track B's pathways mix. The notes are in [docs/literature-notes.md](docs/literature-notes.md). The
simulated steps they lead to, in order: A2c (refit only the edit; passed), a takeover rerun with a weight dump, and
a realism scorecard of the model ([Order](docs/route-to-computation.md#order)). The scorecard (`scripts/realism_scorecard.py`)
puts the model in range on 3 of 6 measures against 29 Wagenaar cultures: rates, burst duration and the share of
spikes in bursts are realistic, but bursts come ten times too often (45 per minute against 4.2), too regularly
(interval CV 0.32 against 0.87), and a pulse sets off one three times too often (20% against 6.5%; that measure doesn't subtract chance, and at
the model's burst rate a 200 ms window holds a burst onset 12–14% of the time by chance, so much of the 20% may be
spontaneous: not tested). The takeover rerun
confirmed why one input takes over: links pointing away from the winning input strengthen and those pointing back
weaken, centred exactly on that input in all three cultures, so its pulses come to set off activity over the whole
array while the other input's stay local (`scripts/takeover_rerun.py`). Track B was reopened for one round, many weak
synapses: the same total input per neuron spread over 1.9, 4 or 10 times as many synapses (`scripts/weak_synapses.py`).
It failed on 26 November, because the model goes silent: there was not one network burst in 10 minutes in 15 of 15
cultures, and the electrode rate fell to 0.54-0.56 Hz (real: 0.7-10.3). Track B is closed for good.
Track F (26 November) asks its question again on a model shaped like FinalSpark's organoids (4 organoids with 8
electrodes each). It fits many parameters and combinations of brakes together, against targets for how real
connections change taken from the literature
([Track F](docs/route-to-computation.md#track-f-a-finalspark-shaped-model-whose-connections-change-like-real-ones)).
Its fit (F3) passed on 28 November: with plasticity off, the fitted model has 4 of 5 spontaneous measures in the range
of FinalSpark's fs369 organoids in 4 of 5 runs, and its pulses reach other electrodes (11% of pairs respond; real
20–30%, the old model 0). Its bursts are still too short (335 ms, real 874), and FinalSpark's quieter fs437 organoids are 0 of 5.
A guided refit (F3b) improved the score from 0.144 to 0.044 but failed its own gate on 30 November: two separate
input–output pairs exist in 5 of 8 organoids, where 6 were needed. Its bursts are 389 ms. F4, the learning test, did
not start (30 November): with plasticity off, no organoid kept its wires apart or stayed within 1.5× rest, in any
of three models. Its calm test counts spikes in the first 14 ms after a pulse, which real recordings cannot show.
The cause is structure: real organoids are split into local groups, the model was one network. A pre-test of 16 changes
(1 December) found that splitting it into unconnected groups gives groups in 8 of 8 organoids, but no change passed all
four readings (the 4–6 of 8 organoids with separate wires partly used replies leaking into a neighbour group): with a normal pulse reach replies still leak to other
groups, and with a smaller reach the replies to pulses 200 ms apart are too weak. A second pre-test of six settings
in between (links of 1% and 2% between groups, medium pulses) also found none: even a 1% link joins the groups into one
network again. Two checks followed (1–2 December). Replies to pulses 1 s apart are too weak because they come too early: the
group fires three times harder in the first 14 ms, then inhibition and adaptation silence it (`scripts/reply_fade.py`).
A gap of 50–150 µm between groups (`group_gap_um`) does not stop the leak (other-group replies at 200 ms 0.48–0.71, real
0.04–0.10), since the pulse's reach still drives hundreds of neurons of a neighbouring group weakly. A smaller reach with
weaker inhibition (2 December) trades one fault for the other: reach 70 µm with 0.85× inhibition passes all four readings
but still leaks (0.27–0.46), and reaches of 50–60 µm stop the leak but make replies to pulses 200 ms apart unreliable.
A pulse that fires axons, as short pulses do in real tissue (`stim_mode="axon"`, 2 December), stops the leak (other-group
replies 0.01 or less) but the pulsed group hardly answers (0.04–0.35 at 200 ms, real 1.4–1.9), and the more neurons a pulse
fires the weaker the reply. Replies per pulse (`--trace`) show why: a fresh axon pulse sets off the group strongly, but
the same neurons fire at every pulse and their synapses stay spent for seconds (release 0.53, recovery 2.8 s, fitted with
the old pulse), so from the third pulse 0.2 s apart the group is silent; real organoids answer 6 or more pulses in a row
on one electrode without fading. With synapse recovery of 0.3 s instead of the fitted 2.8 s (`--recovery`, 2 December) the
axon pulse's replies hold over repeated pulses, 8 of 8 organoids keep wires inside one group and all 5 spontaneous measures
are in range, but replies are about twice the real ones and 3 of 64 electrodes on group borders leak into the next group
(other-group 0.31 at 200 ms). A smaller reach (`--reach`, 2 December) stops that leak at 200 ms: at 12 µm the model meets the
pre-registered rule for groups (other-group 0.16 at 200 ms and 0.17 at 1 s, same-group 5.1, wires kept in 8 of 8 organoids,
all inside one group), but replies do not fall toward real strength (2.9–5.1 at 200 ms, 4.5–8.2 at 1 s for 8–12 µm), since
a smaller pulse only sets the group's burst off later, into the counted window. The 12 µm setting held on fresh seeds
(3 December). Weaker excitatory links (`--excitation`, 3 December) show the trade-off: at 0.8× the pulse sets off a short
local reply of real size (1.31 at 200 ms, 1.21 at 1 s; other-group 0.04–0.06, as real), but no organoid bursts on its own any
more, so its quiet phase no longer looks real and shows no groups; at 0.6× replies are too weak. One setting moves both
together. A finer sweep (`--excitation-fine`, 0.85–0.95×) found no strength with both: replies are of real size up to
0.85× (2.06 at 200 ms, 1.72 at 1 s), but organoids burst on their own again only at 0.95×, and rarely, where replies are
already twice real; a pulse sets a group off at a lower excitation than chance does. Something besides excitation has to
change, which is a search over several settings. A second look at stored data before that refit (3 December) found that
the model was stimulated differently from the real organoids: the real session gives each electrode short runs with
random gaps of 200-1,200 ms, so a real "200 ms" reply is mostly a run's 2nd or 3rd pulse, while the model got 38 pulses in
a row and its reply builds up to about twice by the 6th. Reweighted to the real mix, 0.9x would be about real strength.
The refit (`refit_grouped.py`, step 4) and a 12-run pre-test therefore replay the real session's own sequence (its first
blocks per electrode at 400, 200 and 800 pC, with its gaps) and read replies as the real ones are read; eleven settings
are searched, the NMDA decay time among them; a pause after 24 of 48 GPU-hours for a review. The pre-test (3 December)
answered no in all six arms. Under the real sequence the 200 ms reply is of real size at full excitation, with bursts in
all 8 organoids, but a pulse after a long gap sets the whole group off: replies after 0.7-1.5 s are 2-4.5 times real and
4.6-18 times the 200 ms reply (real: about equal), and pulses start 8-33% extra bursts (real 2.5-5%). The recorder ties
this to the synapses' 0.3 s recovery, which the refit keeps fixed. Real groups also answer more after a rest, but
over seconds and partly (1.25-2.06 times after 5 s, flat before 1.5 s), where the model's recover fully within 0.3-0.7 s.
A second pre-test (`--pretest 2`, 3 December) tried a slow, shallow synapse store (recovery 3 s, release 0.05-0.1, no
facilitation), a region never tried and outside the refit's ranges. No arm answered yes or came close on the rest
reading. The early jump went (replies after 0.3-0.7 s equal those after 0-0.3 s, as in real organoids), but replies
still climb from 0.7 s and are 5-23 times larger after 5 s, while the synapse store refills by at most 1.7 times: a
rested group sets itself off as a whole. Every setting in either pre-test does this, bursting or not (4.8-23
times after 5 s; real 1.25-2.06). Refit not started; by the rule written before the run, none is proposed on this basis. A desk check and a
search of the model for something that would cap a rested group's reply (3 December, no runs) ruled out adaptation
and found no untried setting; no run is proposed. Track F is paused (the user's decision of 3 December). A method
review (4 December, no runs) found the evoked targets thin (2 organoids, one session), the excitation trade-off read on
38-pulse trains that overstate replies, and the model's electrode unlike FinalSpark's detector, which records about half
the spikes that come within 3 ms of the last.
Track V (9–16 December, [Track V](docs/route-to-computation.md#track-v-the-biophysical-twin-v2)) builds the conductance-based
v2 twin (`OrganoidV2` + `fs8_v2`) beside untouched v1 against an expanded 19-row card (`twin_card.py`). Adding opt-in
Mg²⁺/GABA-B IB plateau gating (`3e0ad59`) and terminal-free MEA axon recruitment (`49df656`, `axon_term_um=40`, fixing a
single-soma terminal convergence artifact in `_axon_dist`) **unlocked Stage 2 in pre-registered dual-seed Stage 1.9**
(`V-stage1.9`, `outputs/stage19_v2/stage19.json`, `3.693 GPU-h`, byte-exact under `--score-only`): both fixed arms
(`m1_r155`, `m2_r152`) cleared `core_ok=True` and `reply_ok=True` with `0` unread across `seed=0`, unseen `seed=1` (zero
retuning), and pooled 8 organoids (`m1_r155`: record `14/19` on `seed=0` with `6/6` invariants and `wires=1.00`, `12/19` on
`seed=1`, `13/19` pooled with `wires=0.75`, `small=0.040`, `large=0.242`, `trend=+0.197`, `single=0.131<=0.15`, `e014=0.110`,
`local_share=0.813`, `burst_ms=841`, `rest_ratio=2.185`; `m2_r152`: `12/19` s0, `13/19` s1 with `6/6`, `wires=0.625`) AND
passed 10-minute active fused plasticity with real E→E turnover and bounded inhibition under pre-registered `w_ie`-scaled
`istdp_eta=0.0025` (`mult_istdp_g`: **`9/9 = 100%`** across both arms & seeds, `ee_gt10=16.0–16.2%`, `ie_ratio=1.115–1.118`,
`ie_p99<=6.22×`, `ie_cap<=0.11%`, `0` runaways, `0` takeovers; `rev_istdp_g`: `4/5 = 80%` on `m1_r155`, `ee_gt10=9.9%`,
`ie_ratio=1.079`). Open items carried into Stage 2: unchanged `istdp_eta=0.01` rules over-brake `w_ie=7.0` (`1/5` `keep_ok`,
`0` runaways/takeovers), replay reply size remains `3–5×` below real (`0.19–0.20 / 0.35–0.38` vs `1.03–2.90`), `burst_hz`
(`28.5–28.8 < 33.9`) and `rise_ms` (`10–12.5 < 17.5`) remain just below band floors, and the first 60-minute Tier 1
endurance + le Feber `T1` run on `m1_r155` (`V-tier1`, `outputs/tier1_v2/tier1.json`, `9.216 GPU-h`, byte-exact under
`--score-only`, `6/8` eligible) confirmed `0/12` runaways, `12/12` separate (`cross <= 0.078`), `72/72` calm 10-min
blocks (`0.85–1.28×`), and true I→E plateauing (`rev_istdp_g` `5/5` `weights_ok=True`, `ee_gt10=26.7%`, `ie_ratio=1.190`,
quiet bursts preserved `3.90 -> 3.75/min`), while failing `kept >= 0.5× off` (`2/6`) and `T1` due to local wire depression
under continuous `1 Hz` stimulation (`rev`: causal depression to `42–79%` with `12/12` wires alive `>= 0.178` and `3/4`
`t1_full_persist` checks passing; `mult`: uncapped `30 nS` Vogels iSTDP `ie_p99=12.75×` choking 3 individual wires to
`0.022–0.144`). In Tier 2 directed learning (`V-tier2`, `outputs/tier2_v2/tier2.json`, `5.898 GPU-h`, `78/78` jobs, `0`
runaways, byte-exact under `--score-only`), all three strict gates failed (`ssa/pair/cl = []`) while proving pathway-specific
depression (`rev` 2B `-0.31 to -0.43`, `p=0.010`), organoid-wide online SSA (`rev` 2A `+0.185` vs `+0.074`, `p=0.017`),
Hebbian spike-timing separation (`mult` 2B `+0.196` in `6/8`, `p=0.070`) cancelled by symmetric `20 ms` Vogels iSTDP
(`ltp=-0.229` vs `unpaired=+0.069`), and mild online error-driven shift under `rev shahaf` (`0.550` vs `none 0.490`,
`p=0.0085`, washing out on `30 s` retention; `coached` `0.465–0.485`; `dishbrain` scalar feedback at chance `0.495–0.508`).
Replacing spike-pair Vogels iSTDP with opt-in slow rate-based `InhibitoryScaling` (`V-tier2-inh-scale`,
`outputs/tier2b_is_v2/tier2b_is.json`, `4.724 GPU-h`, byte-exact under `--score-only`) eliminated all wire choking (`18/18`
`keep_ok` & `sep_ok`, `0` runaways), flipped 2B `mult_is1` `ltp_pair` by `+1.01` spikes/probe (`-0.229 → +0.781`, `p=0.053`
vs `off`, `ie_p99=1.21×`), and produced the repo's **first `8/8` persistent `30 s` frozen synaptic reversal memory** under
`mult_is3 coached` (`ret_score_shift=+2.606` spikes across `8/8` organoids, `p=0.024` vs `frozen`; `30 s` frozen retention
`0.5875` vs `frozen 0.475` [`p=0.015`] and `random 0.494` [`p=0.058`]; online stayed `0.508` because `2.4 s` trial recovery
was `7×` shorter than `16 s` IB-sAHP fatigue, and 10-min `rate_ratio` drifted `1.56–2.61×` due to `FLOOR_HZ=0.10` disinhibiting
quiet neurons and `w_max_inh=14.0` amputating `-8.6%` of log-normal baseline I→E). Fixing both via per-synapse relative
`InhibitoryScaling` bounds (`min_scale=1.0, max_scale=2.5, w_max_inh=30.0, eta=5e-6`), unfloored rest targets, and `16 s`
post-coaching recovery (`V-tier2-is-fix`, `outputs/tier2c_fix_v2/tier2c_fix.json`, `3.438 GPU-h`, byte-exact under
`--score-only`) **passed 10-min stability at `100%` on both arms** (`m03_is5` & `m05_is5`: `6/6` each across seeds `0` & `1`,
`rate_ratio = 0.99–1.27×`, zero wire choking, `m05_is5` `ee_gt10=18.9%` strengthening `5/6` wires) and cured `frozen_coached`
fatigue (`+0.019`) and `none` drift (`med|ret|=0.575`), while 2C `coached` dropped to chance (`0.492–0.521` / `0.503–0.506`)
because at full baseline inhibition `m1_r155`'s `0.20–0.38` spike/pair replies yielded zero extra E→E remodeling above `22 min`
of spontaneous bursts (`14.8%` vs `none 15.2%`) while `min_scale=1.0` ratcheted coached I→E to `p99=2.49×`. The staged
Stage 2A physics scout (`V-stage2a-scout`, `outputs/stage2a_scout_v2/stage2a_scout.json`, `3.702 GPU-h`, byte-exact under
`--score-only`, `seeds = 2, 3` and standalone TU Munich untouched) bracketed the `16–18/19` sweet spot cleanly from both
sides (strict `go_stage2b = False` while falsifying `soma_p` vs `axon_p`): `a1_contrast` set a new Track V record of
**`15/19` pooled and `16/19` on unseen `seed = 1`** (`6/6` invariants, all `4/4` pulse rows inside with `single=0.037`,
`rate=1.61`, `bm=1.15`, `within=0.393`, `lsh=0.784`, `e014=0.093`, replies `0.35/0.49`), while `a6_axon_strong`
(`inh_reach_scale=0.55, axon_reach=21, matched stp_ee/ie u=0.28, tau_adapt=280`) **overshot replies from above** across both
seeds (`same_fast=1.76*`, `same_slow=3.14 > 2.90`, `other <= 0.08*`, `rest_ratio=1.85*`, `wires=1.00*` in `8/8` organoids,
`burst_hz=37.4*`, `rise_ms=25.0*`, `within=0.46*`, missing only by being ~`15%` too hot on `e014=0.261` and `single=0.194`).
Tight bracket interpolation (`V-stage2a-bis`, `outputs/stage2ab_bracket_v2/stage2ab_bracket.json`, `3.884 GPU-h`, byte-exact
under `--score-only`) delivered the **first official 19-row `twin_card` PASS in the repo** with **`b2_a6_mid`**: **`18/19` on
`seed = 0`** (`twin_card` `pass = True`: `8/9` quiet, `4/4` pulse, `6/6` reply, `0` unread), **`17/19` on unseen `seed = 1`**
(zero retuning), and **`17/19` pooled across 8 organoids** with **all `10/10` evoked pulse + reply rows inside on both seeds**
(`single=0.044*`, `e014=0.196`, `same_fast=1.041*`, `same_slow=1.491*`, `other <= 0.033*`, `rest_ratio=1.677*` [real `1.652`],
`wires=1.000*` [`8/8` organoids!], `burst_hz=35.7*`, `rise_ms=33.8*`, `within=0.413*`), missing our strict `go_next` gate
solely on `local_share=0.654` (and pooled `join_ms=472`) due to `1,883 ms` bursts over `bridge=0.004` + low `tonic_spread=0.16`.
Stage 2B polish + plasticity gate (`V-stage2b-polish`, `outputs/stage2b_polish_v2/stage2b_polish.json`, `3.391 GPU-h`,
byte-exact under `--score-only`, `seeds = 2, 3` & TU Munich untouched) showed shorter `ib_tau_dur_ms=500` + `bridge=0.0022`
fixed `local_share` (`0.83*`), `burst_ms` (`965*`), `join_ms` (`384*`), and `burst_hz` (`40.7*`), while raising `tonic_exc` /
`tonic_spread` regressed `rate_hz` / `within` / `wires` (so `b2_a6_mid`'s calm `0.372 / 0.16` tonic must stay untouched),
and Part 2 proved non-ratcheting `InhibitoryScaling` (`min_scale=0.88`, `eta=2–3e-6`) tamed `8/8` organoids below `off` with
`16/16` live wires, `0` takeovers, decelerating `ie_trace` (`late_die=0.041`), and `14×` stronger E→E plasticity on `10 ms`
`ltp_pair` vs `unpaired` (`8.4%` vs `0.6%`), while revealing `eta=2e-6` still brakes 3-min `1 Hz` pairing readout too fast.
Next: keep `b2_a6_mid`'s calm `tonic_exc/spread` unchanged (`ib_tau_dur_ms` + `bridge` only) or freeze `b2_a6_mid` for the
unseen `seeds = 2, 3` + standalone TU Munich hold-out stamp, and pair Step 3 with slower homeostatic `eta ~ 3–5e-7`.
Stage 2B-bis Option A (`V-stage2b-opt-a`, `outputs/stage2b2_v2/stage2b2.json`, `3.192 GPU-h`, byte-exact under `--score-only`,
`seeds = 2, 3` & standalone TU Munich still untouched) achieved the **first official dual-seed (`n = 8` organoids) timing-specific
Hebbian LTP PASS in the repo** on calm `b2_a6_mid` + `is_s3` (`eta = 3e-7, min_scale = 0.88, stdp_scale = 0.05`): **`8/8 = 100%`
positive organoids** (`ltp_mean = +0.892` vs `off = +0.008`, `p = 0.0011`; vs `unpaired = +0.304`, `+0.588`, `p = 0.0101`;
all-7 `+1.221`, `p = 0.0039`; `4.8×` E→E specificity `4.90%` vs `1.03%`, `ee_ratio = 1.000`, `ie_ratio = 1.006`, `p99 = 1.10×`).
Part 1 zero-tonic polish confirmed `z2_dur550_b25_r195` (`17/19` pooled, `10/10` evoked on both seeds, `same_fast = 1.11*`,
`wires = 1.00*`, `single = 0.062*`, `local_share = 0.693`, `join_ms = 642` from weaker `bridge = 0.0025`) leaves `b2_a6_mid`
(`18/19 s0 CARD_PASS`) as the top overall twin, while Part 2A `0.5 Hz` stability showed `is_s3`/`is_s5` held rates at
`0.91–1.11×` of `off` with `16/16` live wires and ultra-flat `ie_ratio = 1.012–1.020` (`late_die = 0.004–0.006`) while
exposing that `800 pC` 10-ms doublets still push even plasticity-off `rate_ratio` to `1.60–2.43×` (and potentiate `2/16`
already-hot doublet wires). Next: freeze `b2_a6_mid` for the one-shot Stage 2C hold-out stamp (`seeds = 2, 3` + standalone
TU Munich), then run Step 3 (60-min single-pulse `0.25–0.5 Hz` Tier 1 + full Tier 2 including `2C` coaching on `b2_a6_mid` + `is_s3`).
Stage 2C unseen hold-out + relative stability (`V-stage2c-holdout`, `outputs/stage2c_holdout_v2/stage2c_holdout.json`,
`1.984 GPU-h`, byte-exact under `--score-only`, zero retuning on frozen `b2_a6_mid`) **PASSED `stage2c_pass = True`**:
standalone TU Munich (`44` independent FinalSpark organoids) hit **`5/5` (`100%`) gated and `9/9` (`100%`) ALL targets
inside `p5–p95`** (`5/9` inside tight `IQR`, incl. `ibi_s = 12.58` vs `11.90 s`), unseen `seeds = 2, 3` cleared **`16/19`
pooled** (`seed 2` `17/19` with all `10/10` evoked rows, `seed 3` `15/19`, `0` unread, `wires = 0.875*` [`15/16 = 94%` across
seeds `0–3`], `single = 0.050*`, `e014 = 0.180`, `rest_ratio = 1.704*`, `burst_hz = 38.0*`), AND `doublet_025hz` (`2 × 400 pC`
@ le Feber's `0.25 Hz`) + `is_s3` (`eta = 3e-7`) **passed `8/8 = 100%` relative stability** (`rate_vs_off = [0.922, 1.043]`,
`16/16` separated & alive with zero hot-wire creep `wire_gain = [0.892, 1.769] <= 2.0`, `ee_gt10 = 7.02%`, `ie_ratio = 1.0086`,
`max_late_die_3m = 0.0023`), **unlocking Step 3** (final 60-min `0.25 Hz` Tier 1 endurance / le Feber + full Tier 2 including
`2C` closed-loop reversal coaching on `b2_a6_mid` + `is_s3`).
Step 3A Tier 2 directed learning on frozen `b2_a6_mid` + `is_s3` (`V-tier2-b2`, `outputs/tier2_b2_v2/tier2_b2.json`,
`3.398 GPU-h`, `0` runaways, byte-exact under `--score-only`) failed all three strict gates (`ssa/pair/cl = False`) from
one unified mechanism: pure Hebbian `pair` STDP (`is_s3`) drives strong causal LTP (`2B` `ltp_sep = True` `8/8` `p = 0.0011`,
`timing_diff_all7 = +0.635` `p = 0.0449`; `2C` Block 0 acquired in `7/8` organoids vs `frozen`, `s1 w2` `ret0 = 0.80`;
`2A` persistent repetition facilitation `SI_post = -0.253`, `7/8` facilitated) but lacks active depression to suppress `2A`
standards, prevent recurrent LTP on hot wires during `2B` `ltd_pair` (`dec timing_diff = +0.294`, `6/8`, `p = 0.121`), or
erase a self-potentiating hot wire during `2C` Block 1 reversal (`online = 0.471`, `ret = 0.494`, `7/8 > frozen` on
`ret_score_shift`, while `5 Hz` coaching hit STP/adaptation depression and added only `+2.7%` `ee_gt10` above `none`).
Step 3A-bis Option 1 (`V-tier2-opt1`, `outputs/tier2_opt1_v2/tier2_opt1.json`, `4.357 GPU-h`, `0` runaways, byte-exact
under `--score-only`) on frozen `b2_a6_mid` + integral-balanced reversed STDP **`rev_mir_is3`** (`a_plus = 0.012,
a_minus = 0.010, tau = 20 / 20 ms, reversed = True, mult = False, stdp_scale = 0.05, het_beta = 1e-3, eta = 3e-7`)
delivered the **first official pre-registered Eytan (2003) `2A` SSA PASS in the repo** (`online = +0.133` vs `off -0.014`,
`p = 0.0033`; `30 s` post-washout `+0.087` vs `-0.041`, `p = 0.013`, `6/8` positive; `ee_ratio = 0.997`), the **first
online closed-loop reversal win in `2C`** (`online = 61.7%` [`B0 = 57.5%`, `B1 = 65.8%`], beating `frozen 52.5%`
[`p = 0.012`, `7/8`] and `random 52.1%` [`p = 0.006`, `7/8`], `vs_none p = 0.05045`; `94%` of true synaptic shift
persisted through `60 s` washout: `+0.863` vs `frozen` `7/8`, `+1.388` vs `none` `p = 0.032`, while `60 s` ret acc
`51.6%` was bounded by modest `ee_gt10 = 5.87%`), and `8/8` causal `2B` depression (`-1.102`, `p = 0.016`), while Arm B
`pair_ltd_is3` over-damped `2B` (`+0.192`, `p = 0.27`). Pre-Tier-1 fail-fast gate (`V-tier2-pre3b`,
`outputs/tier2_pre3b_v2/tier2_pre3b.json`, `2.440 GPU-h` new / `2.958` total, `0` runaways, byte-exact under `--score-only`)
tested `rev_mir_05` vs `rev_mir_08` on 10-min `0.25 Hz` stability + `rev_mir_08` on `2C`: `rev_mir_05` passed `8/8 (100%)`
behavioral stability (`rate_vs_off = [0.959, 1.105]`, `16/16` separated & kept `[0.547, 1.381]`, `15/16 >= 0.683×`, min-10
median `0.971×`, hot wire `s1 w2 k0` plateaued at `5.3–6.7` spikes, `ee_ratio = 0.9970`, `ie_ratio = 1.0086`, missing
10-min `stab_pass` only on `ee_gt10 = 3.19% < 5%`), while `rev_mir_08` nicked `0.495×` at min 10 (`7/8`, `ee_gt10 = 5.08%`)
and on `2C` tripled `60 s` frozen synaptic reversal shift (`+1.0125`, beating all 3 controls: `frozen p = 0.034 [7/8]`,
`random p = 0.011 [6/8]`, `none p = 0.021 [7/8]`, `ee_gt10 = 9.05%`) while binary accuracy stayed `55.4%` online / `52.5%`
ret from large fixed-threshold offsets — cleanly selecting **`b2_a6_mid` + `rev_mir_05`** for Step 3B.
Step 3B (`V-tier1-b2`, `outputs/tier1_b2_v2/tier1_b2.json`, `5.802 GPU-h`, `0` runaways, byte-exact under `--score-only`)
delivered the **first full pre-registered 60-minute Tier 1 endurance + le Feber et al. 2010 T1 PASS in the repo**
(`pass = True`, `pass_with_moved = True`): `6/8 (75%)` organoids passed `hour_rel_core`, `hour_rel_f4` (`moved <= 1`),
and `all_blocks_passing` (`48/48` calm 10-min blocks `0.826–1.029× off`, `16/16` separated live wires `1.55–4.10` spikes,
zero hot-wire creep; only 2 `off` mini-bursting wires fell below `0.5×` while staying at `4.10` & `3.70` spikes), `5/5`
`weights_ok` (`ee_gt10 = 6.17%` [`5.8×` `unstim`], saturating; `ee_ratio = 0.9931`, `ie_ratio = 1.0304`, `ie_p99 = 1.25×`,
`ie_cap = 0.0`, late 20-min `|Δie| = 0.0057 << 0.05`, post-hour quiet bursts preserved), and `4/4` `t1_full_persist` PASS
(`frac_ratio = 0.134`, `abs_ratio = 0.741`, `signed_change = -0.052`, `site_ratio = 0.476`; direct `t1_evoked` `3/4` with
stimulus-localized `site_ratio = 4.35`). **Digital Twin v2.0 (`b2_a6_mid` + `rev_mir_05`) is now frozen as DONE.** Downstream applications on
frozen v2.0 (`n = 6` 4-organoid chips `s0–5`, `24/24` quads, `0` runaways): **App #1 (`V-app1-asimov-adapt`,
`outputs/app1_asimov_adapt_v2/app1_asimov_adapt.json`, `7.250 GPU-h` new)** achieved `63.89%` live Asimov 1 MuJoCo
standing (`B0 = 70.0%`, unannounced `B1` reversal `= 57.8%`, `64.17%` unseen `s2–5`; `19×` uncorrected `3.33%`),
significantly beating all 3 controls (`frozen 52.8% p = 0.021`, `random 50.6% p = 0.040`, `none 51.7% p = 0.0024` [`6/6`])
with `+9.03`-pt chip boost (missed strict `65%` bar by `1.1` pts); **App #2 (`V-app2-ssa-push`,
`outputs/app2_ssa_push_v2/app2_ssa_push.json`, `2.134 GPU-h` new)** delivered the repo's first Route 2 Bar #2 win where a
live plastic chip beats BOTH `frozen` AND `dead` (CNQX+APV) controls across `6/6` chips (`on_auc_a7 = 0.6468` [`dec = 0.6547`],
`tpr15 = 38.3%` vs `14.0% / 17.7%`, `p <= 0.00028`; `30 s` post-washout `po_auc_a7 = 0.6671` vs `0.5255 / 0.5000`,
`p <= 0.0054`; `+0.071 / +0.079` chip boost; live MuJoCo push survival `4.17% [6.97 s]` vs `0% [5.59 / 5.72 s]`,
`p = 0.021` full / `p <= 0.016` mean on `6/6` chips; missed strict `on_auc_a7 >= 0.65` bar by `0.0032`); **App #4B (`V-app4b-vestibular-v2`,
`outputs/app4b_vestibular_v2/app4b_vestibular.json`, `0.242 GPU-h` new)** showed Track A's `40/40` 50 Hz vestibular relay
does not transfer to realistic `fs8_v2` (`0/40`, `R^2 = 0.152` at `78–93 Hz` vs `ideal 40/40`), overturned v1's `dead >= live`
artifact (`dead` CNQX+APV is completely deaf at `0.24 Hz`, `R^2 = -0.004`, beaten by live `p < 1e-6`), and proved `rev_mir_05`
stays runaway-free across `40` continuous `50 Hz` episodes (braking `74.5 → 44.2 Hz`, `ie_ratio = 1.116`); and **App #4A
(`V-app4a-cartpole-v2`, `outputs/app4a_cartpole_v2/app4a_cartpole.json`, `4.178 GPU-h` new)** cured v1's Robbins Cart-Pole
meltdown (`0` runaways over `6.3` sim-h, `rate_vs_off = 0.930`, `dec_end_hz = 5.90` vs v1's `30–100 Hz`, `sep 8/16 == off`,
`75–100%` proficiency `p90 = 21.9–23.9 s`, `adaptive` beating `null` `+1.13 s p = 0.0097 [4/4]`) while showing `frozen`
(`16.69 s`) beats plastic arms (`14.87–16.00 s`) because reversed STDP gently habituates a continuous C1 proportional reflex.
**12-chip Confirmatory Study 1 (`V-app2-confirm`, `outputs/app2_confirm_v2/app2_confirm.json`, `7.071 GPU-h`, `seeds = 6–17`
= `48/48` usable organoids, `0` runaways, two-sided)** passed **`2A_primary_and_stdp`** on `12/12` fresh chips:
`live_plastic` `on_auc_a7 = 0.6367` (`po = 0.6514`, `tpr15 = 32.7%`, `reflex_mean_s = 6.88 s`) beat `frozen` (`0.4924`,
`p_2s < 1e-6`), `dead` CNQX+APV (`0.5079`, `p_2s = 9e-6`), AND `stdp_off` (`stdp_scale = 0`, `24/24` bit-exact
`exc_unchanged = True`, `0.5168`, `p_2s = 1e-6`), decomposing the effect into `83%` reversed E→E STDP + `17%` `InhibitoryScaling`.
**12-chip Confirmatory Study 2 (`V-app1-confirm`, `outputs/app1_confirm_v2/app1_confirm.json`, `12.996 GPU-h` new, same
`seeds = 6–17` = `48/48` usable organoids, `0` runaways, two-sided)** passed **`1A_confirmed`**: `coached` live Asimov 1
standing (`60.28%`, `B0 = 68.3%`, `B1 = 52.2%`, `14.21 s`; `15.5×` uncorrected `3.89%`) beat `frozen` (`51.94%`, `p_2s =
0.0148`), `random` (`47.78%`, `p_2s = 0.00036`), and `none` (`50.28%`, `p_2s = 0.00049`), and **`60 s` frozen washout
retention (`ret_full = 59.38%`, `ret_z = +0.1445 [12/12+]`)** also beat all 3 controls two-sided (`ret_full p_2s =
0.0040–0.0295`, `ret_z p_2s = 8.8e-5–0.0018`).

## Limits of the simulation

- A point-neuron network is not an organoid. Neither v1 nor v2 models glia, 3D cortical lamination, structural synapse growth/pruning, neuromodulators, metabolic limits, or biological donor variability beyond the random seed.
- **v1 (`OrganoidCulture`, historical robot-loop runs):** stimulation is direct current into nearby neurons (except opt-in `stim_mode="axon"`), rest fast-forwards weight decay only, DAgger training ran 4 copies with stationary plasticity off on 52 electrodes/well at 200 Hz (above today's CL1/MaxTwo hardware), and v1 was not fitted to a real dish (`0/5` vs FinalSpark organoids).
- **Digital Twin v2.0 (`OrganoidV2` + `fs8_v2`, frozen `b2_a6_mid` + `rev_mir_05`):** calibrated to FinalSpark `fs369` (spontaneous + evoked; `thin-targets`: evoked bands come from 2 organoids in one session) and TU Munich (`44` independent spontaneous organoids; `twin_card.py` pools both in its quiet bands; near-silent `fs437` matches `1/9`), with documented limits: `local_share` sits at `0.60–0.66` (below the `0.741` card floor from `~1.9 s` bursts over `bridge = 0.004`), `2C` binary `60 s` retention accuracy sits at `51.6–52.5%` (fixed-threshold asymmetry on 2 wells despite significant synaptic shift), direct evoked `t1_evoked` shows stimulus-localized depression (`site_ratio = 4.35`), and the confirmatory studies were specified in advance via local commit `c1b174a` (no external public timestamp).
- Findings here are statements about this model. Each one is a hypothesis to test on a real culture, not a prediction.
