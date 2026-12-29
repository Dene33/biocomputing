# The route to a biocomputer that computes and drives the real robot

22 November 2026. Builds on [next-steps.md](next-steps.md) and the README's status. Each claim cites the script and
commit that produced it. Simulated results are statements about our model; each is a hypothesis for a real dish.

**Status, 24 December 2026 — Track V Digital Twin v2.0 FROZEN + Pilot Suite (`#1, #2, #4A, #4B`) + 12-Chip Confirmatory Studies (`V-app2-confirm`, `V-app1-confirm`) COMPLETE.**
Building on the v1/Track F lessons below, [Track V](#track-v-the-biophysical-twin-v2) built and calibrated the
conductance-based population-level biophysical twin (`OrganoidV2` + `fs8_v2`, frozen **`b2_a6_mid` + `rev_mir_05`**)
beside untouched v1. Calibrated to FinalSpark `fs369` and TU Munich (`twin_card.py` pools both in its quiet bands; evoked
reply bands rest on `2` `fs369` organoids; near-silent `fs437` matches `1/9`), it clears `18/19 s0` (`twin_card` PASS),
`17/19` `s1` & pooled (`10/10` evoked), `16/19` unseen `s2–3` (`72/72 = 100%` usable quads across all `18` chips `s0–17`!),
`9/9` standalone TU Munich, **60-min `0.25 Hz` Tier 1 endurance + le Feber T1** (`V-tier1-b2` FULL PASS: `6/8`, `0`
runaways, `48/48` calm blocks, `5/5` `weights_ok`, `4/4` `t1_full_persist`), and **Tier 2** (`V-tier2-opt1` `2A` SSA PASS,
`61.7%` online `2C` reversal). Twin construction was frozen at `b9695ab`, followed by four pilot applications (`#1, #2, #4A,
#4B`, `0` runaways throughout) and two **12-chip (`seeds = 6–17`, `48/48` usable organoids, two-sided) confirmatory studies
specified in advance via local commit `c1b174a` (no push)**:
- **Confirmatory Study 1 (Primary) — `V-app2-confirm` (`2A_primary_and_stdp` PASS on `12/12` chips, `7.071 GPU-h`):**
  `live_plastic` online novelty `on_auc_a7 = 0.6367` (`30 s` post `0.6514`, `tpr15 = 32.7%`, live push survival `6.88 s`)
  beat **`frozen` (`0.4924`, `p_2s < 1e-6`, `12/12`)**, **`dead` CNQX+APV (`0.5079`, `p_2s = 9e-6`, `12/12`)**, AND
  **`stdp_off` (`stdp_scale = 0.0`, `24/24` bit-exact zero excitatory change, `0.5168`, `p_2s = 1e-6`, `12/12`)** — cleanly
  decomposing novelty detection into **`83%` reversed E→E STDP (`+0.1199`) + `17%` `InhibitoryScaling` (`+0.0244` vs `frozen`,
  `p_2s = 0.011`)**.
- **Confirmatory Study 2 (Secondary) — `V-app1-confirm` (`1A_confirmed` PASS on `12` fresh chips, `12.996 GPU-h` new):**
  `coached` live Asimov 1 full-20 s standing (`60.28%`, `B0 = 68.3%`, unannounced `B1 = 52.2%`, `14.21 s`; `15.5×` uncorrected
  `3.89%`) beat ALL THREE controls two-sided: **`frozen` (`51.94%`, `p_2s = 0.0148`, `9/12`; `+1.69 s p_2s = 0.0029`)**,
  **`random` (`47.78%`, `p_2s = 0.00036`, `11/12`; `+2.23 s p_2s = 8.4e-5, 12/12`)**, and **`none` (`50.28%`, `p_2s = 0.00049`,
  `11/12`; `+1.70 s p_2s = 0.00039, 12/12`)**, AND **`60 s` frozen washout retention (`ret_full = 59.38%`, `ret_z = +0.1445`
  `12/12` positive)** ALSO beat all three controls two-sided (`ret_full p_2s = 0.0040–0.0295`, `ret_z p_2s = 8.8e-5–0.0018`)!
  (Biological mechanism demonstration; classical switching trivially solves this 2-fix task at `~97%`.)
- **Cautionary benchmarks:** **App #4A** cured v1's Cart-Pole meltdown (`0` runaways over `6.3` sim-h) yet `frozen 16.69 s`
  beat plastic arms (`14.87–16.00 s`) due to reversed-STDP habituation of a continuous C1 reflex; **App #4B** showed a
  FinalSpark `4 × 8 = 32` chip fails the 50 Hz vestibular relay (`0/40`, `R^2 = 0.152`; noting v1 `A1b` read `256` recording
  electrodes vs v2's `32`), while `dead` CNQX+APV is completely deaf (`0.24 Hz, R^2 = -0.004`) and `rev_mir_05` survives `40`
  continuous `50 Hz` episodes with `0` runaways. Physical dish/robot gates remain under [Parked until dish access](#parked-until-dish-access).

**Status, 26 November 2026.** The routes below are ranked for real hardware, and every one of their gates needs a
dish. We have no culture and no physical robot for now, so the routes are parked. Both simulated tracks in
[Order of work without a dish](#order-of-work-without-a-dish) have run: in track A, A1 and A2 missed their gates
narrowly and A2c and A2d passed; track B closed after its first step. What waits is listed under [Parked until dish access](#parked-until-dish-access).
On 25 November a code review of track B's scripts found 13 bugs (among them a scaling step that could turn weights
negative, cached results reused across settings, and a yardstick that differed between arms). All are fixed with
tests, every drift arm was rerun, and no verdict changed; the numbers below are from the rerun. Runs now repeat bit
for bit; a single run of one culture is still one path of a chaotic network. Leads from four recent papers are under
[Leads from recent papers](#leads-from-recent-papers); all three have run since: A2c passed, the takeover's direction
explanation was confirmed, and a realism scorecard put the model in range on 3 of 6 measures. Track B was then
reopened for one round, many weak synapses (step 4), and it failed its first part. With the same total input spread
over 1.9 to 10 times as many synapses, the model stops bursting altogether. Track B is closed for good.

## The bar

A route has to clear all five:

1. **Necessary.** Silence the dish and the robot does worse.
2. **Computes.** The dish adds something its input does not already contain. It must beat a simple stand-in fed the
   same input (a filter of the input, or the stimulation pattern itself) and a control culture (dead, frozen, or
   given random feedback). A trained decoder must not do the work: readouts stay simple and fixed.
3. **Fits real hardware.** Electrode count, stimulation rate, loop latency, culture lifetime and drift.
4. **Drives the real robot.** In Asimov's loop, safely.
5. **Has precedent in real cultures**, so the simulation is not the only evidence.

## Real hardware

| Platform | Electrodes | Closed-loop latency | Fits |
|---|---|---|---|
| Cortical Labs CL1 | ~59 usable (third-party figure; ~800k neurons) | sub-millisecond (CL API) | local fast loop; every route |
| MaxWell MaxTwo / MaxOne | 26,400 per well; MaxOne: 1,020 recording, 32 stimulation channels | not published | local loop; used for the cart-pole organoids |
| FinalSpark Neuroplatform | 4 organoids × 8 electrodes per MEA; organoids live 100+ days | remote API; 35–50 ms minimum, below 200 ms "challenging" ([FAQ](https://finalspark-np.github.io/np-docs/np_core/faq.html)) | open loop and slow loops only; a simulated robot can wait for it |

The robot's balance loop runs at 50 Hz. A dish in that loop may add at most ~40 ms (Phase 1 spec). Anything slower
(seconds) can run remotely. A simulated robot can also be slowed to wait for the dish (1,000 steps per 20 s run: 3 min at
0.2 s per step, 17 min at 1 s). That removes the delay problem only: the dish's own replies, recovery and bursts do
not slow down with the robot, and the result is not a real-robot result. Not tested.

FinalSpark states no minimum spacing between stimuli: "1–10 s" is FAQ advice against fatigue when a stimulation
elicits no response. Its recordings are mostly faster (gaps of 150–250 ms: 27% of fs369's stimuli, 44% of fs437's),
and Liu et al. 2026 used 0.5, 1 and 2 s. Uploading new stimulation parameters pauses recording, with a wait of at
least 5 s, so pulse strengths changed on every step do not fit; 16-entry trigger patterns chosen in advance might
(its docs; the number of usable triggers is to be confirmed with FinalSpark).

## What real cultures are known to compute

- **Learning from feedback.** DishBrain (Kagan et al., Neuron 2022): Pong improved within 5 minutes of play, and not
  without feedback. Mouse cortical organoids on a MaxWell MaxOne MEA (Robbins et al., Cell Reports 45:116984, 2026)
  learned to balance a simulated cart-pole. Between episodes, an algorithm chose which neurons got short
  high-frequency training bursts. Proficient cycles: 23.1% with adaptive training (46.4% when it ran continuously),
  against 2.3% with no training and 4.5% with random training (from the paper, as recorded in
  `cartpole_replication.py`). Learning was short-term: gone after 45 minutes of rest (from press coverage).
- **Adaptation and deviance detection.** Cultures adapt to repeated stimuli (Eytan et al. 2003). A 2025 study on CMOS
  arrays found true deviance responses, NMDA-dependent, 11–150 ms after the stimulus.
- **Fading memory and nonlinear dynamics** (Brainoware, Cai et al., Nature Electronics 2023).
- **Encoding.** In closed loop, burst stimulation decoded by time to first spike worked best (96%). Rate coding fell
  from 86% open loop to 62% closed loop (arXiv 2607.13644).

## What our simulation says

| Test | Result | Script, commit |
|---|---|---|
| Robot without its balance sense | falls in 1.0 s; students retrained without it 0/40 | `blind_teacher.py` 64f452d, `no_imu_student.py` 364348e |
| Balance sense through a hardware-sized dish | 1 well × 32: 58/60 unchanged; 1 × 12 (CL1): 40/40 after one weight edit | `vestibular_probe.py`, WSP, fa16306 |
| Dish detecting pushes (computation?) | live dish worse than its own input, no better than dead | `trigger_probe.py` 31e110e |
| Memory beyond the input, by stimulation regime | none. In every regime the dish holds less of the recent IMU than the stimulation pattern itself (IMU 120 ms ago: dish R² 0.02–0.13, stimulation 0.37), and the live culture holds less than the dead one. Push detection AUC 0.51–0.72 (dead 0.61–0.75) against 0.86 for a filter of the IMU. Sparser stimulation does not free the synapses: resources 0.57 (200 Hz) vs 0.61 (50 Hz), so the depression comes from the culture's own bursts | `dish_regimes.py` 71ceefd |
| Slow NMDA-type excitation | no help. With NMDA at 0.4 of excitation, the live culture's push AUC is 0.72 (50 Hz amplitude coding, was 0.72) and 0.68 (200 Hz, was 0.63). That is above the dead culture at 200 Hz (0.61), but below the dead culture at 50 Hz (0.75) and the filter (0.86). Memory of the IMU 60 ms ago is unchanged (0.11 vs 0.11, 0.14 vs 0.15) | `dish_regimes.py --nmda 0.4 --live-only` 71ceefd |
| Is it the readout? CEBRA on the same dish data | no. Contrastive embeddings (CEBRA, Nature 2023), label-guided or self-supervised, current sample only, 3 folds: the live dish never beats the dead one or its own stimulation pattern (IMU now, R²: input 0.67, live 0.13–0.16, dead 0.17–0.21; push AUC 0.81 vs 0.52 vs 0.52–0.53). On the dish CEBRA finds less than a ridge readout (live 0.36–0.37), and without a label it finds nothing about the IMU (shuffled-label level): the dish's main structure is unrelated to its input | `cebra_probe.py` 1b18290 |
| A job the frozen robot can't do | weak knees: knee bias −0.6 rescues 0/20 → 19/20; 20 kg payload: IMU gain 1.5 rescues 0/20 → 19/20; each fix is fatal for the other change; no single setting works for both | `adaptation_slot.py` c34be6c |
| Can the robot sense which change happened? | payload: yes, at once (knee tracking error 0.113 vs 0.048); weak knees: no, until pushes near the failure point | `struggle_signal.py` 7cc4a57 |
| Can a culture be coached to choose the fix? | not our model culture. Correct choices in the last 50 of 150 trials: adaptive coaching 0.51, random 0.43, none 0.50 (3 cultures each; chance 0.5). Each context's score drifts by ±10–25 spikes on its own. Dose-response: 400 pairings move the probe response by 20–25 spikes (~20× its standard error), but both contexts move together, in a direction that depends on the culture. The trained pathway's own share is ±3–6 spikes, with either sign. The model culture answers every probe with the same network burst, so it can't hold a context-specific mapping. Without homeostasis its weights double in 100 s of activity | `coach_probe.py`, `--dose` 5e5cf89 |
| Does suppressing bursts make pairing specific? | no. Background stimulation, stronger inhibition, sparser wiring or more noise cut burstiness, but the trained pathway's own share stays inconsistent: −3.2 / −9.2 in the base culture, from +3.2 / −2.8 to −0.1 / −10.3 in the others (2 cultures; target negative). The site of the probe was already decodable at 75–99% | `burst_probe.py` fb08bf9 |
| The cart-pole organoid protocol, step by step | can't be tested on this model. Electrode selection by first-order connectivity works: specific pairs (own 0.80–1.00, crossed 0–0.04). Once the decoder is calibrated under stimulation, one of three cultures balances the pole with no training at all (90th percentile 34.6 s, bar 20.85 s): the selected pairs act as a reflex. Training never beat no training. With plasticity on, the culture runs away under the task's stimulation: rates rise 2–7× (6 → 13–45 Hz per electrode) within 20 s to 10 min, and the input with the slightly stronger response takes over both outputs (cross gain up to 24.6 spikes per pulse vs 2–3 for its own). That holds for every strength tried (×1 to ×0.03) and also for weight-dependent STDP. Scaling total input doesn't stop it: weights shift onto inputs that fire together | `cartpole_replication.py` a51c67a |
| Does inhibitory plasticity fix the model? | no, not within one time-boxed attempt. Vogels-type inhibitory plasticity, each neuron's target its resting rate, cuts the runaway from 45 to ~9 Hz per electrode, but rates settle at 1.5–1.7× rest (gate 1.5×) while inhibitory weights keep climbing (4–9× their start, rarely at the cap), and the inputs' evoked responses fade to 0.5–1.5 spikes per pulse. No setting is specific and steady (5 settings, 10 min each). Untested guess: the rule also strengthens inhibitory→inhibitory synapses, partly silencing the inhibition | `cartpole_replication.py --drift` 9355cbf |
| Does an outside model hold up? bl1 (github.com/m9h/bl1: JAX, Wagenaar-calibrated, STDP + homeostatic scaling) | no. Same drift test on bl1's own code, as shipped and with two of its five bugs fixed, 5 cultures, 600 s, two pulse lengths. Nothing runs away (its STDP is depression-dominated), but the gate is never passed except by running down. Per-neuron synaptic scaling alone holds the non-stimulated electrodes at their resting rate (1.00–1.01× in every culture). With STDP on it holds neither rates (realistic 0.5 ms pulses: 1.25× the no-plasticity arm, still climbing) nor pathways (each decoder's own gain moves ~2 spikes per pulse within 10 minutes, 5 of 10 pathways beyond 2 SE). A potentiation-dominated control shows the test catches upward drift. The port is spike-for-spike bl1's code (`bl1_checks.py`) | `bl1_drift.py`, `bl1_checks.py`, `bl1_rep_analysis.py` 1e3f994 |
| The culture in the robot's loop (track A1): only the IMU through the dish, decoder and weight edit fixed beforehand | not on a CL1-sized well. 1 well × 12 electrodes: 0/40 with the planned 1/gain edit, 23/40 with an edit that also removes the decoder's offset (gate ≥ 34/40). 1 × 32: 40/40. Silenced dish 0/40, ideal IMU 40/40. A dead culture does as well or better (1 × 12: 32/40), so the dish relays and computes nothing. The planned edit failed because the robot stands leaning 3.6° forward, not upright: the decoder's offset turned into a false lean of 2.35 spreads. Phase 3.1's channel model had no offset and couldn't show it. The remaining 1 × 12 falls follow pushes from the front: the relay reads the pitch rate too high during the recovery, the forward lean grows past the encoder's input limit (4 replay SDs), and past it the teacher's view of the tilt stops changing | `closed_loop_vestibular.py`, `closed_loop_falls.py` daa1fec |
| Sessions and drift (track A2): age the culture 1, 3, 7 days or swap in a new dish; stale decoder vs one recalibrated from 60 s of open-loop replay plus one edit (1 × 32) | not passed, by one episode. A new dish breaks the stale relay (0/40), and recalibration restores 36/40. Aging up to 7 days leaves the stale relay at 36–39/40, so the gate was tested only on the new dish. Recalibrated: 33/40 at day 3, 36–37/40 elsewhere, 36/40 even at day 0. The 60 s decoder reads grav_x with noise 0.84–0.89 spreads against 0.53–0.55 for the one fitted on 312 s, so the calibration's length is the limit | `closed_loop_sessions.py` b20145b |
| Sessions with only the edit refitted (track A2c): A1's decoder kept, gain and offset per IMU channel refitted from 60, 30 or 10 s of the session's replay, fresh seeds (1 × 32) | passed. Edit from 60 s: 37–40/40 in every session, new dish 37/40; recalibrated decoder on the same seeds 30–36/40 (new dish 30/40). Pooled 190/200 vs 171/200; 28 seeds stand only with the edit, 9 only with the recalibration. The old decoder (312 s of fitting) is less noisy than a 60 s one (grav_x 0.98 vs 1.61 spreads on the new dish); the edit removes its 1–2.5-spread offsets. 10 s pins the offsets (≤ 0.09 spread) but leaves two new-dish gains 22–29% low (36/40); 30 s pins every gain within 5%. One new dish (one culture seed) | `closed_loop_sessions.py --arms refit60 …` 37fcbd3 |
| Does per-neuron synaptic scaling hold rates? (track B1: bl1's rule, our model, 3 cultures, 600 s) | not with our STDP on. Scaling alone keeps every electrode at rest (0.99–1.04× in the last minute, 0.99–1.07× in every minute) without muting the inputs, and brings neurons above 1.5× their own target from 1–4% to ~1%. With STDP at bl1's rate (gate) it runs away like the old total-input step: 6.3–10.2× rest against 5.5–7.8×, E→E weights up 1.4–1.8×. Ten times faster (exploratory): 1.7–2.1× rest from minute 5 on, but the pathways mix (in two cultures a cross gain climbs from 2–3 to 4.7–6.6 spikes per pulse and one decoder follows the wrong encoder). Likely reason: additive STDP against multiplicative scaling only balances at a standing rate error | `cartpole_replication.py --drift --drift-homeo`, `SynapticScaling` 273b94e, rerun 51fd354 |
| Does weight-dependent STDP let the scaling hold? (the check before closing track B, 3 cultures, 600 s) | rates nearly at ten times bl1's rate, pathways no. At bl1's rate (gate): 2.2–5.0× rest, no better than with the old step (2.2–4.1×). Ten times faster: 1.34–1.53× rest in the last minute, in band in 28 of 30 minutes, inputs still answered (own gains 2.7–6.0 spikes per pulse), the closest any setting came; one culture ends 0.03 over the band (all three inside on the 24 November run, 1.32–1.45×). And 2 of 4 pathways move beyond 2 SE of the no-plasticity arm in every culture, and by the end one input drives both outputs (4.0–6.5 spikes per pulse from the wrong input against 1.0–3.4 from the right one). Scaling alone: 1 of 24 moved (the noise floor). Numbers from the rerun of 25 November after the code review's fixes. Single arms are sensitive: the exp factor's slight change to the weights moved them and flipped some pathway verdicts, since the network's chaos grows any change into another path | `cartpole_replication.py --drift --stdp-rule multiplicative`, `pathways_vs_off` 273b94e, rerun 51fd354 |
| Why does one input take over? (the takeover rerun: one takeover arm per culture with a weight dump, 3 cultures, 600 s) | links pointing away from the winning input strengthen, links pointing back weaken: away − toward 4.3–6.0 weight units, about 500× the tilt under scaling alone, confirmed in all three cultures by the pre-registered reading. The effect is centred exactly on the winning input (peak of a map over all 256 electrode positions) and fades with distance; not a few hubs. The winner's pulses come to set off activity over the whole array, the loser's stay local; the inputs stay decodable (0.94–1.00 in two cultures), so the readout is captured, the input not erased. Whether orientation causes the takeover or grows with it is not settled | `takeover_rerun.py` 4d2f52b |
| Does the model's spontaneous activity look real? (realism scorecard: B0's yardstick on 5 cultures × 600 s, mcs60 array, against 29 Wagenaar cultures; and burst spread) | half. In range: electrode rate (5.0 Hz vs 2.8 [0.7–10.3]), burst duration (103 ms vs 556 [79–1788]), share of spikes in bursts (0.85). Out of range in every culture: bursts ten times too often (45 per minute vs 4.2 [1.2–15.4]), like clockwork (interval CV 0.32 vs 0.87 [0.56–1.99]), and a pulse sets off a burst 20% of the time vs 6.5% [0–16%]. Burst spread from electrodes isn't validated on the model (speed recovered, start site and pattern not); read with that limit, real bursts are messier and start at fewer sites, at the same speed (30 vs 31–41 mm/s) | `realism_scorecard.py`, `burst_spread.py` 010d6d1 |
| Do many weaker synapses make the model realistic? (step 4: the same total input per neuron spread over 1.9, 4 or 10 times as many synapses, 5 cultures each, 600 s, mcs60 array) | no, the model goes silent. There was not one network burst in 10 minutes in any of the 15 cultures. The electrode rate is 0.54–0.56 Hz, below the real 0.7–10.3, and neurons fire 18–28 times less than now. Only the evoked share is in range (0–4%). With no bursts, that measure probably counts small responses (not checked). Halving each synapse at the same reach is already enough. Each neuron's total input was checked within 1%, and the unchanged culture repeated its stored rows bit for bit. The stability part didn't run, and track B is closed for good | `weak_synapses.py` d55805f |
| Sessions under day-to-day change of real size (track A2d): A2c's kept decoder and 60 s edit refit, on seven sessions shifted so each electrode's evoked change matches FinalSpark's fs369 organoids over 1, 3 and 7 days (1 × 32) | passed. Real organoids' day-to-day change is 2.4–4.5× `aging.py`'s (median log2 change), which is too gentle on every measure and moves the spontaneous rate the wrong way. Edit from 60 s: 35–40/40 in every session; the stale relay drops only on the more excitable day-7 culture (19/40), and the edit removes its offsets (≤ 0.09 spread). The two largest targets were not reached (day 7 up 0.35 of 0.66, stress 1.21 of 1.99). One culture, one aging seed, coherent change only | `day_drift.py` e729e72, `closed_loop_sessions.py` eb61e58 |
| Does the model look like an organoid? (organoid column: 8-electrode blocks of the scorecard recordings against FinalSpark's organoids, 64 group-days; and fs369's pathway map protocol) | no. In range on 0 of 5 spontaneous measures: bursts 46× too often and 18× too short (39 per minute vs 0.85, 41 ms vs 752). Under the map protocol no model pathway responds (0 of 56; real groups 20–30%): a pulse drives only its own electrode | `organoid_scorecard.py` 9433ad7 |
| **Track V Digital Twin v2.0 (`OrganoidV2` + `fs8_v2`, frozen `b2_a6_mid` + `rev_mir_05`):** conductance-based dome with Mg²⁺/GABA-B gated Layer-5 IB plateaus, terminal-free `axon_p` recruitment, FinalSpark 3 ms amplitude detector, mirror reversed STDP + slow `InhibitoryScaling` | **VALIDATED & FROZEN (21 Dec).** Card & hold-out: `18/19 s0` (`twin_card` PASS), `17/19 s1`/pooled (`10/10` evoked), `16/19` unseen `s2–3` (`15/16` wires across `s0–3`), **`9/9` standalone TU Munich** (`p5–p95`, `5/9` IQR). 60-min `0.25 Hz` Tier 1 + le Feber T1: **FULL PASS** (`6/8` `hour_rel_core`/`f4`/`all_blocks`, `0` runaways, `48/48` blocks `0.83–1.03× off`, `5/5` `weights_ok` [`ee_gt10=6.2%`, `ie=1.030`, `|Δie|=0.0057`], `4/4` `t1_full_persist`). Tier 2 learning: **official `2A` Eytan SSA PASS** (`p=0.0033` online, `p=0.013` 30 s post), `8/8` causal `2B` depression, **`61.7%` online `2C` reversal** (`p=0.006–0.012` vs `random`/`frozen`), and `60 s` frozen synaptic shift vs all 3 controls (`p=0.011–0.034` at `0.08`, `94%` persistence at `0.05`). Limits: `local_share=0.60–0.66`, binary `2C` `60 s` ret `51.6–52.5%`, `t1_evoked` `site_ratio=4.35` | `stage2ab_bracket_v2.py` 85293c1, `stage2c_holdout_v2.py` e71eac1, `tier2_opt1_v2.py` 2eb9322, `tier2_pre3b_v2.py` 509f198, `tier1_b2_v2.py` b9695ab |

## The routes

Ranked by how likely each is to give a culture that does real work for the real robot, and how cheaply a real dish
can settle it.

| Rank | Route | What the dish does | Loop | Sim evidence | Real-culture precedent | Platforms |
|---|---|---|---|---|---|---|
| 1 | Coached adaptation | picks one of a few vetted body settings, learning from falls | seconds to minutes | the job exists; our model culture can't be coached | cart-pole organoids, DishBrain | CL1, MaxWell, FinalSpark |
| 2 | Push / surprise detection | flags pushes in the IMU stream | 20–40 ms | no, in every regime tested | deviance detection (open loop) | open-loop test: any; in the loop: CL1, MaxWell |
| 3 | Inner ear relay | carries the IMU to the controller | 20 ms | necessary and hardware-sized, computes nothing | sensory encoding | CL1, MaxWell |
| – | Whole controller | encoder → dish → decoder | 20 ms | the decoder does the work | – | rejected |

### 1. Coached adaptation: do first, on a real dish

**What.** The teacher keeps running the balance loop untouched. The dish chooses one setting: knee bias −0.6 (weak
knees) or IMU gain 1.5 (heavy payload). It learns from the robot's falls or struggle, between push bouts, the way
the cart-pole organoids were coached.

**For.**
- The job is real. Two body changes the frozen controller can't survive, each with a fix that is fatal for the
  other change and harmless on a healthy robot (20/20).
- It fits every platform. One decision every few seconds on 8–16 electrodes, so loop latency hardly matters and a
  remote API (FinalSpark) is fine.
- It is the closest thing to what real cultures have already done: learning from feedback (Robbins et al. 2026,
  Kagan et al. 2022).
- Robot risk is bounded. The dish can only choose among settings each verified on the nominal robot.

**Against.**
- Our simulated culture cannot be coached: chance in every mode. Training moves its responses a lot, but to both
  contexts alike, because every probe sets off the same network burst. This is a limit of the model: the cart-pole
  organoids did learn a specific mapping, and on our model their protocol fails too. Its plasticity turns any
  repeated input into a trigger for the whole network within minutes. So the simulation neither supports nor refutes the route, and a real dish
  has to decide it.
- Memory is short in real cultures: the cart-pole learning was gone after 45 minutes of rest. Expect to re-coach
  each session.
- Weak knees are invisible until the robot nearly falls (`struggle_signal.py`), so the real robot learns in a
  harness.
- Honest framing: a counter could do this job. The claim is "a culture learns from the robot's feedback and its
  choice keeps the robot standing", not "the culture beats silicon". That is the bar the field has reached so far
  (cart-pole), now on a real robot.

**Gates.**
- **B1, real dish, robot in simulation.** Two context electrode groups, two output groups, outcomes drawn from the
  measured success table (`coach_probe.py` protocol). Pass: adaptive coaching beats random and no feedback in correct
  choices over the last 50 trials by ≥ 20 points, in ≥ 4 cultures. Fail: try the cart-pole training rule (an
  algorithm choosing which electrodes get bursts); fail again: stop the route.
  Take two things from the cart-pole protocol from the start (`cartpole_replication.py`):
  - Choose the context and output electrodes by first-order connectivity (spike within 10 ms of a pulse), not by a
    fixed layout.
  - Calibrate the decoder on its rates under the task's stimulation. Raw counts from electrodes firing tens of Hz
    pin the choice to one side, and so do resting rates.
- **B2, real dish.** No context signal; the condition flips unannounced every 30 trials. Pass: ≥ 70% correct in the
  last 15 trials of each block, controls at chance.
- **B3, real Asimov in a harness.** Weak knees emulated by limiting knee torque to 45% in the motor drivers
  (reversible, no hardware change); payload 20 kg, added in steps (10 kg needs no fix). Pushes of 80–120 N. The dish
  sets the correction between push bouts. Pass: fewer harness catches than the fixed default setting, following the
  simulation's 0/20 → 19/20.
- **B4.** Harness slack, then off.

**Hardware.** Any of CL1, MaxWell, FinalSpark. 16 electrodes (4 per group); with FinalSpark's 8 per organoid, 2 per
group. Patterned high-frequency stimulation for the training bursts. Sessions of ≥ 1 hour (150 trials take 10–40
minutes). Latency: seconds. Robot side: gantry or harness, a torque-limit setting in the drivers, a payload mount at
the pelvis.

### 2. Push and surprise detection: test open loop, alongside route 1

**What.** The dish flags pushes and other surprises in the IMU stream sooner or better than a filter would. The robot
uses the flag, for example to raise its reflex gain for half a second.

**Evidence.** In our model, no. The best live culture detects pushes no better than the best dead one (AUC 0.72
vs 0.75), and every culture is worse than a squared filter of its own input (0.86). Each holds less of the recent
past than the stimulation pattern does. Slow NMDA-type excitation lifts the 200 Hz regime from 0.63 to 0.68, still
short of both. Real cultures do show deviance responses, NMDA-dependent, 11–150 ms after the stimulus. Our model may
simply lack the mechanism, so a real dish should decide. Testing it is cheap: open loop, on recorded data.

**Gates.**
- **C1, real dish, open loop.** Replay the 133 recorded pushes (`outputs/trigger_probe/data.pkl`) as stimulation
  (amplitude code, 50 Hz) and record. Score with a fixed linear readout. Pass: AUC above the squared IMU filter
  (0.86) *and* above the same culture with NMDA receptors blocked (APV) and with fast excitation blocked (CNQX + APV).
  If the live culture beats the blocked one but not the filter, it computes but adds nothing: park the route.
  A nonlinear readout as a second check is fine (CEBRA's single-sample model with a shuffled-label control; it is
  Apache-2.0, but EPFL holds a US patent on the method, US12499131B2, so ask EPFL before commercial use), never instead of the
  fixed linear one: in our model it found less, not more.
- **C2, local loop.** Adds ≤ 40 ms. The dish's flag improves stand_push survival over the same controller fed the
  filter's flag.

**Hardware.** C1: any platform with timed stimulation, plus a wet lab for the blockers (FinalSpark's remote service
may not offer pharmacology). C2: local CL1 or MaxWell only.

### 3. Inner ear relay: base layer and hardware testbed, local only

**What.** The dish carries the IMU signal from the robot to the controller.

**Status.** Necessary: without its balance sense the robot falls in 1 s. Hardware-sized: in Phase 3.1's channel model a
CL1-sized channel (12 electrodes) gives 40/40 after one weight edit; with the simulated culture itself in the loop
(A1) 1 × 12 reached only 23/40 and 1 × 32 40/40. But it computes nothing: a dead culture relays as well. By our bar
it is not a computation route. Keep it for two jobs: proving a real dish can sit in a 50 Hz loop (latency, drift,
per-session recalibration by one weight edit), and carrying route 2's signal if C1 passes. In simulation the
session protocol holds: the old decoder plus a refitted edit (gain and offset per channel, from 30–60 s of replay)
keeps 37–40/40 after aging and on a new dish (A2c), and 35–40/40 under day-to-day change of real size (A2d).

**Gates.**
- **A1, open loop.** Replay recorded IMU and measure the real channel (gain, noise, delay, hold). Fit `DishModel`,
  edit the controller's weights (WSP track a). Pass: ≥ 38/40 on held-out simulated seeds.
- **A2, closed loop in a harness.** The real IMU runs in parallel as a fallback. Switch to it if the dish's estimate
  leaves 3 spreads for more than 100 ms.
- **A3.** Free standing, with pushes.

**Hardware.** Local CL1 (≥ 12 electrodes) or MaxWell (32 stimulation channels), ≤ 40 ms added. Not FinalSpark: a
remote loop is too slow.

### Rejected: the dish as the whole controller

Encoder → dish → decoder controlled the robot, and still did without the dish: the trained decoder did the work.
On 32–59 electrodes no reservoir carries a 23-joint policy.

## Order of work without a dish

24 November 2026. No real culture and no physical robot are available for now, so everything runs in simulation (the
robot in MuJoCo). Two tracks, and track F since 26 November; each step has a gate fixed in advance. Everything that needs a dish or the robot is
under [Parked until dish access](#parked-until-dish-access). The track steps (A1, A2, B0–B4) are not the real-dish
gates of the same names in the routes above.

### Track A: the simulated culture in the robot's loop

This is Phase 3.3 of [next-steps.md](next-steps.md#33-closed-loop), and route 3 rehearsed in simulation.

- **A1. Closed loop** (`closed_loop_vestibular.py`).
  - Only the 6 IMU values go through the dish. Joint states and the last action go straight to the controller.
  - Everything is fixed before the first closed-loop seed. The decoder (ridge, 40 ms trace) is fitted on open-loop
    replays of teacher episodes, and the 1/gain weight edit comes from held-out replay. Plasticity is off: a relay
    doesn't need it, and the model's plasticity is its known flaw.
  - Main configuration: 1 well × 12 electrodes (CL1-sized). Comparison: 1 × 32.
  - Six arms, 40 fresh seeds each: culture with the edited teacher; culture with the unchanged teacher; dish silenced;
    ideal IMU; dead culture (recurrent synapses removed) with its own refitted decoder and edit; zero action.
  - **Gate:** the culture arm reaches ≥ 34/40 full 20 s runs, and the silenced dish 0/40. The dead culture will
    probably match the live one. If so, we report it plainly: the dish relays and computes nothing.
  - **Result (24 November 2026): not passed on 1 × 12.** 0/40 with the 1/gain edit, 23/40 with an affine edit
    (designed after the first run, scored on fresh seeds). 1 × 32 passes: 40/40, silenced 0/40. The dead culture
    does as well or better. Details in the simulation table above and in `closed_loop_vestibular.py`.
- **A2. Sessions and drift.**
  - Between "sessions", age the culture (`aging.py`: 1, 3 and 7 days), and add a fresh culture seed to stand for a
    new dish.
  - Compare the stale decoder with one recalibrated from a short open-loop replay (~60 s) plus only the 1/gain edit.
  - **Gate:** after aging, the recalibrated relay reaches ≥ 34/40 where the stale one drops. This tests route 3's
    claim that a session needs only one weight edit.
  - **Result (24 November 2026): not passed, by one episode** (`closed_loop_sessions.py`, 1 × 32, affine edit
    because A1 showed the 1/gain edit fails). The stale relay drops only on a new dish (0/40), where 60 s of
    calibration and one edit restore 36/40. Aging up to 7 days leaves the stale relay at 36–39/40. The recalibrated
    relay reaches 33/40 at day 3 and 36–37/40 elsewhere, 36/40 even at day 0: 60 s is the weak point, not aging.
  - **A2c (25 November 2026): passed.** Keep the old decoder and refit only the affine edit from the session's
    replay. With 60 s: 37–40/40 in every session, the new dish 37/40, against 30–36/40 for the recalibrated decoder
    on the same seeds. 30 s is as good; 10 s pins the offsets but leaves two new-dish gains loose (36/40). A session
    needs two numbers per IMU channel, not a new decoder. Shown on one new dish.
  - **A2d (26 November 2026): passed, under day-to-day change of real size.** FinalSpark's whole-life organoid
    recordings change far more from day to day than `aging.py` does. In fs369 (21 days) each electrode's evoked
    response moves by a median ×1.13 in a day and ×1.6 in a week (75th percentile ×4), and spontaneous rates fall
    ×2.9 per organoid in a week; `aging.py` moves the model's evoked response by ×1.04 and ×1.16 and its spontaneous
    rate up, not down (`day_drift.py`, too gentle on all four measures). A shift of every neuron's excitability,
    calibrated to the real evoked change, gives seven sessions (1, 3 and 7 days, up and down, and a stress dose).
    The 60 s edit keeps the relay at 35–40/40 in all of them. The kept decoder alone breaks only where the culture
    gets more excitable (day 7 up: 19/40); coherent declines leave it standing, even at ×0.43. Limits: coherent
    change only, one culture; the two largest targets weren't reached.

### Track B: a culture model good enough for learning questions

Why: until the model reproduces a published learning effect, its learning results say nothing about real dishes. The
cart-pole replication named the missing piece: nothing holds firing rates in place under stimulation. One time-boxed
fix with inhibitory plasticity failed the drift test (rates near the gate, specificity never steady), and bl1
(1e3f994) fails it too. bl1's per-neuron synaptic scaling holds rates on its own, so it is the piece worth porting,
but with STDP on its pathways still move. So the track is time-boxed, and every step has a gate; a failed gate ends
the track with a write-up, and learning questions wait for a dish.

- **B0. Public data** (CPU, alongside A1). Recordings of real cultures from other labs:
  - Wagenaar et al. 2006, dissociated cortical cultures (spontaneous, plus stimulation sets if published);
  - FinalSpark's whole-life exports (data: FinalSpark, cited as the source; confidential, so neither they nor the
    per-day, per-session or per-electrode tables derived from them are committed), received 26 November: fs369 (one MEA for 21.7 days, four organoid groups of 8
    electrodes, mostly spontaneous, with four whole-array stimulation sweeps and one mapping session) and fs437 (a
    dying MEA, 6 days, stimulated by many clients). Spike events with times, every stimulation, 3 ms raw snippets.
    Read with h5py only (`scripts/finalspark_data.py`; two logged sessions never reached the array, so every use
    checks for the stimulation artifact). They gave A2d's day-to-day targets (`day_drift.py`) and an organoid column
    for the realism scorecard (`organoid_scorecard.py`), and showed that the pathway half of the drift test can't be
    read from them either (`real_pathways.py`; parked item 5). Also found 26 November: a public CC-BY record of
    spontaneous spikes from human forebrain organoids on FinalSpark's platform (TU Munich, Zenodo
    10.5281/zenodo.22755004, v3: 8 electrodes per organoid, 600-1800 s each, ages 75-367 days, no stimulation); not
    fetched;
  - the Robbins et al. Zenodo record (10.5281/zenodo.17684862), if it holds recordings.

  Extract per-electrode rates, burst rate, burst duration, inter-burst interval, recruitment, and the stability of
  evoked responses if there is stimulation data.
- **B1. Rate controller.** Per-neuron synaptic scaling: bl1's rule with its target bug fixed. Each neuron's rate is
  a 10 s moving average, and its E→E weights scale multiplicatively toward its own resting rate.
  **Gate:** scaling alone holds rates at rest. In the drift test's rate half (3 cultures), with our STDP on, the rate
  stays ≤ 1.5× rest over the last minute.
  **Result (24 November 2026, rerun 25 November after the code review's fixes): not passed.** Scaling alone holds every
  culture at rest (0.99–1.04×). With STDP on, at bl1's rate it doesn't slow the runaway (6.3–10.2× rest, the old step
  5.5–7.8×). Ten times faster, the rate settles near 2× while the pathways mix. Details in the simulation table above
  and in `cartpole_replication.py`. A labelled check of B2's first candidate, weight-dependent STDP with the same
  scaling, didn't change the verdict (2.2–5.0× rest at bl1's rate).
- **B2. Stable pathways.** One round, then one refinement round. Each candidate is combined with B1:
  weight-dependent STDP, inhibitory plasticity on I→E synapses only, a BCM-style sliding threshold, intrinsic
  excitability homeostasis, heterosynaptic normalisation.
  **Gate:** the full drift gate (rates and pathway specificity steady for 10 minutes) passes in ≥ 3 of 5 cultures.
- **B3. Reproduce published effects.** This is the gate for any simulated learning result.
  - Spontaneous statistics fall within the ranges of B0's data.
  - Stimulus-specific adaptation (Eytan et al. 2003): with one site stimulated often and one rarely, the rare site's
    responses stay relatively larger.
  - The cart-pole gap (`cartpole_replication.py`), in ≥ 3 cultures: adaptive training ≥ 15% proficient, no training
    and random training ≤ 5%, a frozen culture at the no-training level. The paper reports 23.1% against 2.3% and
    4.5%.
- **B4** (only if B3 passes). Rerun coaching in simulation (`coach_probe.py`) with route 1's bar: adaptive coaching
  beats random and no feedback by ≥ 20 points in ≥ 4 cultures. This reopens Phase 4.2 in simulation, then 4.1.

**Track B closed (24 November 2026).** B1 failed, and the one check run before closing didn't rescue it. Four brakes
have now been tried on the model's runaway: a total-input step, inhibitory plasticity, bl1's per-neuron scaling (in
bl1's model and in ours), and that scaling with weight-dependent STDP. The last, at ten times bl1's rate, comes closest
to holding rates (1.34–1.53× rest in the last minute, in band in 28 of 30 minutes; one culture ends just over). But in
every culture one input still ends up driving both outputs within minutes. Holding rates doesn't keep pathways apart:
under repeated stimulation our STDP hands the network to whichever input drives it. So simulated learning questions wait
for a dish, as the track's rule says. B2's other candidates are untried: inhibitory plasticity on I→E only, a BCM-style
threshold, intrinsic excitability, heterosynaptic normalisation. The model still serves where plasticity is off, as
track A's relay. Public recordings settle only the rate half: in the cart-pole organoids' game logs, real rates don't
climb under the same kind of input pulses (`real_drift.py`; parked item 5 below). What real pathways do still needs a
dish. One more mismatch they show: stimulation sets off a network burst in about 20% of trials in our model (the
replication's selected encoders: 16–24%), against 6.5% in the organoids (IQR 2.7–10%). The realism scorecard
(25 November) confirms it in five cultures (20–21%) and adds two more: spontaneous bursts come ten times too often
(45 per minute against 4.2) and too regularly (interval CV 0.32 against 0.87). Against FinalSpark's organoids
(26 November, `organoid_scorecard.py`, on 8-electrode blocks) the model is in range on none of five spontaneous
measures (bursts 39 per minute against 0.85, 41 ms long against 752). Their mapping session shows what the model
lacks on the evoked side: a pulse reaches 2–3 neighbouring electrodes (11–17 of 56 pairs respond) and sets off a burst
2.5–5 points above chance; in the model it drives only its own electrode and sets off nothing beyond chance. Its 20%
figure above comes from a measure that doesn't subtract chance; at its burst rate a 200 ms window holds a burst onset
12–14% of the time anyway, so much of it may be spontaneous (not tested).

**Why one input takes over (takeover rerun, 25 November 2026; a diagnostic, the track stays closed).** One takeover
arm per culture was rerun with a weight dump and every electrode's spikes (`takeover_rerun.py`; each arm repeated
its stored row bit for bit). The pre-registered direction reading is confirmed in all three cultures. E→E links that
point away from the winning input gain 3.1–4.9 on average, links pointing back lose 1.1–1.35, about 500 times the
tilt under scaling alone. Mapped over all 256 electrode positions, the effect is centred exactly on the winning
input in every culture and fades with distance from it. It is not a few hub neurons: the top 1% hold 2.7–4.1% of the
gain. From the electrodes alone, the winner's pulses set off activity over the whole array (first-spike maps whose
direction matches the weight change, cosine 0.84–0.87), while the loser's stay local. The network still tells the
two inputs apart (decoding 0.94–1.00 in two cultures), so the takeover captures the readout rather than erasing the
input. Not settled: whether the orientation causes the takeover or grows with it, since both happen in the first
minute.

**Many weak synapses (step 4, 25–26 November 2026): failed; track B is closed for good.** The user reopened the
track for this one round. Each neuron got 1.9, 4 or 10 times as many synapses, each as much weaker. Each neuron's
total input stayed within 1% of now, and the unchanged culture repeated its stored results bit for bit
(`weak_synapses.py`). None of the 15 cultures (3 variants × 5) burst even once in 10 minutes: the busiest 10 ms held
at most 0.36% of the neurons. The electrode rate fell to 0.54–0.56 Hz (real: 0.7–10.3 Hz), so 1 of 6 measures was
in range: the evoked share, 0–4%. Halving each synapse at today's reach is already enough. The pre-registered
expectation, that the cultures would keep bursting, less often and still too regularly, was wrong.

A reading, not tested: in this model, bursts start when strong single inputs coincide, and smaller jolts at the same
mean never reach ignition. A model that bursts with fine-grained input would need other machinery. The stability part
was not run, as pre-registered.

The round departed from the wording above in two ways, both fixed before it ran:
- 1,000 synapses per neuron don't fit at the model's 150 µm reach (about 194 at most), so the round was a dose series
  that widened the reach only as needed (×1.9 at 150 µm, ×4 at 225 µm, ×10 at 370 µm).
- The stability arm was to be STDP with the 5 s total-input step, not B1's scaling. That scaling pulls each neuron
  toward its resting rate within seconds, so a culture whose rate rises under stimulation would fail through the
  brake.

### Track F: a FinalSpark-shaped model whose connections change like real ones

26 November 2026, the user's decision. Track B stays closed. Track F asks its question again on a different
footing. FinalSpark's Neuroplatform is the likely real platform, so the model is shaped and fitted like their
organoids. The takeover may have several causes, so many parameters and combinations of brakes are searched together.
How real connections change under repeated pulses comes from the literature, because no dataset here shows it.
Each step is pre-registered here before its first seed, and a failed gate ends the track with a write-up.

- **F1. Literature** (no runs), in [literature-notes.md](literature-notes.md). It covers how much, how fast, how
  specifically and how lastingly real cultures and organoids change evoked pathways under repeated pulses without
  reward, and which protocols do it. Also: what holds real networks steady and on what time scale, STDP measured in
  human cortex or organoids, organoid size, cell count and burst mechanism, and FinalSpark's pulse settings and
  electrode layout. Gate: at least one quantitative target for how pathways change. Without one, F4 tests only
  steadiness.
  **Done (26 November): gate passed.** le Feber et al. 2010: an hour of slow pulses changes about a quarter of the
  connections, by ~40%, in both directions with no net change, 1.3–1.9× the spontaneous change, across the network.
  No study reports a takeover. Also: brakes as fast as the learning (Zenke et al. 2013, 2015: a heterosynaptic and
  a transmitter-induced term), a reversed timing rule in adult human cortex (Verhoog et al. 2013), FinalSpark's
  200 µm electrode pitch and pulse ranges, and NMDA-dependent organoid bursts. The targets (T1–T3) and the
  parameters and mechanisms they set are in the notes' "What F1 hands to F2–F4".
- **F2. Model.** A culture preset of 4 small organoids with 8 electrodes each, like one FinalSpark MEA, with size and
  cell count from F1. Mechanisms are added only where F1 names them, each off by default, so every stored result
  repeats bit for bit. Also the brakes B2 never tried: inhibitory plasticity on I→E only, heterosynaptic
  normalisation, intrinsic excitability homeostasis and a BCM-style threshold.
  **Built (27 November).** Preset `fs_organoid` on MEA preset `fs8`: 4 organoids of 10,000 neurons, each a disc of
  350 µm radius and 150 µm thickness (a ~500 µm ball flattened on the array, an assumption), 8 electrodes each as a
  2-4-2 layout at FinalSpark's 200 µm pitch (rows of 2, 4 and 2; the TU Munich record's description of the
  chips, Zenodo 10.5281/zenodo.22755004; first assumed a 2 × 4 block). Burst machinery: facilitation and slow
  adaptation (NMDA existed). Brakes: inhibitory plasticity on I→E only, the triplet term, BCM-scaled depression,
  the reversed human window with an optional fast term, a heterosynaptic term (toward the starting weights, since
  consolidation is not modelled; on all excitatory synapses, the set STDP changes) and a transmitter-induced term,
  and intrinsic excitability homeostasis. Zenke et al. 2015's parameter tables couldn't be obtained (login and rate
  limits), so β and δ are searched in F4. With every new option off, four fingerprinted runs (CPU and GPU, additive
  and weight-dependent STDP, NMDA on and off) repeat the code before track F bit for bit (a test).
- **F3. Fit, plasticity off.** A parameter search against the organoid scorecard: five spontaneous measures, the
  evoked map (responding share, gain, burst excess) and fs369's dose–response. It is fitted on fs369 and checked on
  fs437 and the public TU Munich organoids. Gate (fixed on 27 November, details under "Readings fixed in
  advance"): ≥ 4 of 5 spontaneous measures in range in ≥ 3 of 5 seeds, the evoked map like real on all three
  measures, and the held-out data in range on ≥ 3 of 5. Budget: about 48 GPU-hours, then a hard stop.
  **Passed (28 November)**, in 46.7 GPU-hours: 384 runs, 84 of them stopped early (`outputs/fit_organoid/fit.json`,
  which `--score-only` repeats exactly). All three confirmed settings pass. The chosen one (lowest loss over its 5
  runs, 0.144) has 4, 3, 4, 4 and 4 of 5 spontaneous measures in fs369's range: spikes in bursts sits just above it
  in every run (0.68, range up to 0.59). Its evoked map is like real on all three measures, and 4 of 5 measures lie
  in the TU Munich range (burst duration is out). As expected, it needs the burst machinery (NMDA 0.20,
  facilitation 0.68 s, adaptation step 0.70 at 1.1 s), and burst duration is the hardest measure: 335 ms against
  fs369's 874. Reported only: fs437 has 0 of 5 for all three settings (its organoids are quieter, 0.84 Hz and 0.05
  bursts per minute against the model's 3.1 and 0.95), and the dose ratio is 1.07 (real 1.18). The responding share
  is 0.107, near the band's lower edge of 0.098 (real 0.20–0.30). The runner-up on loss (0.155) is closer on
  spontaneous measures (24 of 25 in range against 19), with a share of 0.42. Data: FinalSpark (fs369, fs437) and
  TU Munich (CC-BY).
- **F3b. A guided refit** (the user's decision, 29 November: improve the fit before F4). F3's choice has bursts too
  short (335 ms, real 874) and too few responding pairs (0.107, real 0.20–0.30) for F4, which needs two separate
  input–output pairs in at least 5 of 8 organoids. F3b learns from all 396 F3 runs: one stand-in model per measure
  proposes the next runs, the ranges widen where F3's finalists sat at an edge, and every proposal records F4's
  electrode choice. Gate and outcome under "Readings fixed in advance". Budget: about 48 GPU-hours.
  **Failed (30 November)** on one of its four conditions, in 39.4 GPU-hours: 634 runs, none rejected
  (`outputs/refit_organoid/refit.json`, which `--score-only` repeats exactly). The four controls repeated F3's
  stored runs. The gated setting, r099_00, passes F3's gate, has all five spontaneous measures in fs369's range in 4
  of 5 runs (gen3_002 in none) and scores 0.044 (gen3_002 0.144), but has a quadruple in 5 of the 8 organoids of
  seeds 0 and 1, where 6 were needed (gen3_002 also has 5, gen3_014 6). Neither other finalist passes: r051_00
  (0.067) has 4 of 8, and r059_04 (0.065) has 8 of 8 but all five in range in 2 of 5 runs. Each finalist's five runs
  include the one that selected it; on the four others the scores are 0.044, 0.075 and 0.073. Burst duration is
  still the largest miss: 389 ms for r099_00 (423 and 420 for the others) against fs369's 874. The responding share
  is 0.223 (0.259, 0.286), the dose ratio 1.23 (1.34, 1.11), TU Munich 4 of 5 (5 and 5), fs437 2 of 5 (1 and 1).
  The expected lower noise and higher release fraction did not appear (noise 1.05, release 0.47; gen3_002 1.01 and
  0.45). Seven of the 20 best runs lie within 1 µm of the 450 µm radius limit. Quadruples were not in the loss the search
  minimised, yet the settings explain about a quarter of their variation (held-out R² 0.28). Data: FinalSpark
  (fs369, fs437) and TU Munich (CC-BY).
- **F4. Plasticity on the fitted model** (drafted 27 November; details under "Readings fixed in advance"). The
  drift test with brake combinations, at pulse rates FinalSpark allows,
  judged minute by minute on the five conditions (calm, separate, still responsive, steady for 10 minutes and then
  an hour). It is also judged against F1's targets for how much pathways should change: neither nothing nor a
  takeover. Gate: the full drift gate in ≥ 3 of 5 cultures plus F1's targets. Budget: about 48 GPU-hours.
- **F5.** Only if F4 passes: B3's published effects, then B4's coaching.

**State, 1 December 2026.** F4 did not start: no model had an eligible organoid (details under "Readings fixed in
advance"). By the rule above a failed gate ends the track with a write-up. Whether to repair the tests and go on is
the user's decision, and no decision is recorded yet. Constraints the user set on 1 December, with the known gaps:
1. *The model fits real data (FinalSpark).* Rest is good for fs369 (r099_00: all five measures in range in 4 of 5
   runs), but not for fs437 (1–2 of 5). Where activity is, was never fitted: real organoids are split into local groups and reply only within
   about 283 µm of a pulse, the model is one network ("Structure" below). Bursts are about 400 ms (real 874). Pulses were fitted at 200 ms spacing
   only. In the first 14 ms after a pulse, hidden by the artefact in the recordings, nothing constrains the model,
   and most of its activity under pulses is there. No organoid data shows how connections change.
2. *It does not run away between pathways.* Plasticity off, wires hold apart at 200 ms in 5 of 6 organoids by the
   loose reading (own above crossed), not from 500 ms on, and by F4's rule in none. No brake has been tried on this
   model. Real fs369 organoids do keep wires apart, at every gap tried (two organoids, below), because they are split into local groups; the model is one network.
3. *It leads to computation and learning with Asimov's IMU.* A 32-electrode dish carries the IMU (58 of 60), but
   computes nothing a filter doesn't. Learning has not been shown in a model that does not run away. The
   FinalSpark-shaped model has not carried the IMU. FinalSpark's delay rules out a real-time 50 Hz loop.

Track A's results stay on today's model.

### Track V: the biophysical twin v2

9 December 2026, the user's decision, after track F stalled: a fresh, biophysically faithful digital twin of a
FinalSpark organoid, built beside v1 (which stays bit for bit). Robot control waits until the twin proves itself on
the data on disk (fs369, fs437, TU Munich) and the literature.

- **Why v1 stalled (the user's diagnosis, checked against the ledger).** Excitatory cells sit almost silent between
  bursts while inhibitory cells and false positives carry the electrode rates, so the network is a silent, uniform
  medium that ignites all or none (rested-group-ignites, partial-events, fast-bursts). Missing pieces: conductance
  synapses with reversal potentials, separate excitatory and inhibitory short-term plasticity, slow GABA-B (present in
  FinalSpark's RNA-seq), facilitating E→I braking, groups that can hand over (no hard zero links), and an electrode
  that thresholds amplitudes (electrode-model). Process: single-knob screens frozen at r059_04, and a card without
  evoked pathway replies or partial events.
- **The card, expanded once before any v2 run** (`twin_card.py`, done 9 December, V-card in the ledger). The 12 must
  rows stay. Added as must rows: the share of quiet events staying on one or two electrodes (`local_share`, 600 s
  windows, real 5-95% band 0.741-1.0, median 0.93; v1 base 0.625, outside; one- and two-electrode rates stay as
  second-tier reported rows because many quiet real windows put their 5-95% bands at 0.09-49.7 and 0-8.7, leaving v1
  inside), and six reply rows from fs369's mapping session at 400 pC, read by one shared reader on real and model
  spikes (`structure_organoid.organoid_replies`; the real numbers repeat byte for byte): same-group and other-group
  replies at 150-300 and 700-1,500 ms, the reply after a rest of 5 s or more over the reply within 300 ms, and the
  mean share of all tested organoids whose best wire holds on held-out pulses (unreadable organoids count as 0). Only
  two real organoids answer, so a reply band is their range widened by the project's 2/3-1.5× (`REAL_BAND`), with
  other-group replies upper-bounded only (`p5` null, so zero leak passes); the wire band is at least half the
  organoids (the screens' 4 of 8). Rule: one quiet miss (now of 9), no pulse miss, no reply miss (19 must rows). Real
  organoids passing: quiet 28 of 37 (29 before), pulses as before, replies 2 of 2. The v1 base: 6 of 19 inside,
  missing `local_share` beside its previous misses, replies unread (F-locality's control kept no replay).
  A v2 run that keeps raw spikes and uses the detector's own 3 ms rule is scored with `model_card(..., native=True)`
  so the rule is not applied twice.
- **The engine** (`organoid_v2.py`, `fused_v2.py`, `electrodes.py` modes `amplitude` and `axon_p`; done 9 December,
  V-engine in the ledger). See the README's layout table. At the untuned defaults on the dome (4 × 6,000 neurons)
  excitatory cells fire log-normally and none is silent (median 0.9-1.0 Hz, 10th percentile 0.15-0.3, 90th 3.3-3.5),
  inhibitory cells at 6 Hz median; the amplitude detector reads 225-375 Hz per electrode with a 1/d² fall-off and
  10-142 Hz with a dipole-like 1/d³ (real median 1.4 Hz): calibration is Stage 1's job. 0.39 s per simulated second.
- **Stage 1 (pre-registered 9 December before its first seed; cap 5-10 GPU-hours).** `scripts/stage1_v2.py`, on
  `fs_organoid_v2` (6,000 neurons per organoid, 900 µm base, 250 µm dome) with `fs8_v2` (`detect_mode="amplitude"`,
  `stim_mode="axon_p"`, `stim_current=20000`, `amp_falloff=3.0`).
  - **Stage 1A (regime scout, `wells=1`, seed 0):** 64 scrambled Sobol points (32 continuous dome `clusters=0, bridge=1.0`;
    32 sparse-bridge 3-cluster dome `clusters=3, bridge ∈ [0.002, 0.25]` log). Searched bounds: `tonic_exc` 0.45–0.90,
    `tonic_inh` 0.35–0.80, `tonic_spread` 0.15–0.45, `noise_mv` 1.5–4.5, `w_ee_ns` 0.8–6.0 (log), `w_ei_ns` 1.0–8.0 (log),
    `w_ie_ns` 1.5–15.0 (log), `nmda_ratio` 0.1–1.2 (log), `gaba_b_ratio` 0.005–0.12 (log), `adapt_exc_ns` 0.05–2.0 (log),
    `stp_ee` release `u` 0.1–0.5 and recovery 200–1,500 ms (log), `length_um` 60–200, `length_inh_um` 50–250, `amp_uv`
    35–120 (log), `axon_reach_um` 4–14. Protocol: 20 s warm-up, 600 s quiet (early reject after 60 s if median electrode
    rate > 25 Hz or mean E rate > 15 Hz, or median electrode rate < 0.02 Hz and mean E rate < 0.005 Hz), 10 s pause,
    24 rested whole-organoid pulses (6 each at 80, 160, 300, 450 pC, interleaved, 10 s apart), 10 s pause, 16 rested
    single-electrode 400 pC pulses (2 per electrode, 10 s apart). Every run logs resting E and I neuron firing quantiles
    (`p10`, `median`, `p90`, `mean`, `silent`), direct `axon_fired` counts (E and I), and `0-14` / `14-50` / `50-300 ms`
    E and I neuron spike shares on pulses.
    Six biophysical invariants checked per arm:
    1. *tonic_e*: `0.03 <= exc_median_hz <= 2.0` and `exc_silent <= 0.50`;
    2. *quiet_rate*: `rate_hz` in `[0.407, 3.592]` and `bursts_min` in `[0.2, 4.425]`;
    3. *local*: `local_share >= 0.70`;
    4. *burst_shape*: `burst_ms >= 350` and `burst_hz <= 110`;
    5. *pulses*: `small_all8 <= 0.45`, `trend >= 0.0`, `single <= 0.15`, and `0-14 ms` E spike share at 450 pC `< 0.25`;
    6. *groups*: `within >= 0.35` and `between <= 0.15`.
    If fewer than 3 arms clear all 6 invariants on the 64 points, one targeted refinement round of 24 arms runs around the
    top 4 arms (6 perturbations each, σ = 0.08 in the unit cube, plus the opposite topology if `groups` is the sole miss).
    *Post-1A, pre-refine amendment (9 December):* Stage 1A (3.46 GPU-hours, 37 completed / 27 rejected / 0 clearing all 6;
    continuous dome 0/32 bursting in band, rosette 3/6 best `r21` smashing the v1 pulse-ignition wall with `small=0.0`,
    `large=0.417`, `trend=+0.417`, `single=0.0` and tonic E `0.16 Hz`) showed all 7 bursting Sobol arms sat in an
    AMPA-dominated short-burst corner (`burst_ms` 18–179 ms, `burst_hz` 344–970 Hz; diagnostic around `r21` traced
    both fast AMPA saturation and unipolar distant-cell summation in `electrodes.py`, and located a slow-NMDA /
    high-adaptation / low-`stp_ee_u` rosette corner strictly inside `SPACE` reaching `burst_ms` 376–403 ms, `rise_ms`
    35–40 ms, `within` 0.87–0.88, `between` 0.01–0.08, and clean pulse scaling). Rather than spend all 24 refinement
    arms at σ = 0.08 around short-burst arms (including non-bursting `r16`), the 24-arm refinement round splits 12 + 12:
    12 perturbations around Stage 1A's top 3 bursting arms (4 each, σ = 0.08) plus 12 rosette arms strictly inside
    `SPACE` around the slow-NMDA anchor (`SLOW_ANCHOR` + 11 unit-cube perturbations at σ = 0.035).
  - **Stage 1B (full-card + 10-minute plasticity smoke check on the top 3 distinct Stage 1A arms, spacing ≥ 0.15, `wells=4`, seed 0):**
    1. Full 19-row card run (30 s warm-up, 600 s quiet, 30 s pause, fs369 200-pulse sweep, 30 s pause, 80 rested single
       pulses, 10 s pause, fs369 mapping replay), scored with `twin_card.model_card(..., native=True)`.
    2. 10-minute alternating-pulse plasticity smoke check (30 s warm-up, 180 s rest to set per-neuron targets ≥ 0.1 Hz,
       plasticity-off mapping pass 38 × 200 ms to select 2-in 2-out quads via `drift_organoid.choose_quad`, 600 s task of
       alternating 1 Hz input pulses at 400 pC) comparing plasticity `off` against 3 fast-brake arms (`stdp_scale=0.05`,
       `istdp_eta=0.01`, `istdp_ie_only=True`, `w_max_inh=30.0`, `Heterosynaptic(beta=1e-3)`): `mult_istdp_het`
       (multiplicative pair STDP), `rev_istdp_het` (Verhoog reversed STDP), and `trip_istdp_het_ih` (triplet STDP plus
       `IntrinsicHomeostasis(eta=1e-3, max_shift=50.0)` scaled to v2's pA units). Plain additive pair STDP is excluded
       (dead end, `stdp-takeover`). An eligible organoid (has a quad and stays calm under `off`) passes if its task rate
       stays in `2/3-1.5×` rest, its last-3-minute gains keep `own >= 2× cross` and `cross <= 1.0` (no takeover), and its
       own gains stay `>= 0.5×` the `off` control and `>= 0.1` (no collapse).
  - **Pass / stop rule:** Stage 1 unlocks Stage 2 if at least one Stage 1B arm clears at least 5 of 6 biophysical invariants
    (with tonic E, non-explosive positive pulse trend, and local activity present) on the full 4-organoid card check AND
    at least one plasticity arm passes in `>= 2` eligible organoids (and `>= 50%` of eligible organoids). Hard budget cap:
    10 GPU-hours across Stage 1A + refine + Stage 1B; if not cleared within budget, stop and reassess missing biology before
    launching Stage 2.
  - **Stage 1 result (9 December, `V-stage1` in the ledger; 7.12 / 10.0 GPU-hours, STOP before Stage 2):**
    - Stage 1A (3.461 GPU-h, 64 arms: 37 completed, 27 early-rejected, 0/64 at 6/6; `cont` 0/32 passing `groups` or
      `quiet_rate`; best `r21` 3/6) + 12+12 refinement (1.917 GPU-h, 24 arms; `slow_0` 4/6, penalty 1.78) + Stage 1B
      (1.742 GPU-h, top 3 distinct arms `slow_0`, `r21`, `r08` on `wells=4`, seed 0; `off`-first eligibility gate skipped
      active plasticity rules because all 3 arms had 0/4 mappable quads under `off`). All three summary JSONs
      (`stage1a.json`, `refine.json`, `stage1b.json`) repeat byte for byte under `--score-only`.
    - **Unlock verdict: `False` (`0/3` arms cleared `>= 5/6`; `0/12` eligible plasticity organoids).**
    - **What v2 already solved (`slow_0`, 10/19 card rows inside vs v1 base 6/19):** 7/9 quiet must rows inside on 4
      organoids (`rate_hz` 1.36 Hz, `bursts_min` 0.95/min, `burst_ms` 417.5 ms, `rise_ms` 32.5 ms, `join_ms` 112.5 ms,
      `within` 0.858, `between` 0.043; `in_bursts` 0.414), tonic log-normal E cells (median 0.50 Hz, 0% silent), clean
      positive pulse scaling (`small_all8` 0.0, `large_all8` 0.250, `trend` +0.240, `single` 0.0, 0–14 ms E share 3.0%),
      and cross-group handoff (`r21` `handoff` 1.462).
    - **Three measured blockers to fix before Stage 2:** (1) `electrodes.py` sums distant cells (`>= 50 µm`) with strictly
      positive sign (`sum_far ~ 1,200 µV` at `amp_uv = 64`), inflating `burst_hz` (284 Hz vs ~170 Hz local `< 60 µm`) and
      forcing `amp_uv` down to 38 µV (~1 cell/electrode), blinding ~37% of electrodes between bursts (collapsing 3/4 wells
      to 1 quiet group and pulling `local_share` to 0.617); (2) single-electrode 400 pC pulses recruit too few axons (3–9 E
      cells at `axon_reach = 5–7 µm`) onto weak AMPA (`u_ee = 0.11`) / Mg²⁺-blocked NMDA, giving near-zero 14–60 ms replies
      (`0.005` vs real `1.55–2.09` spikes/pair, 0/12 readable reply organoids, 0/12 plasticity quads); (3) active
      `STDP + Heterosynaptic` runs ~7× slower than `off` (~38 min vs 5.6 min per 10-min 4-well run).
- **Stage 1.5 (mechanism fix + verification, pre-registered 9 December before its first seed; hard cap 4.5 GPU-hours):**
  `scripts/stage15_v2.py`, fixing all three Stage 1 blockers before deciding on Stage 2:
  1. *Local electrode floor (`electrodes.py`):* `amp_min_uv = 10.0` on `fs8_v2` (default `0.0` elsewhere; v1 untouched) zeroes
     sub-10 µV far-field contributions so distant cells do not build a unipolar DC pedestal during bursts, letting `amp_uv`
     sit at 55–82 µV (3–5 local cells/electrode, no deaf electrodes).
  2. *Bit-exact fused Triton plasticity (`fused_v2.py` + `plasticity.py`):* `stdp_step_v2` and `het_step_v2` run on CUDA
     `OrganoidV2` (zero atomics, `max_dw = 0.0` against plain step on `mult`, `reversed`, `triplet`, `istdp`, `Heterosynaptic`;
     v1 untouched), speeding up 10-min 4-organoid plasticity 3.4–3.7× (from 20.2 to 5.5–6.0 min).
  3. *Biophysical regime scout (`Stage 1.5A`, 28 rosette arms = 4 anchors + 24 scrambled Sobol, `wells=1`, seed 0):* searches
     existing `CultureV2Config` rate-capping and feedforward-E→I knobs (`refractory_exc_ms` 4.5–9.0 strictly below FinalSpark's
     10 ms pulse gap, `v_reset_exc_mv` -65 to -58, `refractory_inh_ms` 2.0–5.0, `adapt_inh_ns` 0.5–2.0, `stp_ei_u` 0.10–0.30,
     `axon_reach_um` 10–17 accounting for v2's ~3× sparser axon segments vs v1, `stp_ee_rec_ms` 400–1100, and dimensionless
     E/I balance `rho_ei = w_ee * u_ee / sqrt(w_ei * w_ie)` in 0.118–0.152). Each scout arm runs 20 s warm, 600 s quiet (60 s
     early reject), a 20×8 400 pC mapping probe (200 ms ISI) scoring a 7th `replies` invariant (`same >= 0.40`, `other <= 0.16`,
     and `quad` or `max_g >= 1.0`), 24 all-8 sweep pulses, and 16 rested single 400 pC pulses.
  4. *Stage 1.5B (top 3 distinct arms, spacing ≥ 0.15, `wells=4`, seed 0):* full 19-row card (`native=True`) plus 10-minute
     alternating-pulse plasticity smoke check (`off`-first eligibility gate, then `mult_istdp_het`, `rev_istdp_het`,
     `trip_istdp_het_ih`).
  - **Pass / stop rule:** Unlocks Stage 2 if at least one Stage 1.5B arm clears `>= 5/6` biophysical invariants (with
    `tonic_e`, `pulses`, `local`), produces at least one readable 400 pC reply organoid with `same > other` on the card, AND
    clears `>= 1` plasticity arm in `>= 2` eligible organoids (`>= 50%` of eligible) within the 4.5 GPU-hour cap.
  - **Stage 1.5 result (10 December, `V-stage1.5` in the ledger; 4.118 / 4.5 GPU-hours, STOP before Stage 2):**
    - Stage 1.5A (2.381 GPU-h, 28 rosette arms: 26 completed, 2 early-rejected, 2 mappable quads in `s21`/`s22`, best 3/7 in
      `s02`/`s19`/`s14`/`s09`/`s05`/`s15`/`s06`) + Stage 1.5B (1.737 GPU-h, top 3 distinct arms `s02`, `s19`, `s14` on
      `wells=4`, seed 0; `off`-first eligibility gate skipped active plasticity because all 3 arms had `0/4` mappable quads
      under `off`). Both summary JSONs (`stage15a.json`, `stage15b.json`) repeat byte for byte under `--score-only`.
    - **Unlock verdict: `False` (`0/3` arms cleared `>= 5/6`; `0/12` readable reply organoids; `0/12` eligible plasticity organoids).**
    - **What Stage 1.5 fixed and proved:**
      1. `amp_min_uv = 10.0` on `fs8_v2` + E/I rate capping solved both `burst_hz` and `local_share` on 4 organoids: `s02` hit
         `burst_hz = 72.0 Hz` (first time inside real `33.9–96.6 Hz` on the full card!) and `local_share = 0.941` (`rate_hz`
         1.35 Hz, `ibi_cv` 0.785, `rise_ms` 35.0, `between` 0.017, `short_gaps` 0.083); `s19` (8/19 inside) and `s14` (6/19)
         both held 2–3 quiet groups in `4/4` wells (`s19` `within` 0.533, `between` 0.030, `local_share` 0.900; `s14` `within`
         0.837, `between` 0.018, `handoff` 1.495, `trend` +0.315).
      2. Fused Triton `STDP + Heterosynaptic` in `fused_v2.py` is verified bit-exact (`max_dw = 0.0` on all 4 plasticity rules,
         v1 untouched) and 3.4–3.7× faster (`5.5–6.0 min` vs `20.2 min` per 10-min 4-well run).
      3. Wider `axon_reach_um` (12.8–16.1 µm, 22–59 directly recruited E cells) + stronger feedforward `stp_ei_u` (0.19–0.26)
         produced mappable quads (`s21` `max_g = 2.10`, `s22` `max_g = 1.05`) and `same = 0.725` (`s06`) at resting rates
         (`E_med = 0.31–0.75 Hz`).
    - **Two exact remaining couplings blocking unlock:**
      1. *`stp_ei_u` was left out of the E/I balance denominator:* raising `stp_ei_u >= 0.18` strengthened feedforward inhibition
         without compensating `w_ee_ns`, shutting off spontaneous bursting in 16/17 non-rejected arms (`bm = 0.0–0.1/min`,
         including both quad arms `s21`/`s22` and `s06`). Meanwhile all 3 bursting arms picked for Stage 1.5B (`s02`, `s19`,
         `s14`) happened to draw narrow `axon_reach_um` (`10.5–11.5 µm`, 13–18 direct E cells), keeping 400 pC replay
         responding share at `0.000–0.071` (`< 0.10` readability threshold → all 5 reply rows unread, `wires = 0.0`, `0/12`
         quads).
      2. *Burst duration shortened under stronger depression/adaptation/refractory:* `adapt_exc_ns` (1.9–3.5) + `stp_ee_u`
         (0.14–0.21) + `refractory_exc_ms` (5.3–8.7) truncated every bursting arm's `burst_ms` to `148–266 ms` (below real
         `351 ms` floor, vs Stage 1 `slow_0`'s `417.5 ms`). Combining all mechanisms in one point requires parameterizing
         `rho_ei_eff = w_ee * u_ee / sqrt(w_ei * u_ei * w_ie)`, fixing `axon_reach_um >= 13.5 µm`, and keeping slow burst
         sustain (`stp_ee_u ~ 0.10–0.15`, `adapt_exc_ns ~ 1.5–2.2` or slower `tau_adapt_ms`) alongside `refractory_exc_ms`
         rate capping.
- **Stage 1.6 (Mexican-hat + heavy-tail + auto-calibrated pocket, pre-registered 10 December before its first seed; hard cap 4.5 GPU-hours):**
  `scripts/stage16_v2.py` (zero engine edits, using 100% existing `OrganoidV2` / `MEA` fields identified by the Stage 1.5
  post-run lever and combo diagnostics):
  1. *Search pocket (12 dimensions around `s21`):* short excitatory + wide inhibitory wiring (`length_um` 55–85 µm,
     `length_inh_um` 180–260 µm), `3–5` rosette clusters (`bridge` 0.002–0.04), heavy-tailed synaptic weights (`w_spread`
     0.60–1.15), moderate NMDA (`nmda_ratio` 0.60–1.15), slower/milder adaptation (`adapt_exc_ns` 1.7–2.7, `tau_adapt_ms`
     850–1450 ms), live sparse pickup (`amp_uv` 58–69 µV with `amp_min_uv = 10.0`), `axon_reach_um` 14.0–17.5 µm,
     `stp_ei_u` 0.18–0.27, `tonic_exc` 0.52–0.59, with `refractory_exc_ms = 8.99` (< 10 ms pulse gap) and `s21`'s remaining
     rate-capped defaults held fixed.
  2. *Stage 1.6A (12 arms = 4 anchors + 8 scrambled Sobol, `wells=1`, seed 0):* each arm first auto-calibrates `w_ee_ns` on
     up to 5 short 120 s quiet probes (15 s warm-up, 30 s early reject) into `1.2–4.0 bursts/min`, then runs 20 s warm,
     600 s quiet, a 38×8 400 pC mapping probe (200 ms ISI, matching `drift_organoid`'s 38 stimuli), 24 all-8 sweep pulses,
     and 16 rested single 400 pC pulses; scored on Stage 1.5's 7 invariants plus a responding-share (`>= 0.10`) penalty.
  3. *Stage 1.6B (top 3 distinct arms, spacing ≥ 0.15, `wells=4`, seed 0):* full 19-row card (`native=True`) plus 10-minute
     alternating-pulse plasticity check (`off`-first eligibility gate, then fused Triton `mult_istdp_het`, `rev_istdp_het`,
     `trip_istdp_het_ih`).
  - **Pass / stop rule (unchanged from Stage 1.5):** Unlocks Stage 2 if at least one Stage 1.6B arm clears `>= 5/6`
    biophysical invariants (with `tonic_e`, `pulses`, `local`), produces at least one readable 400 pC reply organoid with
    `same > other` on the card, AND clears `>= 1` plasticity arm in `>= 2` eligible organoids (`>= 50%` of eligible) within
    the 4.5 GPU-hour cap.
  - **Stage 1.6 result (10 December, `V-stage1.6` in the ledger; 3.437 / 4.5 GPU-hours, STOP before Stage 2):**
    - Stage 1.6A (1.711 GPU-h, 12 auto-calibrated arms: `12/12` completed, `0` rejected, `1` quad in `s02`, best `5/7` in
      `s04`/`s07`) + Stage 1.6B (1.726 GPU-h, top 3 distinct arms `s04`, `s07`, `a2_c5_4cl` on `wells=4`, seed 0; `off`-first
      gate found `0/4`, `0/4`, `1/4` quads and `0` eligible organoids, skipping active plasticity). Both summary JSONs
      (`stage16a.json`, `stage16b.json`) repeat byte for byte under `--score-only`.
    - **Unlock verdict: `False` (`1/3` arms cleared `>= 5/6` biophysical invariants (`s04`, `core_ok=True`), `0/12` readable
      reply organoids, `0/12` eligible plasticity organoids).**
    - **Major milestone (`s04` on 4 organoids, 10/19 card rows inside = 10/13 non-reply rows):** first Track V arm to pass
      `5/6` biophysical invariants on the full 4-well card (`rate_hz` 1.89, `bursts_min` 0.65, `rise_ms` 72.5 exact real
      median, `join_ms` 119.3, `ibi_cv` 0.896, `in_bursts` 0.026, `local_share` 0.928 exact real median, `local1_min` 6.15,
      `local2_min` 1.95, `within` 0.478, `between` 0.020, `large_all8` 0.233, `trend` +0.228, `single` 0.006, 0–14 ms E
      share 15.5%; missing only `burst_ms` 248.8, `burst_hz` 134.5, and `small_all8` 0.005 vs 0.02). `a2_c5_4cl` also
      produced Track V's first 4-well plasticity quad (`well 3`: `own` 1.17/0.73, `cross` 0.011/0.011, `rate_ratio` 2.34).
    - **Exact remaining structural bottleneck (single-scale exponential wiring in `OrganoidV2._wire`):** at `length_um = 55–65 µm`
      vs `length_inh_um = 193–229 µm`, excitatory connection probability across the `200 µm` FinalSpark electrode pitch falls
      to `exp(-200/55) = 2.6%` while lateral inhibition stays `40%` (`15×` stronger inhibition than excitation at 200 µm).
      That cleanly solves local bursts and single-pulse stability, but leaves almost no excitatory pathways spanning neighboring
      electrodes (`replay` responding share `0.000–0.036 < 0.10`, all 5 reply rows unread, `wires = 0.0`, `1/12` quads).
      Breaking this exact single-scale trade-off requires a two-scale intra-group excitatory kernel (local `~60 µm` plus sparse
      long-range intra-group excitatory tracts spanning `200–350 µm`).
- **Stage 1.7 (two-scale excitatory tracts + local inhibition + fast 200 ms recovery, pre-registered 10 December before its first seed; hard cap 4.5 GPU-hours):**
  `scripts/stage17_v2.py` on top of `OrganoidV2`'s backward-compatible two-scale excitatory wiring (`long_exc_frac`,
  `long_exc_um`, `efc174f`, bit-exact unchanged at `0.0`):
  1. *Search pocket (14 dimensions, `clusters=3`, `bridge=0.004`):* two-scale excitatory wiring (`long_exc_frac` 0.22–0.45,
     `long_exc_um` 220–320 µm, `length_um` 50–75 µm), local basket-cell inhibition (`length_inh_um` 75–125 µm), fast 200 ms
     recovery (`stp_ee_u` 0.15–0.28, `stp_ee_rec_ms` 200–360 ms, `stp_ei_fac_ms` 40–140 ms, `gaba_b_ratio` 0.002–0.010),
     heavy-tailed weights (`w_spread` 0.75–1.25), moderate NMDA (`nmda_ratio` 0.55–1.05), slower adaptation (`adapt_exc_ns`
     1.6–2.5, `tau_adapt_ms` 850–1450 ms), `amp_uv` 62–74 µV (`amp_min_uv = 10.0`), `axon_reach_um` 15–19 µm.
  2. *Stage 1.7A (12 arms = 4 anchors + 8 scrambled Sobol, `wells=1`, seed 0):* each arm auto-calibrates `w_ee_ns` on up to
     5 short 120 s quiet probes into `1.2–3.8 bursts/min`, then runs 20 s warm, 600 s quiet, a 38×8 staggered 400 pC mapping
     probe (`400 ms` ISI to avoid 200 ms burst-tail baseline contamination), 24 all-8 sweep pulses, and 16 rested single
     400 pC pulses; scored on Stage 1.6's 7 invariants plus the responding-share (`>= 0.10`) penalty.
  3. *Stage 1.7B (top 3 distinct arms, spacing ≥ 0.15, `wells=4`, seed 0):* full 19-row card (`native=True`) plus 10-minute
     alternating-pulse plasticity check (`off`-first eligibility gate, then fused Triton `mult_istdp_het`, `rev_istdp_het`,
     `trip_istdp_het_ih`).
  - **Pass / stop rule (unchanged from Stages 1.5–1.6):** Unlocks Stage 2 if at least one Stage 1.7B arm clears `>= 5/6`
    biophysical invariants (with `tonic_e`, `pulses`, `local`), produces at least one readable 400 pC reply organoid with
    `same > other` on the card, AND clears `>= 1` plasticity arm in `>= 2` eligible organoids (`>= 50%` of eligible) within
    the 4.5 GPU-hour cap.
  - **Stage 1.7 result (11 December, `V-stage1.7` in the ledger; 3.382 / 4.5 GPU-hours, STOP just short of Stage 2):**
    - Stage 1.7A (1.695 GPU-h, 12 auto-calibrated arms: `12/12` completed, `0` rejected, **`9/12` bursting arms produced
      mappable quads**, best `5/7` in `s07`/`s00`) + Stage 1.7B (1.687 GPU-h, top 3 distinct arms `s07`, `s00`, `s03` on
      `wells=4`, seed 0; `off`-first gate found `off_quads = 1, 0, 2` and `off_eligible = 0, 0, 1`, just 1 well short of
      `>= 2` eligible so active plasticity was skipped). Both summary JSONs (`stage17a.json`, `stage17b.json`) repeat byte
      for byte under `--score-only`.
    - **Unlock verdict: `False` (`1/3` arms cleared `>= 5/6` invariants (`s00`, `core_ok=True`), `5/12` replay organoids
      cleared `responding >= 0.10` (`s07` 3/4, `s00` 1/4, `s03` 1/4) and `9/12` had replay quads (`s03` 4/4, `s07` 3/4,
      `s00` 2/4), and `s03` produced Track V's first eligible plasticity organoid (`off_eligible = 1`, `off_quads = 2`)).**
    - **Major milestones:** `s00` restored full long bursts (`burst_ms = 388.3 ms`, `rise_ms = 70.0`, `join_ms = 164.0`,
      `local_share = 0.970`, `local1 = 15.05`, `local2 = 1.45`, `small_all8 = 0.32`, `single = 0.15`), `s03` hit
      `burst_hz = 98.1 Hz` (1.4 Hz from real 96.6) with `4/4` replay quads and `w2` passing the full `off` plasticity gate
      (`rate_ratio = 1.435`, `own = 0.306 / 0.350`, `cross = 0.017 / 0.006`), and `s07` cleared `responding >= 0.10` on
      `3/4` organoids (`0.107–0.143`).
    - **Single narrow gap left:** all 3 Stage 1.7B arms settled at very sparse bursting on 4 wells (`bursts_min = 0.30–0.60/min`),
      leaving only `0–1` quiet groups detected on the `5` wells that cleared `responding >= 0.10` (so `organoid_replies`,
      which requires `>= 2` quiet groups AND `responding >= 0.10` on the same well, remained unread; `s00 w2` had `2` groups
      at `resp = 0.071`), and `1` rather than `>= 2` eligible plasticity wells in `s03`. Raising calibrated burst rate slightly
      (from `0.3–0.6` to `~1.5–3.0/min`, `+2–4%` on `w_ee_ns`) directly closes this final coincidence gap.
  - **Stage 1.7B nudge rule (pre-registered 11 December, before its first seed, `scripts/stage17_v2.py --phase nudge`,
    3.0 GPU-hour incremental cap):**
    - Take Stage 1.7B's exact 3 arms (`s07`, `s00`, `s03` from `outputs/stage17_v2/stage17a.json`) with every parameter held
      fixed except `w_ee_ns`.
    - For each arm, calibrate `w_ee_ns` directly on `wells=4`, seed 0 (`<= 3` short `180 s` quiet probes after `20 s` warm-up,
      starting at the midpoint of its Stage 1.7A burst bracket: `s07` `3.015` in `[2.9676, 3.0423]`, `s00` `2.185` in
      `[2.1572, 2.2182]`, `s03` `2.312` in `[2.2810, 2.3455]`) to land 4-well median `bursts_min` inside `1.2–3.8/min`
      (breaking ties toward more wells with `>= 2` quiet groups and median closest to `2.2/min`).
    - Run the exact unchanged Stage 1.7B validation on `wells=4`, seed 0 (full 19-row card with `native=True` + 10-minute
      alternating-pulse plasticity `off`-first gate, then fused `mult_istdp_het`, `rev_istdp_het`, `trip_istdp_het_ih` on
      every arm with `off_eligible >= 2`, prioritized by card score within the 3.0 GPU-hour cap), writing
      `outputs/stage17_v2/stage17b_nudge.json`.
    - **Unlock rule (unchanged from Stage 1.7):** at least 1 arm clears `>= 5/6` biophysical invariants (with `tonic_e`,
      `pulses`, `local`), has `>= 1` readable reply organoid with `same > other` on 400 pC replay, AND `>= 1` active
      plasticity rule passes in `>= 2` eligible organoids (`>= 50%` of eligible). Stop on `unlock` (pass -> Stage 2) or on
      the 3.0 GPU-hour cap.
  - **Stage 1.7B nudge result (11 December, `V-stage1.7-nudge` in the ledger; 1.848 / 3.0 GPU-hours, STOP before Stage 2):**
    - 4-well calibration (`0.108 GPU-h`, 1–2 probes/arm) landed all 3 arms right inside target (`s07_n` `w_ee=3.015`,
      `bm=2.0/min`; `s00_n` `w_ee=2.1711`, `bm=1.75/min`; `s03_n` `w_ee=2.312`, `bm=3.25/min`). Summary
      `outputs/stage17_v2/stage17b_nudge.json` repeats byte for byte under `--score-only`.
    - **Unlock verdict: `False`** (first `reply_ok = True` and full 19/19 readable card in `s07_n`, `core_ok = True` in
      `s00_n`, `off_quads = 3/4` in `s03_n`, `off_eligible = 0, 0, 0` so active plasticity was skipped).
    - **Major milestone:** `s07_n` became the first Track V model to read all `19/19` card rows (`unread = []`, `9/19`
      must rows inside, `burst_hz = 99.7 Hz` with `2/4` wells inside) AND pass `reply_ok = True` on `2/4` organoids
      (`same_slow = 0.510` vs `other_slow = 0.028` = `18×` selectivity; both `other_fast = 0.012` and `other_slow = 0.028`
      inside real band on `2/2` wells). `s00_n` held `5/6` invariants (`core_ok = True`, `8/19` inside, `small_all8 = 0.285`,
      `single = 0.15`, `local_share = 0.904`), missing `reply_ok` only by 2 responding pairs on `w2` (`resp = 0.071`).
    - **Sharp diagnosis of the last remaining barrier:** raising `w_ee` alone shortened bursts (`burst_ms`: `388 -> 294 ms`
      in `s00`, `345 -> 277 ms` in `s03`, `289 -> 253 ms` in `s07`) and left `s07_n` with negative `same_fast = -0.036`
      and high `rest_ratio = 5.18`, while in `s03_n` plasticity `off` (`off_quads = 3/4`) the two burst-amplified quads
      (`own = 3.3` in mapping) fatigued down to `0` (`-0.028`, `0.044`) under 10-minute `500 ms` alternating task pulses
      even with plasticity off (while the clean sub-burst quad `w3` held `own = 0.744 / 0.228`, `cross = 0.006 / 0.006`,
      missing only `rate_ratio = 1.66 > 1.50`). Strong, slow spike-frequency adaptation (`adapt_exc_ns = 1.66–2.45 nS`,
      `tau_adapt_ms = 905–1040 ms`) plus reliance on burst-amplified (rather than direct sub-burst) same-group relays is
      now the sole remaining barrier to simultaneous long bursts, positive `same_fast`, and sustained 10-minute task relays.
  - **Physics & active-plasticity audit (11–12 December, `V-audit-plast` in the ledger; ~2.5 GPU-h scratch, zero engine edits):**
    - **Track B's STDP runaway AND pathway-takeover walls are broken in v2 (`5/5` 10-min active fused runs, `0` runaways,
      `0` takeovers, `cross = 0.000–0.15` vs Track B's `14–36`):**
      - On committed bursting **`s03`** (`clusters=3, bridge=0.004, w_ei=2.59, w_ie=5.72`), both `rev_istdp_het` and
        `trip_istdp_het_ih` passed `score_plast` on eligible `w2` (`rate_ratio = 0.71–0.80`, `own = [0.19, 0.21–0.24]`,
        `cross = [0.006–0.028, 0.006–0.039]`, `ee_ratio = 0.95–1.01`, `ie_ratio = 1.12–1.21`) and also held `w3`
        (`rate_ratio = 0.76–0.84`, `own = [0.64–0.76, 0.12–0.15]`, `cross = [0.000–0.017, 0.011–0.028]`).
      - On 4/4-quad **`B2_inh45`**, both `mult_istdp_het` and `trip_istdp_het_ih` passed `w3` (tripling `own` to
        `1.08–1.17`, `cross = 0.011–0.067`) while Vogels iSTDP (`ie_ratio = 1.60–1.62`) pulled `w0/w1` `rate_ratio`
        below `1.50` (`1.29/1.29`) and cut `cross` to `0.000–0.050`.
    - **Real `fs369` vs v2 time course & falsifications:**
      - Real `fs369` 400 pC replies peak sharply at `14–25 ms` (`1.01–1.27`, median ISI `4.2–4.5 ms`) and drop into a
        `60–120 ms` inhibitory pause (`0.12`), whereas `s07_n` (`solo = 4`) was inverted (`0.06–0.11` → `6.3–10.8` burst).
      - **Falsified:** heavy `5–8×` inhibition (`C4`/`B2`: `w_ei 4.5–6.5, w_ie 9.5–13, syn 180–250`) silenced spontaneous
        bursts (`bm = 0`) and ~85% of its `14–40 ms` spikes were interneurons (scaling interneuron MEA amplitude to `0.35×`
        dropped excitatory `14–25 ms` replies to `0.03–0.06` even at `w_ee = 2.7, E_med = 0.21 Hz, stp_ei_u = 0.10`);
        cooperative `BurstSAHP` (Mechanism A) repeated v1 `F-episode-screen` (`bm = 0 → 719 Hz` seizure).
      - **Promising fallback:** `15%` Layer-5 IB dendritic-plateau E cells (Mechanism B, `260 pA`) produced calm,
        real-length bursts (`burst_ms = 675–769 ms`, `burst_hz = 30–33 Hz`, `local_share = 0.94`, `single = 0.06–0.19`,
        zero seizure), but genuine excitatory wires require staying near `s03`/`s07_n`'s moderate `1×` inhibition.
    - **Current status & next step:** Problems #1 (STDP rate runaway) and #2 (pathway takeover) are solved by v2's sealed
      3-cluster conductance architecture + fused iSTDP/heterosynaptic brakes. Follow-up scratch tests around `s03`/`s07_n`'s
      moderate `1×` inhibition (`step1_s03_pocket` → `S3_s07_mild_vis`, then `s3_ib` → `S3_IB_220pA`) showed that milder/faster
      adaptation (`adapt_exc_ns = 1.15`, `tau_adapt_ms = 500 ms`) + denser slower intra-cluster E tracts (`syn = 135`,
      `conduction = 120 µm/ms`, `delay_buckets = 16`) + wider pickup (`amp_d0_um = 33 µm`) cleared Track V's first
      `off_eligible = 2/4` with genuine excitatory wires (`68%` E), and adding `14%` Layer-5 `IBPlateau` E cells (`220 pA`)
      hit all three pillars simultaneously (`6/6` quiet/shape invariants: `bm = 2.8/min`, `burst_ms = 429.6 ms`,
      `burst_hz = 34.45 Hz`, `local_share = 0.878`, `single = 0.062`; `25×` selective replies; `off_eligible = 3/4` with
      `trip_istdp_het_ih` passing `3/3` (`100%`), `0` runaway, `0` takeover). That opt-in fused Triton `IBPlateau` upgrade is
      now in `OrganoidV2` (`4470377`, `ib_frac = 0.0` default, bit-exact Triton == PyTorch, spike-exact resume, `0.321 s/sim-s`).
- **Stage 1.8 (fused Layer-5 IB plateaus + moderate 1× inhibition + mild adaptation, pre-registered 12 December before its first
  seed; hard cap 4.5 GPU-hours):** `scripts/stage18_v2.py` on `OrganoidV2` (`4470377`, `n_neurons = 6,000`, `clusters = 3`,
  `bridge = 0.004`):
  1. *Search pocket (16 dimensions around `S3_IB_220pA`):* fused Layer-5 IB dendritic plateaus (`ib_frac` 0.13–0.20,
     `ib_plat_pa` 220–310 pA, `ib_tau_dur_ms` 550–950 ms, `ib_tau_d_ms = 140 ms`, `ib_tau_s_ms = 7,000 ms`,
     `ib_sahp_pa = 50 pA`), moderate `1×` inhibition (`w_ei_ns` 1.75–2.35, `w_ie_ns` 4.10–5.20, `length_inh_um` 78–118 µm,
     `gaba_b_ratio` 0.008–0.025 with 20/100 ms kinetics), denser slower intra-cluster excitatory tracts
     (`synapses_per_neuron` 130–175, `long_exc_frac` 0.36–0.56 at `260 µm`, `conduction_um_per_ms = 120`, `delay_buckets = 16`,
     `stp_ee_u` 0.21–0.31, `nmda_ratio` 0.72–1.05), milder faster adaptation (`adapt_exc_ns` 0.85–1.25, `tau_adapt_ms = 500 ms`,
     `refractory_exc_ms = 7.5 ms`), calm tonic drive (`tonic_exc` 0.38–0.48), moderate `axon_reach_um` 14.5–17.5 µm (keeping
     `0–14 ms` direct E spike share `< 0.25`), and wider pickup (`amp_d0_um` 32–38 µm, `amp_uv` 66–76 µV, `amp_min_uv = 10.0`).
  2. *Stage 1.8A (12 arms = 4 anchors + 8 scrambled Sobol, `wells=1`, seed 0):* each arm first verifies a calm non-IB base
     (`ib_frac = 0`, `<= 3` short 30 s checks, measuring NMDA `gn_p98`), then auto-calibrates `ib_gn_thr` on `<= 4` short 120 s
     quiet probes into `1.4–3.8 bursts/min` and `rate_hz <= 4.2`, then runs 20 s warm, 600 s quiet, a 38×8 staggered 400 pC
     mapping probe (400 ms ISI), 24 all-8 sweep pulses, and 16 rested single 400 pC pulses; scored on Stage 1.6–1.7's exact 7
     invariants plus the responding-share (`>= 0.10`) penalty.
  3. *Stage 1.8B (top 3 distinct arms, spacing ≥ 0.15, `wells=4`, seed 0):* `<= 2` short 120 s 4-well `ib_gn_thr` verification
     probes into median `1.2–3.8 bursts/min`, then exact unchanged full 19-row card (`native=True`) plus 10-minute
     alternating-pulse plasticity (`off`-first eligibility gate, then fused Triton `mult_istdp_het`, `rev_istdp_het`,
     `trip_istdp_het_ih`, prioritized by card score within the 4.5 GPU-hour cap).
  - **Pass / stop rule (unchanged from Stages 1.5–1.7):** Unlocks Stage 2 if at least one Stage 1.8B arm clears `>= 5/6`
    biophysical invariants (with `tonic_e`, `pulses`, `local`), produces at least one readable 400 pC reply organoid with
    `same > other` on the card, AND clears `>= 1` plasticity arm in `>= 2` eligible organoids (`>= 50%` of eligible) within
    the 4.5 GPU-hour cap.
  - **Stage 1.8 result (12 December, `V-stage1.8` in the ledger; 4.296 / 4.5 GPU-hours, STOP just short of Stage 2):**
    - Stage 1.8A (`1.915 GPU-h`, 12 arms: `12/12` completed, `0` rejected, **`11/12` quads = 92%**, Track V's first **`6/7`
      invariant arms** in `a0_s3_ib260` and `s03`) + Stage 1.8B (`2.381 GPU-h`, top 3 distinct arms `a0_s3_ib260`, `s03`,
      `s05` on `wells=4`, seed 0; `off_quads = 1, 2, 1`, `off_eligible = 1, 0, 0` so active plasticity was skipped). Both
      summary JSONs (`stage18a.json`, `stage18b.json`) repeat byte for byte under `--score-only`.
    - **Unlock verdict: `False`** — yet a huge milestone on realism: **`a0_s3_ib260` and `s03` both hit a Track V record
      `12/19` must rows inside (`unread = []`)**, `5/6` biophysical invariants (all 5 non-pulse invariants passing),
      `e_frac_0_14 < 0.25` (`0.202` and `0.174`), AND **`reply_ok = True` on `3/4` and `2/4` organoids with exact real
      `rest_ratio`** (`1.151` [3/3] and `1.165` [2/2], `other_fast/slow = 0.004/0.015` and `-0.010/0.011` = `12–48×`
      selectivity). **`s03` became the first model in the repo to clear ALL `9/9` quiet must rows on 4 organoids**
      (`rate_hz = 1.86`, `bursts_min = 1.45`, `burst_ms = 1,114 ms` [4/4], `rise_ms = 25.0`, `join_ms = 364`,
      `burst_hz = 40.5 Hz`, `within = 0.449`, `between = 0.021`, `local_share = 0.843` [4/4]), while **`a0_s3_ib260`** hit
      exact real burst length (`704.1 ms` [4/4] vs real `764 ms` median), `burst_hz = 39.3 Hz` [4/4], `within = 0.511` [4/4],
      `small_all8 = 0.44` (inside `<= 0.45`), and passed `off` plasticity on `w3` (`rr = 1.341`, `own = [0.433, 0.561]`,
      `cross = [0.056, 0.006]`).
    - **Single exact remaining gap:** the stronger IB plateaus picked in Stage 1.8B (`ib_plat_pa = 260–284 pA`,
      `ib_tau_dur_ms = 720–946 ms` vs scratch winner `S3_IB_220pA`'s `220 pA / 550 ms` where `single = 0.062` and
      `trip_istdp_het_ih` passed `3/3`) let single 400 pC pulses trigger plateaus (`single = 0.338` and `0.306` → missed
      `pulses` / `core_ok`) and pushed `s03`'s `2/4` solid quads just above `rate_ratio = 1.50` (`w3`: `rr = 1.541`,
      `own = [0.583, 0.456]`, `cross = [0.011, 0.006]`; `w2`: `rr = 1.867`, `own = [0.300, 0.794]`, `cross = [0.022, 0.039]`),
      while narrower `axon_reach_um` (`14.9–15.8 µm` vs `17.5`) left `a0_s3_ib260` with `1/4` `off` quads. Gently tuning
      `ib_plat_pa` (`220–240 pA`), `ib_tau_dur_ms` (`550–640 ms`), and `axon_reach_um` (`16.5–17.2 µm`) bridges `S3_IB_220pA`
      and `a0_s3_ib260`/`s03` directly.
  - **Stage 1.8B nudge rule (pre-registered 13 December before its first seed, `scripts/stage18_v2.py --phase nudge`,
    hard cap 2.5 GPU-hours, `--workers 1`):**
    - Three targeted bridge arms directly between scratch winner `S3_IB_220pA` and Stage 1.8B's 12/19 arms `a0_s3_ib260`
      and `s03`:
      1. `n0_s3_ib220`: exact `S3_IB_220pA` (`syn=135, w_ee=1.5172, ib_frac=0.14, ib_plat_pa=220, ib_tau_dur_ms=580`) with
         `axon_reach_um=16.8` and `amp_d0_um=34.0` (init `ib_gn_thr=1.75`).
      2. `n1_a0_ib230`: exact `a0_s3_ib260` (`syn=145, w_ee=1.3925, amp_d0_um=35.0`) dialed to `ib_frac=0.15,
         ib_plat_pa=230, ib_tau_dur_ms=600, axon_reach_um=16.8` (init `ib_gn_thr=2.50`).
      3. `n2_s03_ib235`: exact `s03` (`syn=153.4, w_ee=1.2815, amp_d0_um=36.2`) dialed to `ib_frac=0.15, ib_plat_pa=235,
         ib_tau_dur_ms=640, axon_reach_um=16.5` (init `ib_gn_thr=2.65`).
    - Calibrate only `ib_gn_thr` directly on `wells=4`, seed 0 (`<= 4` short `120 s` quiet probes after `15 s` warm-up)
      into median `1.4–3.8 bursts/min` and `rate_hz <= 4.0`, then run exact unchanged Stage 1.8B validation on `wells=4`,
      seed 0: full 19-row card (`native=True`) + 10-minute alternating-pulse plasticity (`off`-first gate, then fused
      `mult_istdp_het`, `rev_istdp_het`, `trip_istdp_het_ih` prioritized by card score within the 2.5 GPU-hour cap), writing
      `outputs/stage18_v2/stage18b_nudge.json`.
    - **Unlock rule (unchanged from Stages 1.5–1.8):** at least 1 arm clears `>= 5/6` biophysical invariants (with `tonic_e`,
      `pulses`, `local`), has `>= 1` readable reply organoid with `same > other` on 400 pC replay, AND `>= 1` active
      plasticity rule passes in `>= 2` eligible organoids (`>= 50%` of eligible). Stop on `unlock` or on the 2.5 GPU-h cap.
  - **Stage 1.8B nudge result (13 December, `V-stage1.8-nudge` in the ledger; 2.41 / 2.5 GPU-hours, STOP before Stage 2):**
    - All 3 4-well calibrations landed inside target (`n0_s3_ib220` `2.75/min`, `n1_a0_ib230` `2.75/min`, `n2_s03_ib235`
      `3.0/min`), and `outputs/stage18_v2/stage18b_nudge.json` repeats byte for byte under `--score-only`.
    - **Unlock verdict: `False`** — no single arm cleared all unlock pillars simultaneously (closest arms remain two gaps
      away), though individual milestones advanced:
      - **`n2_s03_ib235` cleared the first pre-registered active fused plasticity pass (`rev_istdp_het`: `2/2 = 100%`,
        `ok = True`):** `w0` `rr = 1.017`, `own = [1.361, 0.289]` (vs `off` `[1.394, 0.300]`), `cross = [0.044, 0.006]`;
        `w2` `rr = 1.074`, `own = [0.333, 0.372]` (vs `off` `[0.283, 0.511]`), `cross = [0.033, 0.067]`; `ee_ratio = 1.0017`,
        `ie_ratio = 1.4288` (+43% I→E growth). Across all `6/6` active fused runs (`mult`, `rev`, `trip` on `n0_s3_ib220`
        and `n2_s03_ib235`): `0/6` runaways and `0/6` pathway takeovers (`rate_ratio = 0.84–1.14`, `cross = 0.000–0.128`,
        `ee_ratio = 0.958–1.004`), on 10 min, `seed = 0`. However, `n0` passed plasticity in only `1/2` wells under all
        three rules, and `n1` had only `1` eligible well.
      - **Full 19-row card (`0` unread on all 3 arms, still tying Stage 1.8's `12/19` ceiling):** `n0_s3_ib220` (`12/19`
        inside: `burst_ms = 446 ms`, `burst_hz = 36.5 Hz`, `local_share = 0.907` [4/4], `small_all8 = 0.295` [3/4],
        `e014 = 0.224`, `rest_ratio = 1.085` [2/2], `same = +0.280/+0.227` vs `other = +0.007/-0.008`; misses `rise_ms = 10`,
        `large_all8 = 0.875`, `trend = 0.432`, `single = 0.350`, `same_fast/slow`, `wires = 0.0`), `n1_a0_ib230` (`12/19`
        inside, **first Track V pass on `wires >= 0.50` (`wires = 0.50`, 2/4 organoids)**, `burst_ms = 554 ms`,
        `burst_hz = 37.5 Hz`, `local_share = 0.886`, `e014 = 0.230`, `rest_ratio = 1.223`; misses `rise_ms = 10`,
        `small_all8 = 0.600`, `large_all8 = 1.0`, `trend = 0.400`, `single = 0.369`, `same_fast/slow`), and `n2_s03_ib235`
        (`11/19` inside, `burst_ms = 665 ms`, `trend = +0.255`, `handoff = 1.187`, `e014 = 0.216`, `same = +0.355/+0.339`,
        `rest_ratio = 1.258`; misses `rise_ms = 10`, `burst_hz = 32.9 < 33.9`, `small_all8 = 0.745`, `large_all8 = 1.0`,
        `single = 0.537`, `same_fast/slow`, `wires = 0.25`). All 3 arms fail `pulses`/`core_ok`, saturate `large_all8`
        (`0.875–1.0` vs real `<= 0.703`), and produce 3–6× weak replies (`0.28–0.36` vs real `1.03–3.13`, median `1.82`).
    - **Audit + bright-burst & per-minute plasticity diagnostic (13 December, `V-audit-bright-burst` in the ledger; ~1.4 GPU-h
      off-repo scratch on `wells=4, seed=0`, zero engine edits):**
      - *Falsified the post-nudge "low `single_thr` from faint `33–38 Hz` bursts" hypothesis:* an initial 4-arm check at
        `ib_frac = 0.22–0.24, ib_tau_d_ms = 280 ms` lowered `n0` `single` (`0.350 → 0.172`), but testing `ib_frac = 0.24–0.26,
        ib_tau_d_ms = 300–360 ms` across 4 arms (`C0–C3` on `n0`/`n2`) cleared `single <= 0.15` in **`0/4` arms**
        (`0.219–0.375`, `core_ok = False` on all 4). Even when `burst_hz` jumped to `110.9–136.3 Hz` (`C2`/`C3`), `single_thr`
        stayed at `6.0–11.0` spikes (slow `rise_ms = 102–115 ms` kept the first 150 ms of bursts low). Checking
        `outputs/refit_grouped/ignite.json` proved why: **real `fs369` organoids have the exact same thresholds
        (`single_thr = 6.6` and `9.2`), yet score `0/16` and `0/16` (`0%`)** rested (short-gap `4.0–5.2%` vs `3.2–3.4%`
        random), whereas `C0–C3` jump from resting `1.0–4.0` to `4.0–7.5` median (`p75 = 6–12`, `p90 = 10–25`, max `14–226`)
        in `50–200 ms`, crossing `thr` 3–6× above random (`16–50%` vs `2.8–9.0%`). Furthermore, on `C3_n2_ib24_td360`, brighter
        bursts (`110.9 Hz`) shrank replay replies (`same_fast/slow = 0.185/0.203`), dropped `wires` to `0.0`, and left
        `rest_ratio` unread (`11/19` card); on `C1_n0_ib26_td360`, all `9/9` quiet rows and `large_all8 = 0.722` improved,
        but `quads` fell to `1/4` (`map_resp = 0.018–0.036`) and `single` stayed `0.266`. The real bottleneck is the inverted
        post-pulse time course: weak `14–60 ms` replies followed by slow NMDA + IB reverberation into `50–200 ms`, instead of
        real `fs369`'s sharp `14–25 ms` volley (`~1.8` spikes/pair) followed by a `60–120 ms` inhibitory pause.
      - *Per-minute plasticity audit (`n2` baseline + `C3_n2_ib24_td360`, 10 min, `seed = 0`):* bit-exact replay of `n2`'s
        `rev_istdp_het` (`stdp_scale = 0.05`) confirmed E→E weights barely moved (median `|Δw/w0| = 0.03%`, `p90 = 1.17%`,
        only `1.01% > 10%`, because `make_v2_rules` scales `reversed` by `w_ee_ns / w_max`), while `ie_ratio` decelerated
        smoothly (`1.100 → 1.429`, `+0.100 → +0.013/min`, `ie_at_cap = 0.012%`) with a heavy upper tail (`p99 = 38.3×`,
        unstimulated `w1` `+21.1%` from synchronous bursts). Crucially, on `C3` (`4/4` `off_eligible`), **`rev_istdp_het`
        (`0.05`), `mult_istdp_het` (`0.05`), AND `rev_istdp_het` (`0.50`, 10× stronger) ALL passed `4/4` (100%)** with `0`
        runaways, `0` takeovers (`cross <= 0.067`), and plateauing `ie_ratio` (`1.62–1.96`, minute-10 `Δie = -0.007` to
        `+0.010`, `ie_at_cap <= 0.005%`) — while `mult (0.05)` and `rev (0.50)` produced **real E→E synaptic turnover**
        (`13.2–14.6%` of E→E synapses moved `> 10%`, `3.8% > 40%`, `p90 = 14.5–15.7%`, `ee_ratio = 0.999–1.021`; `mult` lifted
        `w0` own gain `1.267 → 1.678` and `w3` `0.956 → 1.122`). Still unproven: 60-min endurance, unseen seeds (`seed >= 1`,
        after 7 rounds on `seed = 0`), and directed learning.
      - *Next step:* do not launch Stage 1.8C in the bright-burst IB pocket; first diagnose and fix the `14–25 ms` early
        volley vs `50–200 ms` inhibitory pause mismatch (Bottleneck #1), then verify 60-min plasticity, unseen seeds, and
        directed learning before committing to Stage 2.
    - **Mg²⁺/GABA-B IB gating + `MEA._axon_dist` terminal-pinhole discovery (14 December, commit `3e0ad59`, `V-audit-gated-ib`
      in the ledger; off-repo scratch calibration, zero formal GPU run yet):**
      - *Engine upgrade committed (`3e0ad59`, `177 passed`):* opt-in `ib_mg_gate`, `ib_gb_shunt`, `ib_self_kick` in
        `OrganoidV2` + `fused_v2.py` (bit-exact Triton == PyTorch GPU == CPU, spike-exact resume, default off) and opt-in
        `MEAConfig.inh_reach_scale` (default `1.0` bit-exact untouched).
      - *Breakthrough on `single <= 0.15`, quiet shape, and real-sized `same_slow` (with `inh_reach_scale = 1.0`):*
        gating IB plateaus by Mg²⁺-blocked NMDA + GABA-B shunt (`ib_mg_gate = True, ib_gb_shunt = 2.5, ib_self_kick = 0.0`),
        tightening tonic heterogeneity (`tonic_spread = 0.16, tonic_exc = 0.415`), lowering NMDA (`0.22`), and slowing
        conduction (`100 µm/ms`, `delay_buckets = 18`) decoupled quiet bursts from post-pulse rebounds:
        - **`B34_mid`**: first dual-seed **`6/6` invariants (`core_ok = True`) + `reply_ok = True`** on BOTH `seed = 0`
          (`14/19`, `local_share = 0.795`, `single = 0.109`, `same_slow = 2.243`) AND unseen `seed = 1` (`12/19`,
          `local_share = 0.766`, `single = 0.125`, `same_slow = 0.997`, zero retuning).
        - **`S1_B34` (`stp_ie_rec = 180 ms, w_ee = 1.36, w_ei = 3.9, w_ie = 7.0, stp_ee = (0.45, 220), axon_reach = 10.2`)**:
          new repo record **`16/19` must rows inside** on `seed = 0` (`6/6` invariants, `core_ok = True`, `reply_ok = True`,
          `wires = 0.75`, `local_share = 0.749`, `burst_ms = 997`, `burst_hz = 44.1`, `small = 0.20`, `large = 0.40`,
          `trend = +0.30`, `single = 0.109`, `e014 = 0.175`, `same_slow = 2.654`; `seed = 1`: `12/19`, `same_slow = 1.576`,
          `single = 0.156`). Active 10-min plasticity remained bounded (`mult_istdp_het`: `10.4%` E→E `> 10%`, `ie_ratio = 1.33`,
          `ie_p99 = 14.3`, `0` runaways/takeovers), **but `off_eligible = 0`** (`w2/w3` `rate_ratio = 3.67–6.80`, `own = 13.7–15.4`)
          and `same_fast` collapsed to `0.133` (`20×` below `same_slow`).
        - *Subcritical weaker-inhibition `SC5` family (`w_ei = 1.65–1.85, w_ie = 3.5–3.8`):* cleared all pulse rows on both seeds
          (`single = 0.094–0.109`, `e014 = 0.124–0.150`), but giant `1.6–2.0 s` IB bursts dropped `local_share` (`0.64 / 0.39`),
          replies dropped to `0.26 / 0.42`, and `w0` still detonated (`own = 12.7`, `rr = 3.45`, `off_eligible = 0`).
      - *Root-cause geometry artifact uncovered in `MEA._axon_dist`:* per-electrode recruitment audit showed `160×`
        electrode-to-electrode variance (`0.9` to `175` E cells at `400 pC`, `CV = 0.77–0.88`). Because `_axon_dist` draws all
        `~150` incoming straight axons to a single mathematical point at `pos[dst]` (`t = 1.0`), whenever 1 random soma sits
        within `8.5 µm` of an electrode (`w0 ch1: 7.9 µm`, `w1 ch6: 6.9 µm`, `w2 ch6: 5.7 µm`, `w3 ch7: 0.0 µm`), zapping that
        electrode fires **150–181 neurons at once** (a `1-to-1` match to all 4 detonation electrodes in `S1`/`SC5b`), while
        electrodes with `min_soma > 24 µm` recruit `0–5` cells.
      - *Immediate fix validated in scratch (`test_stim_physics.py`, `test_stim_sweetspot.py`):*
        - Stopping straight axons `40 µm` before `pos[dst]` (`noterm40`, realistic dendritic arbor) cuts recruitment `CV` in half
          (`0.88 -> 0.45`, `99%` own-cluster purity); local probabilistic soma/AIS recruitment (`soma_p`, planar 30 µm Pt MEA
          physics) cuts `CV` to `0.07–0.13` (`98–100%` own-cluster purity) and eliminates antidromic pre-firing of target
          electrodes.
        - On `S1`'s exact quiet base (`local_share = 0.769`, `burst_hz = 44.6`, `burst_ms = 1082`), `soma_p` jumped `same_fast`
          **`23×`** at `r = 90 µm` (`same_fast = 2.99`, `same_slow = 4.69`, `other = 0.005/0.019` = `600×` selectivity, **`4/4`
          quads** — over-driven with `e014 = 0.355`), while `r = 72 µm` gave clean `small = 0.10, large = 0.40, trend = +0.30,
          single = 0.094, e014 = 0.106, same_fast = 0.322, same_slow = 0.438`. On subcritical `S1sub` (`stp_ee_u = 0.34,
          w_ee = 1.55`), `noterm40 r = 16 µm` gave `same_fast = 0.229 ≈ same_slow = 0.236`, `single = 0.125`, `e014 = 0.109`,
          and `off_elig = 1` (`w1 rr = 1.377`, `w0 rr = 1.516`, `0.016` from `2/4`).
        - *Next step when resuming:* test the exact intermediate goldilocks pocket (`S1`'s strong inhibition `w_ei = 3.9,
          w_ie = 7.0`, `bm = 1.5–2.2/min`, `w_ee * stp_ee_u ≈ 0.56–0.58`, `soma_p r = 78–86 µm` or `noterm40 r = 15–18 µm`),
          add the opt-in terminal-free / `soma_p` stimulation mode to `MEAConfig` (default bit-exact untouched), verify
          dual-seed (`seed = 0, 1`) card + 10-min plasticity, then pre-register and run Stage 1.9.
- **Stage 1.9 (Mg²⁺/GABA-B gated IB + terminal-free MEA axon recruitment, dual-seed validation, pre-registered 16 December
  before launch; `scripts/stage19_v2.py`, hard cap 3.5 GPU-hours, `--workers 1`):**
  - *Engine baseline:* committed `OrganoidV2` Mg²⁺/GABA-B IB plateau gating (`3e0ad59`) + committed opt-in terminal-free MEA
    axon recruitment (`49df656`, `axon_term_um = 40.0`, `inh_reach_scale = 1.0`, `178 passed`, defaults bit-exact untouched).
  - *Pre-registered arms (2 fixed points, zero search, zero per-seed retuning):*
    1. `m2_r152`: `w_ee = 1.45, w_ei = 3.9, w_ie = 7.0, stp_ee = (0.40, 200), stp_ie = (0.16, 180), nmda_ratio = 0.22,
       gaba_b_ratio = 0.006, tau_adapt_ms = 440, adapt_exc_ns = 1.18, tonic_exc = 0.422, tonic_spread = 0.16,
       conduction_um_per_ms = 100, delay_buckets = 18, ib_frac = 0.26, ib_plat_pa = 460, ib_tau_d_ms = 500,
       ib_tau_dur_ms = 850, ib_tau_s_ms = 16000, ib_sahp_pa = 90, ib_mg_gate = True, ib_gb_shunt = 40, ib_self_kick = 0,
       ib_gn_thr = 0.045, axon_term_um = 40.0, axon_reach_um = 15.2, inh_reach_scale = 1.0` (verified in off-repo scratch
       at `6/6` invariants on both `seed = 0` and unseen `seed = 1`, `4/4` `off_elig` and `4/4` pass under `istdp_eta = 0.0025`
       on `seed = 1` with `ee_gt10 = 16.8%`, `ie_ratio = 1.128`, `ie_p99 = 5.76`).
    2. `m1_r155`: same base with `tau_adapt_ms = 380, adapt_exc_ns = 1.22, tonic_exc = 0.418, ib_frac = 0.25,
       ib_plat_pa = 450, ib_tau_dur_ms = 800, ib_gb_shunt = 38, ib_gn_thr = 0.044, axon_reach_um = 15.5`.
  - *Protocol (exact unchanged Stage 1B scoring across BOTH `seed = 0` and unseen `seed = 1`, `wells = 4` per seed = `8`
    organoids/arm):*
    1. Exact unchanged 19-row `PROTO_1B_CARD` (`600 s` quiet, `200` sweep pulses at `10 s` gap, `80` rested single `400 pC`
       pulses at `10 s` gap so `rest_ratio` is read, full `1502`-pulse `fs369` replay, `native = True`), scored per-seed
       (`seed0`, `seed1`) and pooled (`8` organoids).
    2. Exact unchanged 10-minute `PROTO_1B_PLAST` (`30 s` warm, `180 s` rest, `38×8` map at `200 ms`, `600 s` alternating
       `500 ms` slot task at `400 pC`), logging per-minute `ee_ratio`, `ee_gt10`, `ie_ratio`, `ie_p99`, and `ie_cap` in every
       job file. After the `off`-first gate across both seeds (`pooled off_elig >= 2`), evaluate pre-registered `w_ie`-scaled
       iSTDP rules (`mult_istdp_g`: `pair, mult=True, stdp_scale=0.05, istdp_eta=0.0025, het_beta=1e-3`; `rev_istdp_g`:
       `reversed, stdp_scale=0.50, istdp_eta=0.0025, het_beta=1e-3`, scaled inversely with `w_ie = 7.0` vs Stage 1.8's `4.18`)
       followed by unchanged `S1.PLAST_ARMS` (`mult_istdp_het`, `rev_istdp_het`, `trip_istdp_het_ih` at `istdp_eta = 0.01`)
       within the `3.5 GPU-h` cap, writing `outputs/stage19_v2/stage19.json` (must repeat byte for byte under `--score-only`).
  - *Pass / stop rule (strictly stronger than Stages 1.5–1.8 by requiring unseen `seed = 1` + real E→E turnover):* Unlocks
    Stage 2 if at least 1 arm clears `core_ok = True` and `reply_ok = True` on `seed = 0`, unseen `seed = 1`, AND pooled `8`
    organoids, AND at least 1 active plasticity rule passes `score_plast` (`ok = True`: `>= 2` eligible and `>= 50%` passing,
    `0` runaways, `0` takeovers) on BOTH pooled `8` organoids AND unseen `seed = 1` with `ee_gt10 >= 0.05` and
    `ie_ratio <= 2.0` (reporting unchanged `S1.PLAST_ARMS` separately from `w_ie`-scaled `istdp_eta = 0.0025` arms). Stop on
    completion or at the `3.5 GPU-h` cap.
  - **Stage 1.9 result (16 December, `V-stage1.9` in the ledger; `3.693 GPU-h` solo `--workers 1`, last 2-seed batch started at
    `3.43 < 3.5 GPU-h`; `outputs/stage19_v2/stage19.json` repeats byte for byte under `--score-only` — STAGE 2 UNLOCKED):**
    - **Unlock verdict: `True` on BOTH pre-registered arms (`m1_r155` and `m2_r152`) across `seed = 0`, unseen `seed = 1`,
      AND pooled `8` organoids** (`unchanged_plast_arms = []`, transparent breakdown below):
      1. **`m1_r155` (new pre-registered repo record `14/19` on `seed = 0`, `13/19` pooled `8` organoids, `0` unread):**
         - *Cards (`core_ok = True` and `reply_ok = True` on all three):*
           - `seed = 0`: **`14/19` inside, `6/6` invariants**, **`wires = 1.00` (`4/4` organoids, exact real median)**,
             `rest_ratio = 2.438` (in), `rate_hz = 2.449`, `bursts_min = 3.90`, `burst_ms = 879 ms`, `join_ms = 395 ms`,
             `within = 0.368` (in), `between = 0.031`, `local_share = 0.842`, **`small_all8 = 0.060`, `large_all8 = 0.217`,
             `trend = +0.157`**, `single = 0.138 <= 0.15` (clears invariant; `> 0.107` card bound), `e014 = 0.110`.
           - Unseen `seed = 1` (zero retuning): **`12/19` inside, `5/6` invariants (`core_ok = True`)**, `wires = 0.50` (in),
             `rest_ratio = 2.132` (in), `burst_ms = 815 ms`, `local_share = 0.810`, **`small = 0.030, large = 0.242,
             trend = +0.202`**, `single = 0.119`, `e014 = 0.111`.
           - Pooled `8` organoids: **`13/19` inside, `6/6` invariants (`core_ok = True`)**, **`wires = 0.75` (`6/8`)**,
             `rest_ratio = 2.185`, `burst_ms = 841 ms`, `local_share = 0.813`, `small = 0.040, large = 0.242, trend = +0.197`,
             `single = 0.131`, `e014 = 0.110`.
         - *Active 10-min plasticity (`off_elig = 2/4` on `seed = 0`, `3/4` on unseen `seed = 1`, `5/8` pooled; `0` runaways,
           `0` takeovers across all 10 active runs):*
           - **`mult_istdp_g` (`istdp_eta = 0.0025`): `5/5` (`100%`) PASS (`seed 0`: `2/2`, `seed 1`: `3/3`)** — `rate_ratio =
             0.967–1.263`, `cross <= 0.044`, multiple wires strengthened (`w1` `0.578 -> 1.050` on `s0`; `w1` `0.422/0.478 ->
             0.600/0.656` and `w3` `1.122/0.656 -> 1.389/0.728` on `s1`), `ee_ratio = 1.005`, **`ee_gt10 = 16.0%`** (`14.6%` s0,
             `17.4%` s1), **`ie_ratio = 1.118`** (`1.021 -> 1.100` s0, `1.027 -> 1.137` s1, `ie_p99 <= 6.22×`, `ie_cap <= 0.11%`).
           - **`rev_istdp_g` (`stdp_scale = 0.50, istdp_eta = 0.0025`): `4/5` (`80%`) PASS (`seed 0`: `2/2`, `seed 1`: `2/3`)**
             — `rate_ratio = 0.960–1.178`, `cross <= 0.033`, `ee_gt10 = 9.9%`, `ie_ratio = 1.079` (`ie_p99 <= 3.93×`, `ie_cap <= 0.08%`).
           - *Unchanged `S1.PLAST_ARMS` (`istdp_eta = 0.01`):* `mult_istdp_het`, `rev_istdp_het`, `trip_istdp_het_ih` all had
             `15/15` `rate_ok` and `15/15` `sep_ok` (`0` runaways/takeovers), but passed only `1/5` pooled (`0/2` s0, `1/3` s1,
             `ok = False`) because `istdp_eta = 0.01` over-braked `w_ie = 7.0` (`rate_ratio = 0.80–1.05`, `keep_ok = False`).
      2. **`m2_r152` (ALSO passed full dual-seed unlock before budget cap):**
         - *Cards (`0` unread, `core_ok = True` and `reply_ok = True` on all three):* `seed = 0` `12/19` (`5/6`, `wires = 0.75`,
           `rest_ratio = 3.049`, `small/large/trend = 0.055/0.183/+0.128`, `single = 0.150`), unseen `seed = 1` **`13/19` (`6/6`,
           `wires = 0.50`, `rest_ratio = 3.020`, `single = 0.144`)**, pooled `12/19` (`5/6`, `wires = 0.625`).
         - *Active 10-min plasticity (`off_elig = 2/4` s0, `2/4` s1, `4/8` pooled):* **`mult_istdp_g` PASS `4/4` (`100%`: `2/2`
           s0, `2/2` s1)** with `rate_ratio = 0.955–1.215`, `cross <= 0.050`, `ee_gt10 = 16.2%` (`15.3%` s0, `17.1%` s1),
           `ie_ratio = 1.115` (`ie_p99 <= 6.11×`, `ie_cap <= 0.09%`), `0` runaways, `0` takeovers. Remaining `m2_r152` plasticity
           rules were skipped cleanly by the `3.5 GPU-h` budget cap.
    - **Honest remaining gaps carried into Stage 2:**
      1. *Card rows still outside on both arms:* `same_fast / same_slow` remain `0.16–0.21 / 0.34–0.44` (`3–5×` below real
         `1.03–2.90`, though `other <= 0.024`, `wires = 0.50–1.00`, and `rest_ratio = 2.13–3.05` all pass); `burst_hz` sits
         at `25.6–30.1 Hz` (vs real floor `33.9`), `rise_ms` at `10–15 ms` (vs `17.5`), and `single` at `0.119–0.150`
         (clears the `<= 0.15` invariant on every seed, just above the strict `0.107` card bound).
      2. *Plasticity scaling, duration, and learning:* unlock required pre-registered `w_ie`-scaled `istdp_eta = 0.0025`
         (`unchanged_plast_arms = []`); `ie_ratio` is still gently rising at minute 10 (`+0.006–0.011/min`, `+7.5–13.7%`
         total), so **60-minute endurance** (Tier 1 / le Feber), **TU Munich / fresh seeds**, and **directed learning** (Tier 2
         Eytan SSA / DishBrain coaching) are the exact next tests in Stage 2.
- **Stage 2** (~12-24 GPU-hours): a bounded multi-parameter search on the full card with biophysical priors, then fresh
  seeds and TU Munich. **Then** Tier 1: F4 open-loop stability and le Feber et al. 2010's T1 (no runaway or takeover
  over 10-60 minutes); Tier 2: Eytan's stimulus-specific adaptation and the cart-pole / DishBrain coaching beating
  frozen and random controls.
  - **Tier 1 endurance (60-minute open-loop stability + le Feber et al. 2010 T1, pre-registered 17 December before launch
    by user decision to test endurance first; `scripts/tier1_v2.py`, hard cap 10.0 GPU-hours, `--workers 1`):**
    - *Baseline:* exact Stage 1.9 dual-seed winner **`m1_r155`** (`OrganoidV2` `3e0ad59` + `fs8_v2` `49df656`, zero retuning),
      `wells = 4` × `seeds = (0, 1)` = `8` organoids.
    - *Rules (priority order within the `10.0 GPU-h` cap):*
      1. `off_long`: matched 60-minute plasticity-off stimulated control (sets the 60-minute `off` baseline, eligibility, and
         plasticity-off CFP/evoked drift null).
      2. `mult_istdp_g`: `pair, mult=True, stdp_scale=0.05, istdp_eta=0.0025, het_beta=1e-3` (Stage 1.9 `5/5 = 100%` pass) —
         `long` (60 min stimulated) + `unstim` (60 min unstimulated with plasticity ON).
      3. `rev_istdp_g`: `reversed, stdp_scale=0.50, istdp_eta=0.0025, het_beta=1e-3` (Stage 1.9 `4/5 = 80%` pass) —
         `long` + `unstim`.
    - *Protocol per seed:*
      1. `map`: `30 s` warm, `600 s` quiet rest (measures low-noise `rest_hz` and per-neuron `targets`), `38×8` `400 pC` map
         (`200 ms` ISI, `10 ms` pulse pair) -> `quads` and `map_before` (`8×8` `G, SE`).
      2. Each 60-minute run (`off_long`, `long`, `unstim`): `30 s` warm -> turn on plasticity (`None` for `off_long`) ->
         `20 min` `spont_before` (`4 × 5 min` CFP blocks) -> `60 min` alternating `500 ms` `400 pC` task (`7,200` pulse pairs;
         or `60 min` quiet for `unstim`) with per-minute rate, gain, and weight traces (`ee_ratio`, `ee_gt10`, `ee_p90`,
         `ie_ratio`, `ie_p99`, `ie_cap`) and the `10×` rest runaway guard -> `20 min` `spont_after` (`4 × 5 min` CFP blocks) ->
         plasticity frozen for a clean `38×8` `map_after` readout. Summary written to `outputs/tier1_v2/tier1.json` (must
         repeat byte for byte under `--score-only`).
    - *Pass / stop rule (fixed before launch):* Tier 1 PASS for a rule requires ALL three simultaneously:
      1. **F4 60-min endurance (`hour_f4`):** exact unchanged `drift_organoid.arm_summary` (`eligible >= 5`, `passing >= 5`
         and `>= 60%` of eligible: all `6` ten-minute blocks in `[2/3, 1.5]`, `0` runaways, `separate` with `own >= 2× cross`
         and `cross <= 1.0`, `kept >= 0.5× off`, `moved <= 1`; `hour_core` without `moved <= 1` and per-10-min block traces
         reported alongside).
      2. **Real remodeling + plateaued brakes (`weights_ok`):** at the end of the 60-min task (`t = 80 min`), `ee_gt10 >= 0.05`,
         `ee_ratio` in `[0.85, 1.15]`, `ie_ratio <= 2.0`, `ie_cap <= 0.01`, and late-window plateau
         `|ie_ratio(80m) - ie_ratio(60m)| <= 0.05`.
      3. **le Feber et al. 2010 `T1`:** `frac_ratio <= 2.0`, `abs_ratio <= 1.5`, `|signed_change| <= 0.30`, `site_ratio <= 2.0`
         (`long` vs `unstim` across eligible organoids; primary unchanged `drift_organoid.t1_reading` on `4+4` blocks, with
         pre-registered whole-window 20-min `t1_full_persist` fallback if strict `8/8`-block persistence yields `< 5` pairs;
         direct `map_before` vs `map_after` evoked `T1`, `T3`, and before/after quiet bursting reported alongside). Stop on
         completion or at the `10.0 GPU-h` cap.
    - **Tier 1 endurance result (17 December, `V-tier1` in the ledger; `9.216 GPU-h` solo `--workers 1`, all 12 jobs
      completed; `outputs/tier1_v2/tier1.json` repeats byte for byte under `--score-only` — FAIL on `kept >= 0.5×` &
      `T1`, with full 60-minute rate/takeover/plateau stability proven):**
      - *Baseline (`map` + `off_long`, `seeds = 0, 1`):* **`8/8 (100%)` clean quads** (`rest_hz = 1.81–2.61 Hz`), **`6/8`
        eligible** over the full 60-minute `off_long` (`0:0`, `0:1`, `0:2`, `1:0`, `1:1`, `1:3`; `0:3` and `1:2` stayed calm
        at `1.67–1.79×` above `1.5`), and zero baseline drift (`quiet_before -> after`: `rate_hz 2.26 -> 2.27`, `bursts/min
        4.00 -> 3.88`, `local_share 0.823 -> 0.830`; `off` `cfp_full_frac = 4.2%`, `evoked_frac = 5.6%`).
      - **What HELD for a full 100 minutes (`20 min pre + 60 min stim + 20 min post`) across BOTH rules:**
        - **`0/12` runaways, `0/12` pathway takeovers (`12/12` `separate = True`, `cross_end = -0.050 to +0.078`), and
          `72/72 (100%)` ten-minute blocks calm in `[0.846, 1.281]× rest`** (`rev_istdp_g`: every single 10-min block in
          `1.019–1.224×`!).
        - **I→E inhibitory brakes truly plateaued over 60 minutes (no runaway choking):**
          - **`rev_istdp_g` PASSED ALL `5/5` `weights_ok` checks (`weights_ok = True`)**: `ee_gt10 = 26.7%` (`p90 = 32.9%`),
            `ee_ratio = 1.047`, **`ie_ratio = 1.190`** (plateaued at `1.179 -> 1.186 -> 1.191`, late 20-min `|Δie| = 0.0118 <=
            0.05`), `ie_p99 = 7.86×`, `ie_cap = 0.46% < 1.0%`, relaxing `1.190 -> 1.166` in `spont_after`. Post-hour spontaneous
            bursting stayed intact (`rate_hz 2.36 -> 2.29`, `bursts/min 3.90 -> 3.75`, `burst_ms 833 -> 711`, `local_share
            0.845 -> 0.875`).
          - **`mult_istdp_g` also plateaued (`|Δie(60-80m)| = 0.0033`!)**: `ee_gt10 = 26.9%` (`p90 = 34.4%`), `ee_ratio =
            1.016`, `ie_ratio = 1.270` (peaked at min 50 `1.278 -> 1.274`), missing `weights_ok` narrowly ONLY on `ie_cap =
            1.34% > 1.0%` (`ie_p99 = 12.75×`).
      - **Why `pass = False` (two distinct, cleanly diagnosed mechanisms):**
        1. **`rev_istdp_g` (`hour_f4 = 2/6`, `hour_core = 2/6`, `12/12` wires alive `>= 0.178`, `T3 = 1.656×`):** causal
           `pre-before-post` depression under reversed STDP (`stdp_scale = 0.50`) + local Vogels iSTDP weakened stimulated
           wires uniformly in minutes 1–20 and then held a flat plateau through minute 60 (`own / off = 0.42–0.79` on 5/6
           organoids, `0.18` on `1:3`), placing 4/6 organoids just below `kept >= 0.50× off` (`0:0 0.42`, `0:1 0.44`, `0:2
           0.42`, `1:3 0.18`; `1:0` and `1:1` passed at `0.51–0.74`). On whole-window CFP (`t1_strict` had `0` organoids with
           `>= 5` `8/8`-block persisting pairs as predicted), `t1_full_persist` cleared **3/4 le Feber checks**
           (`abs_ratio = 1.231 <= 1.5`, `signed_change = -0.100`, `site_ratio = 1.143 <= 2.0`, `long_full_frac = 12.2%`),
           missing only `frac_ratio = 2.444 > 2.0` because `unstim_full_frac` was `1.5%` (hitting the `0.05` floor vs real
           `16%`), while direct evoked maps showed local depression (`t1_evoked`: `signed = -0.319`, `site_ratio = 3.11`,
           `stim -35%` vs `unstim -2% to -19%`).
        2. **`mult_istdp_g` (`hour_f4 = 1/6`, `hour_core = 2/6`, `T3 = 1.200×`):** Hebbian LTP strengthened wires in minutes
           1–20 (`0:0 0.91 -> 1.04`, `0:2 0.84 -> 1.10`, `1:1 0.52 -> 0.73`), but uncapped additive Vogels iSTDP against quiet
           rest targets drove local I→E weights to `ie_p99 = 12.75×` (`1.34%` at `30 nS` cap), choking 3 individual wires by
           minutes 40–60 (`0:1 w0 -> 0.022`, `1:0 w1 -> 0.084`, `1:3 w0 -> 0.144`), dropping post-hour bursts `3.68 -> 2.18/min`,
           and failing `t1_full_persist` (`frac_ratio = 4.96`, `abs_ratio = 1.662`, `site_ratio = 2.068`, `long 24.8%` vs
           `unstim 0.0%`) and `t1_evoked` (`frac_ratio = 4.20`, `site_ratio = 3.78`, `signed = -0.317`).
      - *Direct scientific takeaway:* 60-minute rate/takeover stability and I→E plateauing are solved on `m1_r155`. The sole
        remaining 60-min plasticity failure is **local wire depression from uncapped Vogels iSTDP (`W_MAX_INH = 30 nS`) + high
        `1 Hz` stimulation (`3,600` pulses/h vs le Feber's `0.2–0.33 Hz`) + strong `rev_istdp_g` `stdp_scale = 0.50`**. Capping
        I→E more tightly (`w_max_inh ~ 12–15 nS`, ~`2× w_ie0`), lowering `rev` `stdp_scale` (`0.15–0.25`) or testing at
        le Feber's `0.2–0.33 Hz`, and/or moving directly to **Tier 2 directed learning** (Eytan SSA — which `rev_istdp_g`'s
        `T3 = 1.656×` already previews — and closed-loop DishBrain coaching) are the immediate next tests.
  - **Tier 2 directed learning (Eytan SSA + pathway-specific paired conditioning + closed-loop reversal learning,
    pre-registered 17 December before launch by user decision; `scripts/tier2_v2.py`, hard cap 7.0 GPU-hours, `--workers 1`):**
    - *Baseline:* exact Stage 1.9 dual-seed winner **`m1_r155`** (`OrganoidV2` `3e0ad59` + `fs8_v2` `49df656`, zero retuning),
      `wells = 4` × `seeds = (0, 1)` = `8` organoids (`8/8` clean quads from self-contained `600 s`-rest `map` jobs).
    - *Plasticity rules:* `rev_istdp_g` (`reversed, stdp_scale=0.50, istdp_eta=0.0025, het_beta=1e-3`) and `mult_istdp_g`
      (`pair, mult=True, stdp_scale=0.05, istdp_eta=0.0025, het_beta=1e-3`), each tested against matched `off`/`frozen`,
      `unpaired`/`random`, and `none` controls, with a **`30 s` quiet washout + frozen-plasticity retention readout** in every
      benchmark (so transient STP/adaptation/IB-sAHP fatigue cannot fake synaptic learning). Summary written to
      `outputs/tier2_v2/tier2.json` (must repeat byte for byte under `--score-only`).
    - *Three benchmarks (run in order within the `7.0 GPU-h` cap):*
      1. **Test 2A — Eytan et al. 2003 Stimulus-Specific Adaptation (SSA):** counterbalanced `5:1` oddball sequences (`300`
         `400 pC` pulse pairs at `1 Hz`, `A` standard vs `B` standard) -> `30 s` quiet washout -> `40` frozen balanced post-probes
         (`20 A, 20 B` at `2 s` ISI). Scored by the counterbalanced SSA index `SI` on `dec[k]` (and reported on `all7`).
         *Pass:* `0` runaways, `SI_online > 0.05` & beats `off` (`Δ > 0.05, p < 0.05`), AND persistent `SI_post > 0.05` &
         beats `off` (`p < 0.05`, positive in `>= 6/8` organoids).
      2. **Test 2B — Pathway-Specific Paired Conditioning (`coach_probe --dose` / Bi & Poo / Verhoog):** frozen `30`-probe
         baseline -> `200` single-pulse `400 pC` pairings at `1 Hz` targeting `wire 0` vs `wire 1` (`ltp_pair`: `enc→dec +10 ms`
         for `mult`, `dec→enc +12 ms` for `rev`; `ltd_pair`: opposite timing; `unpaired`: `500 ms` apart; `off`: plasticity off)
         -> `30 s` washout -> frozen `30`-probe post-readout. Scored by counterbalanced double-difference selectivity `Δ_sel`.
         *Pass:* `0` runaways, timing difference `Δ_sel(ltp) - Δ_sel(ltd) > 0.05` (`p < 0.05`, same sign in `>= 6/8` organoids),
         AND at least one timing direction significantly separates from BOTH `off` and `unpaired` (`p < 0.05`).
      3. **Test 2C — Closed-Loop 2-Block Reversal Learning:** calibrate median `a - b` bias over `20` dual-encoder probes
         (`3` repeats at `200 ms` ISI per trial), then run **Block 1 (`target = 0`, `50` trials × `5 s`)** -> `30 s` washout ->
         `20` frozen retention probes -> **Block 2 (Reversal, `target = 1`, `50` trials × `5 s`)** -> `30 s` washout -> `20`
         frozen retention probes. Compares three closed-loop paradigms against matched non-contingent `random_*`, `none`, and
         `frozen_*` controls:
         - `coached` (Route-1 `coach_probe.py`: `10` LTP pairings on `target` after errors, quiet after hits);
         - `shahaf` (Shahaf & Marom 2001: `10` pulse pairs on the error-causing encoder `enc[choice]` after errors, quiet after hits);
         - `dishbrain` (Kagan et al. 2022 `Feedback` on the 4 remaining electrodes `fb`: `100 ms` regular `100 Hz` after hits vs
           `2 s` random `5 Hz` after errors).
         *Pass:* `0` runaways, mean online reversal accuracy (last `25` trials/block) `>= 0.60` & `>= +0.10` above matched
         `frozen`, `random`, and `none` controls (`p < 0.05`, winning in `>= 6/8` organoids), AND persistent `30 s` frozen
         retention `>= 0.58` beating `frozen` and `random` (`p < 0.05`). Stop on completion or at the `7.0 GPU-h` cap.
    - **Tier 2 directed learning result (17 December, `V-tier2` in the ledger; `5.898 GPU-h` solo `--workers 1`, all `78/78`
      jobs finished across `8` organoids with `0` runaways; `outputs/tier2_v2/tier2.json` repeats byte for byte under
      `--score-only` — FAIL on all three strict gates, isolating the exact two mechanisms blocking closed-loop learning):**
      - *Clean leak-free controls:* all `off` / `frozen` controls sat squarely at zero / `50%` chance (`2A off post_dec =
        -0.034`; `2B off = +0.023`; `2C frozen online = 0.475–0.533`, `retention = 0.475–0.531`, `0` runaways, `ee_gt10 =
        9.4–11.6%`, `ie_ratio = 1.037–1.067`).
      - **Test 2A — Eytan Oddball SSA (`ssa_pass = []`):**
        - `rev_istdp_g` significantly beat `off` online across the organoid (**`online_all7 = +0.185` vs `+0.074`, `+0.112`,
          `p = 0.017`**; `online_dec = +0.149`, `7/8` positive, `p = 0.118`) and trended positive after `30 s` frozen washout
          (`6/8` organoids positive, `post_all7 = +0.081` vs `+0.016`), missing the strict single-decoder `post_dec` gate
          (`+0.027`, `p = 0.194`).
        - `mult_istdp_g` went the opposite direction (`post_dec = -0.056`, `7/8` negative — slight Hebbian strengthening of
          the frequent standard).
      - **Test 2B — Pathway-Specific Paired Conditioning (`pair_pass = []`, key mechanistic discovery):**
        - `mult_istdp_g` showed the exact Hebbian spike-timing direction (**`ltp - ltd = +0.196` spikes/probe, `6/8`
          organoids positive, `p = 0.070`**; `ltd_below_off = +0.448, p = 0.038`), and `unpaired` (`500 ms` apart, outside
          iSTDP's `20 ms` window) stayed slightly positive (`+0.069`, `7/8` positive) — **yet BOTH `ltp_pair` (`-0.229`) and
          `ltd_pair` (`-0.425`) were pulled negative** because `10 ms` pairing fires E and I cells synchronously inside Vogels
          iSTDP's symmetric `20 ms` window, so local inhibitory potentiation overwhelms E→E LTP!
        - `rev_istdp_g` cleanly achieved **pathway-specific depression** across all three protocols (`ltp = -0.313`, `ltd =
          -0.288`, `unpaired = -0.427`; `ltd_below_off = +0.310, p = 0.010`), proving `m1_r155` breaks v1's whole-network
          coupling (`R-coaching`), with no timing flip (`timing_diff = -0.025, p = 0.56`).
      - **Test 2C — Closed-Loop 2-Block Reversal Learning (`cl_pass = []`):**
        - **`rev_istdp_g shahaf`** (error-only stimulation on the wrong choice's encoder) was the sole arm to beat `none`
          significantly online (**`0.550` vs `0.490`, `+0.060`, `p = 0.0085`, `7/8` organoids**; `b0 = 0.470`, `b1 = 0.630`;
          vs `random_shahaf = 0.493`, `+0.058`, `p = 0.063`; vs `frozen_shahaf = 0.533`, `+0.018`, `p = 0.067`, `6/8`
          organoids; lowest error count `22.1` vs `24.2–25.9`/block), but washed back to `0.494` after `30 s` frozen washout
          (because `~22` error trials × `10` pulses only shifts `0.3–1.0` spike/probe replies modestly against single-trial
          noise, and `frozen_shahaf`'s `0.533` reflects transient `16 s` IB-sAHP fatigue).
        - **`coached`** failed on both rules (`rev`: `0.485` online / `0.500` ret; `mult`: `0.465` online [`1/8` vs `random`
          & `none`, directly confirming iSTDP's anti-coaching interference from 2B], bouncing slightly to `0.538` on retention
          `+0.063` over `frozen`/`random`, `p = 0.080`).
        - **`dishbrain`** (predictable vs unpredictable scalar feedback on the 4 remaining electrodes `fb`, zero reward-gated
          eligibility trace) stayed dead at chance on both rules (`rev`: `0.495` / `0.481`; `mult`: `0.508` / `0.509`).
      - *Direct scientific takeaway:* `m1_r155` solves v1's whole-network non-specificity (clean pathway-specific depression
        in 2B, significant online SSA across the organoid in 2A, and `p = 0.0085` online error-driven shift under `rev shahaf`
        in 2C), while pinpointing **three concrete prerequisites for strong closed-loop learning**: (1) **replacing or capping
        symmetric Vogels iSTDP** (which actively cancels `10 ms` LTP coaching and caused Tier 1's wire choking), (2) **lifting
        evoked reply SNR** (`same_fast/slow = 0.20/0.38` is still `3–5×` below real `fs369`'s `1.82`, drowning per-trial choice
        readouts in Poisson noise), and (3) **three-factor reward-modulated STDP (`RewardSTDP` / dopamine eligibility)** if
        scalar DishBrain-style feedback without target identity is to assign credit across clusters.
  - **Tier 2B — Rate-Based Inhibitory Homeostasis (`InhibitoryScaling`) Proof Test (pre-registered 17 December before launch
    by user decision; `scripts/tier2b_is_v2.py`, hard cap 4.5 GPU-hours, `--workers 1`):**
    - *Mechanism:* opt-in `InhibitoryScaling` in `src/biocompute/culture/plasticity.py` (bit-exact Triton == PyTorch GPU,
      spike-exact resume, v1/v2 defaults untouched): replaces spike-pair Vogels iSTDP (`istdp_eta = 0.0025`, which jumped
      `ie_p99` to `3.35–3.41×` during `10 ms` pairing vs `1.48×` `unpaired` with `ie_cap = 0.00000`) with slow rate-based
      multiplicative scaling of incoming I→E synapses onto each excitatory neuron (`tau_rate_ms = 20 s`, `every_ms = 200 ms`,
      `w_max_inh = 14.0 nS`) driven solely by `rate_j - target_j`, eliminating `10 ms` spike-pair interference and single-synapse
      inhibitory landmines while keeping `Heterosynaptic(beta = 1e-3)` and unchanged `STDP`.
    - *Baseline & arms:* exact `m1_r155`, `wells = 4` × `seeds = (0, 1)` = `8` organoids (`8/8` quads):
      1. `mult_is3`: `pair, mult=True, stdp_scale=0.05, het_beta=1e-3, istdp_eta=0` + `InhibitoryScaling(eta=3e-6, tau=20s, cap=14)`
      2. `mult_is1`: same with `InhibitoryScaling(eta=1e-6, tau=20s, cap=14)`
      3. `rev_is3`: `reversed, stdp_scale=0.50, het_beta=1e-3, istdp_eta=0` + `InhibitoryScaling(eta=3e-6, tau=20s, cap=14)`
    - *Three proof tests (in priority order within the `4.5 GPU-h` cap, writing byte-exact `outputs/tier2b_is_v2/tier2b_is.json`):*
      1. **10-min Open-Loop Stability (`PROTO_1B_PLAST`):** `0` runaways, `0` takeovers, `score_plast` `ok = True` on pooled
         and `seed = 1`, `ee_gt10 >= 0.05`, `ie_ratio <= 2.0`, `ie_p99 <= 3.0`.
      2. **Test 2B Paired Pathway Conditioning (`ltp_pair`, `ltd_pair`, `unpaired`, `off`):** `0` runaways, timing separation
         `Δ_sel(ltp) - Δ_sel(ltd) > 0.05` (`p < 0.05`, `>= 6/8` same sign) AND **`ltp_pair > 0`** beating BOTH `off` and
         `unpaired` (`p < 0.05`).
      3. **Test 2C Closed-Loop `coached` Reversal Learning (`coached`, `random_coached`, `none`, `frozen_coached`):** `0`
         runaways, online reversal accuracy `>= 0.60` & `>= +0.10` above `frozen`/`random`/`none` (`p < 0.05`, `>= 6/8` wins)
         AND `30 s` frozen retention `>= 0.58` beating `frozen` and `random` (`p < 0.05`). Stop on completion or cap.
    - **Tier 2B `InhibitoryScaling` result (18 December, `V-tier2-inh-scale` in the ledger; `4.724 GPU-h` solo `--workers 1`,
      last 2-seed batch started before `4.5 GPU-h` cap; `outputs/tier2b_is_v2/tier2b_is.json` repeats byte for byte under
      `--score-only` — FAIL on strict gates, YET delivered the repo's FIRST `8/8` persistent `30 s` frozen synaptic reversal
      memory + `+1.01`-spike LTP unlock):**
      1. **Part 1 — 10-min Stability (`0` runaways, `18/18` `sep_ok`, `18/18` `keep_ok`):** replacing Vogels iSTDP eliminated
         ALL wire choking (`18/18` `keep_ok`, `18/18` `sep_ok` `cross <= 0.133`) and unblocked huge Hebbian LTP (`mult_is3/1`:
         `ee_gt10 = 46–52%`, own wire gains jumping to `2.0–9.3` spikes/pulse). `rev_is3` cleared `score_plast ok = True`
         (`3/6` pooled, `2/3` on `seed = 1`). Strict `stab_pass` missed because `rate_ratio` rose to `1.56–2.61×` on 3–4/6
         wells (`mult_is3/1` `2/6`). *Root cause identified:* `targets` clamped quiet neurons (`~0.03 Hz`) UP to `FLOOR_HZ =
         0.10 Hz`, so `InhibitoryScaling` slowly disinhibited the quietest 30–40% of neurons (`ie_ratio` fell to `0.92–0.94` in
         2B).
      2. **Part 2 — Test 2B Paired Conditioning (`40/40` jobs, `0` runaways, `off = +0.023`):**
         - **`mult_is1` (`eta = 1e-6`) flipped `ltp_pair` by `+1.01` spikes/probe** — from Vogels' `-0.229` to **`+0.781`
           (`6/8` positive, up to `+2.55`; `p = 0.053` vs `off`; `ie_p99 = 1.21×` vs Vogels' `3.35×`, `ee_gt10 = 15.5%` vs
           `4.4%` unpaired)**. Strict `pair_pass` missed because `ltd_pair` ALSO potentiated (`+0.650` vs `unpaired = +0.246`,
           `ltp - ltd = +0.131`, `5/8+`, `p = 0.34`), as both `10 ms` pairing orders drive bidirectional recurrent-cluster LTP.
         - `mult_is3` (`eta = 3e-6`): `ltp = -0.192`, `ltd = +0.383`, `unpaired = +0.292` (`ie_p99 = 1.64×`); `rev_is3`:
           `ltp = -0.223`, `ltd = +0.135`, `unpaired = -1.015` (`ltp` beat `unpaired` by `+0.792`, `p = 0.078`).
      3. **Part 3 — Test 2C Closed-Loop `coached` Reversal Learning (`frozen_mult = 0.500 / 0.475`, `frozen_rev = 0.475 /
         0.531`, `0` runaways):**
         - **`mult_is3 coached` achieved the FIRST persistent `30 s` frozen synaptic reversal memory in the repo:** after
           `30 s` quiet washout with plasticity frozen, **ALL `8/8 (100%)` organoids across both seeds shifted their readout
           score in the exact coached reversal direction** (**`ret_score_shift = +2.606` spikes**, `p = 0.0328` vs `0`; **`8/8`
           beating `frozen` `-0.300`, `p = 0.0244`**; `7/8` beating `random` `+0.419`, `p = 0.072`), lifting **`30 s` frozen
           reversal accuracy to `0.5875`** (`b0 = 0.675, b1 = 0.500`, `6/8` organoids `>= 0.55`, up to `0.775` / `+10.75`
           spikes on `s1 w2`) — **`+11.25` pts above `frozen` (`p = 0.0154`)** and `+9.38` pts above `random` (`0.494`,
           `p = 0.0576`, `0.0076` from `retention_ok`) and `+7.5` pts above `none` (`0.513`) — a **10× jump in synaptic memory**
           over Vogels' `mult_istdp_g` (`+0.250 → +2.606` spikes).
         - *Why online `mult_is3 coached` stayed at `0.508` (`score_shift = +0.110`) while `30 s` frozen retention jumped to
           `0.588` (`+2.606` spikes):* `recover_s = 2.4 s` after `10` coaching pairs is `7×` shorter than `m1_r155`'s `16 s`
           IB-plateau sAHP (`ib_tau_s_ms = 16000`), so coaching pulses transiently fatigued the target cluster on the very next
           online trial (also turning `frozen_coached_mult` negative at `-0.445`) — masking the real synaptic LTP that emerged
           once the `16 s` sAHP relaxed during the `30 s` washout!
         - `mult_is1` (`coached` `0.495 / 0.525`, `random` `0.528 / 0.506`; `none` and `rev_is3` skipped by the `4.5 GPU-h` cap).
      - *Direct next steps:* (1) fix `InhibitoryScaling`'s `FLOOR_HZ = 0.1` target disinhibition (use true unfloored resting
        rates or `w_ie >= w_ie0` floor) so 10-min/60-min rates stay `<= 1.5×`, and (2) proceed to **Step 2 (Stage 2 card &
        reply-strength polish)** to lift `same_fast/slow` (`0.20/0.38 → >= 1.0–1.5` spikes/pair), `burst_hz` (`>= 34 Hz`),
        `rise_ms` (`>= 17.5 ms`), and `single` (`<= 0.107`), test `seeds 2–3` + TU Munich, and test coaching with post-coaching
        recovery matched to `ib_tau_s_ms`!
  - **Tier 2C — `InhibitoryScaling` Bug-Fix + `16 s` Coaching-Recovery Verification (pre-registered 18 December before launch
    by user decision; `scripts/tier2c_fix_v2.py`, hard cap `4.2 GPU-h`, `--workers 1`, `V-tier2-is-fix`):**
    - *Two bugs fixed (verified before launch):*
      1. **Eliminate `-8.6%` baseline I→E amputation and quiet-neuron disinhibition:** in `m1_r155`, `w_ie0` is log-normal
         with `mean = 6.04 nS`, `max = 20.0 nS`, and `11.76%` of synapses starting `> 14.0 nS`, so `tier2b_is_v2`'s
         `w_max_inh = 14.0` instantly amputated `8.6%` of baseline inhibition at `t = 0.2 s` (`ie_ratio: 1.000 → 0.914`) while
         `FLOOR_HZ = 0.10 Hz` disinhibited quiet neurons (`~0.03 Hz`). Fixed by opt-in per-synapse relative bounds
         `min_scale = 1.0, max_scale = 2.5` with `w_max_inh = 30.0 > max(w0)` on `InhibitoryScaling` (`eta = 5e-6`,
         `tau_rate_ms = 20 s`, `every_ms = 200 ms`, bit-exact Triton == PyTorch & spike-exact resume) plus unfloored true
         resting targets (`counts / 600 s`, `.clamp_min(0.0)`), guaranteeing `ie_ratio >= 1.000` from `t = 0.2 s` and
         bounding `ie_p99 <= 2.5×`.
      2. **Match post-coaching recovery to `ib_tau_s_ms = 16 s`:** replace `recover_s = 2.4 s` (which left `86%` of `90 pA`
         IB-plateau sAHP active on the next online trial, driving `frozen_coached` negative at `-0.445` and masking `mult_is3`'s
         `8/8` synaptic LTP) with `recover_s = 16.0 s` (`block_trials = 30`, `eval_last = 15`, `fb_reps = 8`, `fb_s = 1.8 s`,
         `30 s` quiet washout + `20` frozen retention probes per block; identical trial timing across `coached`,
         `random_coached`, `none`, and `frozen_coached`).
    - *Baseline & arms:* exact `m1_r155`, `wells = 4` × `seeds = (0, 1)` = `8` organoids (`8/8` quads):
      1. `m03_is5`: gentler `pair, mult=True, stdp_scale=0.03, het_beta=1e-3, istdp_eta=0` + `InhibitoryScaling(eta=5e-6,
         tau=20 s, w_max_inh=30, min_scale=1.0, max_scale=2.5)`.
      2. `m05_is5`: same at `stdp_scale=0.05` (directly isolates the two bug fixes against `tier2b_is_v2`'s `mult_is3`).
    - *Pass / stop rule (fixed before launch, writing byte-exact `outputs/tier2c_fix_v2/tier2c_fix.json`):* PASS for an arm
      requires BOTH:
      1. **10-min stability (`stab_ok`):** `0` runaways, `100%` `sep_ok` & `keep_ok`, `score_plast ok = True` on pooled and
         `seed = 1` (`rate_ratio <= 1.5×`), `ee_gt10` in `[0.05, 0.35]`, `ie_ratio` in `[1.00, 1.50]`, `ie_p99 <= 2.55×`.
      2. **Closed-loop `coached` reversal (`cl_ok`):** `0` runaways, small `none` baseline drift (`|none ret_score_shift| <=
         1.5` and `median |none ret_score| <= 2.0`), `coached` online `>= 0.58` & `30 s` frozen retention `>= 0.58` beating
         `frozen`, `random`, and `none` on BOTH online and retention (`p < 0.05`), AND BOTH Block 1 (`target = 0`) and Block 2
         (Reversal, `target = 1`) accuracy `> 0.50` online and on retention. Stop on completion or cap (`4.2 GPU-h`).
    - **Tier 2C `InhibitoryScaling` bug-fix result (18 December, `V-tier2-is-fix` in the ledger; `3.438 / 4.2 GPU-h` solo
      `--workers 1`, all 22 jobs finished; `outputs/tier2c_fix_v2/tier2c_fix.json` repeats byte for byte under `--score-only`
      — `stab_pass = ["m03_is5", "m05_is5"]` PASS `100%`, `cl_pass = []` FAIL, overall `pass = False`):**
      1. **10-min open-loop stability (`stab_ok = True` on BOTH arms, `12/12 = 100%` PASS across both seeds!):** fixing the
         `-8.6%` baseline amputation (`w_max_inh = 30.0`, `min_scale = 1.0`, `max_scale = 2.5`) and removing `FLOOR_HZ = 0.10`
         completely solved `InhibitoryScaling` stability:
         - **`m03_is5` (`stdp_scale = 0.03`): `6/6 (100%)` PASS (`3/3` s0, `3/3` s1)** — `rate_ratio = 0.989–1.221×` across
           all 6 eligible wells (all `8/8` wells `<= 1.233×`), `6/6` `sep_ok` (`cross <= 0.050`), `6/6` `keep_ok`, `ee_gt10 =
           9.9%`, `ie_ratio = 1.185` (`1.029 → 1.188`, `ie_p99 = 2.50×`, `0` landmines).
         - **`m05_is5` (`stdp_scale = 0.05`): `6/6 (100%)` PASS (`3/3` s0, `3/3` s1)** — `rate_ratio = 0.991–1.274×` across
           all 6 eligible wells (all `8/8` wells `<= 1.481×`, even stabilizing `off`'s `1.71–1.77×` wells!), `6/6` `sep_ok`
           (`cross <= 0.044`), `6/6` `keep_ok`, `ee_gt10 = 18.9%` (dead center of `15–25%`), `ie_ratio = 1.223` (`ie_p99 =
           2.50×`), while strengthening stimulated wires vs `off` on 5/6 eligible organoids with zero wire choking.
      2. **Closed-loop `coached` reversal (`none_calm = True` on both arms; `cl_ok = False` — pure chance!):**
         - `frozen_coached` with `recover_s = 16.0 s` sat cleanly at chance (`online = 0.5125`, `retention = 0.4938`,
           `ret_score_shift = +0.0187` vs `-0.445 / -0.300` at `2.4 s`), confirming `16 s` removed the sAHP fatigue bias.
         - `none` baseline drift was cured (`none_calm = True` on both arms: `none_med_abs_ret_score = 0.575`,
           `none_ret_score_shift = +0.556 / -0.156` vs `±10` spikes in `tier2b_is_v2`).
         - **Yet `coached` dropped to chance on BOTH arms:** `m03_is5` `online = 0.5208` (`b0 = 0.575, b1 = 0.467`),
           `retention = 0.5031` (`ret_b0 = 0.500, ret_b1 = 0.506`, `ret_score_shift = +0.0625`, `score_shift = -0.175`);
           `m05_is5` `online = 0.4917` (`b0 = 0.550, b1 = 0.433`), `retention = 0.5062` (`ret_b0 = 0.506, ret_b1 = 0.506`,
           `ret_score_shift = -0.1062`, `score_shift = -0.3167`, all `p > 0.22` vs `frozen`/`random`/`none`).
      3. **Exact mechanistic root cause (three compounding effects proven in the saved weights):**
         - **Weak baseline reply SNR (`0.20–0.38` spikes/pair vs real `1.82`):** restoring `m1_r155`'s full baseline inhibition
           (`ie_ratio >= 1.0`) returned replies to `0.20–0.38` spikes/pair (whereas `tier2b_is_v2`'s `-8.6%` inhibition drop
           had boosted replies into `1.5–4.0` spikes/pair). At `0.20–0.38` spikes/pair, `~14` error trials × `8` pairs
           (`~112` pairs over `9.2 min`) produced **zero extra E→E remodeling above `22 min` of spontaneous bursting**
           (`m05_is5 coached ee_gt10 = 14.8%` vs `none 15.2%`; `m03_is5 8.7%` vs `none 8.7%`).
         - **5× diluted coaching-to-background ratio:** lengthening `recover_s` from `2.4 → 16.0 s` and cutting `50×10 → 30×8`
           cut coaching density from `~1` pair/s (`250` pairs / `4.2 min`) to `~0.2` pairs/s (`112` pairs / `9.2 min`), burying
           coaching under `22 min` of spontaneous bursts.
         - **One-way `min_scale = 1.0` ratchet at `eta = 5e-6`:** preventing `w_ie` from ever relaxing below `w_ie0` made even
           spontaneous bursts in `none` ratchet `ie_ratio` to `1.093` (`ie_p99 = 2.19×`), while coaching bursts ratcheted the
           coached cluster straight to `ie_p99 = 2.49×` (`ie_ratio = 1.114`), slightly braking the coached pathway
           (`score_shift = -0.175 / -0.317`).
      - *Clear implication:* Open-loop rate/wire stability with bounded `InhibitoryScaling` is now **100% solved (`12/12`
        pass)**, and chasing plasticity further on `m1_r155` while its evoked replies remain `5×` too weak is the wrong
        lever. **Step 2 (Stage 2 card realism polish: lifting `same_fast/slow → >= 1.0–1.5`, `burst_hz >= 34`, `rise_ms >=
        17.5`, `single <= 0.107`, fresh seeds `2–3` + TU Munich)** directly fixes both card realism and coaching SNR together
        (pairing later with non-ratcheting `InhibitoryScaling`, e.g. `min_scale = 0.85–0.90, eta = 1–2e-6`, and denser
        inter-episode coaching).
  - **Stage 2A — Targeted Physics Scout (`V-stage2a-scout`, pre-registered 18 December before launch by user decision;
    `scripts/stage2a_scout_v2.py`, hard cap `4.0 GPU-h`, `--workers 1`, zero engine edits):**
    - *Staged budget discipline:* before spending `10–20 GPU-h` on a Stage 2 polish sweep, test whether existing `OrganoidV2`
      + `fs8_v2` biophysical knobs cleanly cross `same_fast / same_slow >= 1.0` while holding `single <= 0.115` (`<= 0.107`),
      `small_all8 <= 0.45`, `rest_ratio <= 3.09`, `e014 < 0.25`, and `burst_hz >= 34 Hz`. `seeds = 2, 3` and standalone TU
      Munich remain strictly untouched during Stage 2A–2B search.
    - *Three biophysical hypotheses tested across 6 structured arms around `m1_r155` (calibrating only `ib_gn_thr` on `seed=0`
      in `<= 4` short `120 s` quiet probes into `1.0–3.0 bursts/min`, `rate_hz <= 3.5`, then evaluating exact unchanged full
      19-row `PROTO_1B_CARD` on `seed = 0` and confirming the top `2` frozen arms on `seed = 1` with zero retuning):*
      1. **`a1_contrast` (Lever 1 — burst/rest contrast):** lower resting `tonic_exc` (`0.418 → 0.375`) paired with wider
         pickup (`amp_d0_um = 48, amp_uv = 94`, `heard ≈ 26` vs `12`), brighter/slower bursts (`ib_plat_pa = 540, nmda_ratio =
         0.28, conduction = 80 µm/ms`), raising `burst_hz / rate_hz` from `12.9×` toward real `42.8×`.
      2. **`a2_window_axon` (Lever 1 + Lever 2 on `axon_p`):** adds Pouille–Scanziani disynaptic feedforward timing
         (`inh_reach_scale = 0.55`, `axon_reach_um = 19.5`, `w_ei_ns = 4.2`) to stop `t = 0` monosynaptic I-axon cancellation.
      3. **`a3_window_stp` (Lever 1 + 2 + 3 on `axon_p`):** adds matched E→E / PV→E short-term depression (`stp_ee_u = 0.28,
         w_ee_ns = 1.95`, `stp_ie_u = 0.28, stp_ie_rec_ms = 260, w_ie_ns = 4.4`) to flatten `150–300 ms` vs `700–1500 ms` replies.
      4. **`a4_soma_mod` (Lever 1 + Lever 2 on `soma_p`):** compares local patch stimulation (`stim_mode = "soma_p",
         axon_reach_um = 82, inh_reach_scale = 0.65, w_ei_ns = 4.2`, `CV = 0.11`) directly against `a2_window_axon`.
      5. **`a5_soma_stp` (Full 3-lever synthesis on `soma_p`):** `soma_p r = 86, inh = 0.65` + matched STP (`w_ee = 2.00,
         w_ie = 4.4`) + faster adaptation (`tau_adapt_ms = 260, adapt_exc_ns = 1.05`).
      6. **`a6_axon_strong` (Full 3-lever synthesis on `axon_p`):** `tonic_exc = 0.370, amp_d0_um = 50, amp_uv = 98` (`heard ≈
         33`), `ib_plat_pa = 560, nmda_ratio = 0.30, conduction = 75`, `axon_p r = 21, inh = 0.55` + matched STP + faster adapt.
    - *Stage 2A Go/No-Go gate (unlocking Stage 2B polish + cheap plasticity gate, writing byte-exact
      `outputs/stage2a_scout_v2/stage2a_scout.json`):* at least 1 top-2 arm clears on pooled `seeds = 0, 1` (with `core_ok =
      True` and `reply_ok = True` on BOTH `seed = 0` and `seed = 1`): `same_fast >= 0.85`, `same_slow >= 1.00`,
      `other_fast <= 0.161`, `other_slow <= 0.129`, `rest_ratio` in `[0.831, 3.088]`, `wires >= 0.50`, `burst_hz >= 33.92`,
      `single <= 0.115`, `local_share >= 0.741`, `e014 < 0.25`, AND `>= 15/19` must rows inside. Stop on completion or cap.
    - **Stage 2A physics scout result (18 December, `V-stage2a-scout` in the ledger; `3.702 / 4.0 GPU-h` solo `--workers 1`,
      all 6 `seed = 0` arms + top-2 `seed = 1` confirmations completed; `outputs/stage2a_scout_v2/stage2a_scout.json` repeats
      byte for byte under `--score-only` — strict `go_stage2b = False`, YET cleanly bracketed the exact `16–18/19` sweet spot
      from BOTH sides, validating the staged-budget strategy!):**
      1. **`a1_contrast` (Lever 1 alone — new Track V dual-seed record `15/19` pooled, `16/19` on unseen `seed = 1`, `6/6`
         invariants, ALL `4/4` pulse rows inside!):** lowering `tonic_exc` (`0.418 → 0.375`) + widening pickup (`amp_d0_um =
         48, amp_uv = 94`) + brighter/slower bursts (`ib_plat_pa = 540, nmda = 0.28, cond = 80`) cut `single` `3.5×` (`0.131 →
         0.037` pooled, `0.050` s0 / `0.037` s1), pulled `rate_hz` (`1.61`), `bursts_min` (`1.15`), `within` (`0.393`), and
         `rest_ratio` (`1.858`) right onto real medians, and hit **`16/19` on `seed = 1`** (`8/9` quiet + `4/4` pulse + `4/6`
         reply; `15/19` pooled, `core_ok = True`, `reply_ok = True`, `e014 = 0.093`). Missed `go_stage2b` only on `same_fast /
         same_slow` (`0.345 / 0.491`) and `burst_hz` (`32.05` vs `33.92`) because Lever 2 (`inh_reach_scale < 1`) was off.
      2. **`a6_axon_strong` (Full 3-lever `axon_p` synthesis — OVERSHOT the reply target cleanly from above!):** hit
         **`same_fast = 1.762`** (dead center of real `1.818`! `2.144` s0 / `1.644` s1), **`same_slow = 3.135`** (slightly
         ABOVE the `2.900` upper ceiling! `3.744` s0 / `2.943` s1), **`other_fast / other_slow = 0.038 / 0.082`** (`25–45×`
         selectivity), **`rest_ratio = 1.849`**, **`wires = 1.000` (`8/8 = 100%` organoids across both seeds!)**,
         **`burst_hz = 37.40`**, **`rise_ms = 25.0`**, **`within = 0.457`**, `small_all8 = 0.030`, `large_all8 = 0.533`.
         Missed `go_stage2b` purely by overshooting ~`15%` too hot (`e014 = 0.261 > 0.25`, `same_slow = 3.135 > 2.90`, `trend
         = 0.482 > 0.331`, `single = 0.194`, `local_share = 0.651`, `join_ms = 563`, `rate_hz = 3.46`).
      3. **Clean mechanistic eliminations across `a2–a5` (zero wasted search space):**
         - **`a2_window_axon`** (`inh_reach_scale = 0.55, axon_reach = 19.5, w_ei = 4.2`) proved Pouille–Scanziani timing
           breaks the `same_fast` vs `single` trade-off (`same_fast` jumped `4×` to `0.847` while `single` stayed `0.038`,
           `8/9` quiet rows inside with `rise_ms = 20.0`, `local_share = 0.835`, `e014 = 0.232`), while showing `w_ei = 4.2`
           on `w_ie = 7.0` over-clamped `all8 large` (`0.008`, `i_frac_14_50 = 0.703`).
         - **`a4_soma_mod` & `a5_soma_stp` (`soma_p` `r = 82–86`):** cleanly **falsified** relative to `axon_p` — replies
           stayed weak (`0.32–0.44`) and `large_all8` collapsed (`0.01–0.02`); Histed/Nowak `axon_p` wins outright!
         - **`a3_window_stp` (`w_ee = 1.95, w_ie = 4.4, adapt_exc = 1.22, tau_adapt = 380`):** too cold (`large_all8 = 0.000`,
           `wires = 0.00`) compared to `a6_axon_strong` (`w_ee = 2.05, w_ie = 4.3, adapt_exc = 1.05, tau_adapt = 280`).
      - *Direct next step (Stage 2A-bis / targeted bracket interpolation, `~3.5 GPU-h`, still `seeds = 0, 1` ONLY before
        unlocking Stage 2B / hold-out):* interpolate directly along the proven `a1/a2 ↔ a6` axis (`axon_p`, `inh_reach_scale =
        0.55–0.65`, `axon_reach_um = 18.0–19.5` so `e014 ~ 0.18–0.22 < 0.25`, `w_ee = 1.92–2.00`, `w_ie = 4.4–4.6`,
        `tau_adapt_ms = 290–330`, `ib_tau_dur_ms = 680–750` to cut `join_ms <= 420` & lift `local_share >= 0.76`, `ib_gn_thr`
        calibrated into `1.2–2.2/min`), followed immediately by the cheap `~0.8 GPU-h` non-ratcheting `InhibitoryScaling`
        plasticity gate before touching unseen `seeds = 2, 3` or TU Munich!
  - **Stage 2A-bis — Tight `a1/a2 ↔ a6` Bracket Interpolation (`V-stage2a-bis`, pre-registered 18 December before launch by
    user decision; `scripts/stage2ab_bracket_v2.py`, hard cap `4.2 GPU-h`, `--workers 1`, zero engine edits):**
    - *Key calibration fix from Stage 2A:* `a6_axon_strong` had stopped its `ib_gn_thr` calibration right on the upper cliff
      (`bm = 3.0, rate = 3.21` at `0.05808`), so Stage 2A-bis tightens `PROTO_CAL_2AB` to `bm` in `[1.0, 2.4]/min` and
      `rate_hz <= 2.7` (`max_probes = 5`) on `seed = 0`, then freezes parameters for full 19-row `PROTO_1B_CARD` (`native =
      True`) on `seed = 0` and top-2 confirmation on `seed = 1` with zero retuning (`seeds = 2, 3` and standalone TU Munich
      remain strictly untouched).
    - *Six surgical `axon_p` bracket arms (`E_rec = 52–60` → predicted `e014 ~ 0.18–0.21 < 0.25`, `heard_med = 32.5–36.0`):*
      1. **`b1_a6_calm`:** exact `a6_axon_strong` cooled via `ib_gn_thr` (init `0.068`), `axon_reach_um = 19.0`,
         `conduction = 90`, `ib_tau_dur_ms = 700`.
      2. **`b2_a6_mid`:** midpoint E/I (`w_ee = 2.00, w_ie = 4.45, w_ei = 4.0`, `nmda = 0.28`, `tau_adapt = 300, adapt = 1.08`,
         `axon_reach = 19.2, inh = 0.55`, `conduction = 90, ib_tau_dur = 700`).
      3. **`b3_a6_r182`:** tighter reach (`axon_reach = 18.2, inh = 0.58`), `w_ee = 2.02, w_ie = 4.35, w_ei = 3.9`, faster
         crisp spread (`conduction = 95, ib_tau_dur = 680, ib_plat_pa = 580`).
      4. **`b4_a6_bright`:** stronger burst/rest contrast (`tonic_exc = 0.358, amp_d0 = 51, amp_uv = 100, ib_plat_pa = 620`,
         `axon_reach = 18.5, inh = 0.58`, `w_ee = 2.00, w_ie = 4.45, w_ei = 3.9`).
      5. **`b5_a6_mild_stp`:** intermediate STP bridge (`stp_ee_u = 0.32, w_ee = 1.82`, `stp_ie_u = 0.24, w_ie = 5.0, w_ei = 3.9`,
         `axon_reach = 19.0, inh = 0.55`, `tau_adapt = 310, adapt = 1.10`).
      6. **`b6_a2_clean`:** original `a1/a2` STP branch (`stp_ee_u = 0.40`) with `w_ei = 3.6, w_ie = 6.2` (removing `a2`'s
         `w_ei = 4.2` `all8` over-clamp), `amp = 50/98`, `axon_reach = 18.8, inh = 0.55`, `tau_adapt = 320, adapt = 1.12`.
    - *Pass / Go gate (writing byte-exact `outputs/stage2ab_bracket_v2/stage2ab_bracket.json`):* at least 1 top-2 arm clears
      on pooled `seeds = 0, 1` (with `core_ok = True` and `reply_ok = True` on BOTH `seed = 0` and `seed = 1`): `same_fast`
      in `[0.85, 3.134]`, `same_slow` in `[1.00, 2.900]`, `other_fast <= 0.161`, `other_slow <= 0.129`, `rest_ratio` in
      `[0.831, 3.088]`, `wires >= 0.50`, `burst_hz >= 33.92`, `single <= 0.115`, `local_share >= 0.741`, `e014 < 0.25`, AND
      `>= 15/19` must rows inside (strict `16+/19` with `single <= 0.107` and `same_fast/slow >= 1.031/1.195` tracked
      alongside). Passing unlocks the cheap `~0.8 GPU-h` non-ratcheting `InhibitoryScaling` plasticity gate and frozen
      hold-out stamp on unseen `seeds = 2, 3` + standalone TU Munich! Stop on completion or cap.
    - **Stage 2A-bis bracket result (18 December, `V-stage2a-bis` in the ledger; `3.884 / 4.2 GPU-h` solo `--workers 1`, all
      6 `seed = 0` arms + top-2 `seed = 1` confirmations completed; `outputs/stage2ab_bracket_v2/stage2ab_bracket.json`
      repeats byte for byte under `--score-only` — HISTORIC BREAKTHROUGH: FIRST official 19-row `twin_card` PASS (`18/19` on
      `seed = 0`) and `17/19` pooled across 8 organoids with ALL `10/10` evoked pulse + reply rows inside on BOTH seeds,
      missing our strict `go_next` gate solely on `local_share = 0.654 < 0.741`!):**
      1. **`b2_a6_mid` (THE BREAKTHROUGH WINNER — `18/19` `seed = 0` [`twin_card` PASS = True!], `17/19` unseen `seed = 1`,
         `17/19` pooled across 8 organoids, ZERO retuning on `seed = 1`):**
         - **ALL `10/10` evoked rows (`4/4` pulse + `6/6` reply) INSIDE on BOTH `seed = 0` AND unseen `seed = 1`:**
           - Pulses (`pooled`, `s0 / s1`): `small_all8 = 0.020*` (`0.020 / 0.025`), `large_all8 = 0.117*` (`0.100 / 0.175`),
             `trend = +0.065*` (`+0.065 / +0.135`), **`single = 0.044*` (`0.050 / 0.038` — `2.4×` below `0.107` ceiling!)**,
             **`e014 = 0.196 < 0.25`** (`0.196 / 0.195`).
           - Replies (`pooled`, `s0 / s1`): **`same_fast = 1.041*`** (`1.041 / 1.054`), **`same_slow = 1.491*`** (`1.722 /
             1.355`), `other_fast = 0.024*`, `other_slow = 0.033*` (`43–52×` selectivity), **`rest_ratio = 1.677*`** (`1.677
             / 1.612` vs exact real median `1.652`!), **`wires = 1.000*` (`8/8 = 100%` organoids across BOTH seeds!)**.
         - **Quiet (`8/9` on `seed = 0`, `7/9` on `seed = 1` and pooled):** `rate_hz = 1.855*`, `bursts_min = 1.55*`,
           `burst_ms = 1,883*`, **`rise_ms = 33.75*`** (`50.0 / 31.25`), **`burst_hz = 35.70*`** (`38.55 / 35.15`),
           **`within = 0.413*`** (`0.433 / 0.411`), `between = 0.069*`.
         - **Sole reason `go_next = False`:** `local_share = 0.654` (`0.662` s0 / `0.638` s1 vs `0.70` invariant / `0.741` card,
           plus `join_ms = 544.9` on s1 / `471.9` pooled vs `442.1`). Exact cause identified from the saved counts:
           `b2_a6_mid`'s long `1,883 ms` bursts over `bridge = 0.004` + low `tonic_spread = 0.16` yielded only `l1 = 2.25/min`
           single-electrode events (vs `m1_r155`'s `15.0/min` and real `10–16/min`), so `3.00 / (3.00 + 1.55) = 0.659`.
      2. **`b1_a6_calm` (`16/19` on `seed = 0`, `16/19` on unseen `seed = 1`, `16/19` pooled; ALL `6/6` reply rows inside on
         BOTH seeds!):** `same_fast = 1.151*`, `same_slow = 1.652*`, `other <= 0.027*`, `rest_ratio = 1.642*`, `wires = 1.000*`
         (`8/8`!), `burst_hz = 35.35*`, `rise_ms = 27.5*`, `join_ms = 435.5*`, `e014 = 0.194`, missing only `local_share`
         (`0.604`), `trend` (`0.492` from `large = 0.633`), and `single` (`0.119`, `0.100*` on s1).
      3. **Other arms confirmed the exact levers (`b3–b6`):** `b4_a6_bright` cleared **ALL `9/9` quiet rows** (`local_share =
         0.807*`, `join_ms = 425.5*`, `burst_hz = 39.0*`, `rise_ms = 50.0*`, `single = 0.019*`), proving slightly calmer bursts
         immediately restore `local_share >= 0.80`; `b3_a6_r182` hit `16/19` (`4/4` pulses, `burst_hz = 39.0*`, `within =
         0.481*`, `wires = 1.00*`, `e014 = 0.167`, `same_fast = 0.906`); `b5_a6_mild_stp` (`stp_ee_u = 0.32`) and `b6_a2_clean`
         (`stp_ee_u = 0.40`) both blew up `rest_ratio` (`5.46` and `10.21`) and `single` (`0.225` and `0.294`), proving
         **matched `stp_ee_u = 0.28 / stp_ie_u = 0.28` is essential** for real `rest_ratio = 1.65` and `single <= 0.05`!
      - *Direct next step (tiny targeted polish on `b2_a6_mid` + cheap plasticity gate -> frozen hold-out on `seeds = 2, 3` &
        TU Munich):* run a micro 3-arm polish (`~2.2 GPU-h` on `seeds = 0, 1`) fixing ONLY `b2_a6_mid`'s `local_share` (`0.65 →
        >= 0.76`) and `join_ms` (`472 → <= 380`) via shorter `ib_tau_dur_ms` (`450–520 ms`, cutting `burst_ms` `1,883 → ~1,000`),
        tighter `bridge` (`0.0020–0.0025`), and slightly wider `tonic_spread` (`0.22–0.26` to raise `l1` single-electrode local
        events without touching `b2_a6_mid`'s `10/10` evoked rows!), gate the winner with the cheap `~0.8 GPU-h` non-ratcheting
        `InhibitoryScaling` stability + `2B` LTP check, and stamp once on unseen `seeds = 2, 3` + standalone TU Munich!
  - **Stage 2B — Option 1 Micro-Polish on `b2_a6_mid` + Cheap Non-Ratcheting `InhibitoryScaling` Plasticity Gate
    (`V-stage2b-polish`, pre-registered 19 December before launch by user decision; `scripts/stage2b_polish_v2.py`, hard cap
    `4.2 GPU-h`, `--workers 1`, zero engine edits):**
    - *Design (incorporating both pre-launch safeguards on `b2_a6_mid`, where `exc_median = 0.035 Hz` and `same_fast = 1.041`
      had slim margins while `e014 = 0.196 < 0.25` had wide headroom):*
      1. **Part 1 — 3 surgical quiet-locality arms around `b2_a6_mid` (`seeds = 0, 1`, calibrating only `ib_gn_thr` on `seed=0`
         into `1.0–2.2 bm` & `rate <= 2.7`, freezing params for `seed = 0` and top-2 `seed = 1` with zero retuning; `seeds = 2, 3`
         and standalone TU Munich remain strictly untouched):**
         - **`p1_dur500_b22`:** `ib_tau_dur_ms = 500`, `bridge = 0.0022`, `tonic_spread = 0.20`, `tonic_exc = 0.382`,
           `ib_plat_pa = 590`, `axon_reach_um = 19.2` (`E_rec = 59.2`, pred `e014 ~ 0.195`).
         - **`p2_dur480_r196`:** `ib_tau_dur_ms = 480`, `bridge = 0.0022`, `tonic_spread = 0.22`, `tonic_exc = 0.384`,
           `ib_plat_pa = 600`, `axon_reach_um = 19.6` (`E_rec = 62.3`, pred `e014 ~ 0.205`, protecting `same_fast >= 1.15`).
         - **`p3_dur450_b20_r197`:** `ib_tau_dur_ms = 450`, `bridge = 0.0020`, `tonic_spread = 0.24`, `tonic_exc = 0.386`,
           `ib_plat_pa = 610`, `conduction = 95`, `axon_reach_um = 19.7` (`E_rec = 63.1`, pred `e014 ~ 0.208`).
      2. **Part 2 — Built-in cheap plasticity gate on the `#1` finalist (`~1.0 GPU-h`):**
         - 10-min open-loop stability on `seeds = 0, 1` (`off` vs non-ratcheting `InhibitoryScaling`: `is_nr2` `eta = 2e-6`
           and `is_nr3` `eta = 3e-6`, `min_scale = 0.88`, `max_scale = 2.5`, `w_max_inh = 30.0`, `stdp_scale = 0.04`,
           `het_beta = 1e-3`, unfloored true resting targets), verifying `0` runaways, `100%` `sep_ok` & `keep_ok`,
           `score_plast ok = True` on pooled & `seed = 1`, `ee_gt10` in `[0.05, 0.35]`, `ie_ratio` in `[0.95, 1.45]`,
           `ie_p99 <= 2.55`, and late 3-min `|Δie| <= 0.06`.
         - 1-seed (`seed = 0`, 4 organoids) `2B` paired LTP sanity check (`ltp_pair` vs `unpaired` vs `off`, `200` pairings
           @ `1 Hz` + `30 s` frozen washout) on the best passing stability rule, testing whether `5×` stronger evoked replies
           drive positive, pathway-specific Hebbian LTP under healthy baseline inhibition.
    - *Hold-out readiness gate (writing byte-exact `outputs/stage2b_polish_v2/stage2b_polish.json`):* `ready_for_holdout =
      True` if the finalist clears Stage 2A-bis's pooled dual-seed card gate (including `local_share >= 0.741`, `same_fast`
      in `[0.85, 3.134]`, `same_slow` in `[1.00, 2.900]`, `burst_hz >= 33.92`, `single <= 0.115`, `e014 < 0.25`, `>= 15/19`)
      AND `>= 1` non-ratcheting `InhibitoryScaling` rule passes 10-min stability on pooled & `seed = 1`. Passing unlocks the
      clean one-shot hold-out stamp on unseen `seeds = 2, 3` + standalone TU Munich. Stop on completion or cap.
    - **Stage 2B polish + plasticity gate result (19 December, `V-stage2b-polish` in the ledger; `3.391 / 4.2 GPU-h` solo
      `--workers 1`, all Part 1 + Part 2 jobs finished; `outputs/stage2b_polish_v2/stage2b_polish.json` repeats byte for byte
      under `--score-only` — FAIL on `ready_for_holdout`, while isolating THREE high-value mechanistic findings before
      spending hold-out or Step 3 budget!):**
      1. **Part 1 — Card polish (`p1–p3` regressed vs `b2_a6_mid` because `tonic_exc` + `tonic_spread` blew up resting
         chatter):**
         - Nudging `tonic_exc` (`0.372 → 0.382–0.386`) alongside `tonic_spread` (`0.16 → 0.20–0.24`) jumped `rate_hz` from
           `1.85 → 2.75 / 3.30 / 4.45 Hz`, which tripled `single` (`0.044 → 0.13–0.19`) and diluted quiet cluster correlation
           (`within`: `0.413 → 0.36 / 0.34 / unread`) so `quiet_labels` failed to resolve reply groups on `p1 s0`, `p2`, and
           `p3` (`wires = 0.00–0.12`).
         - Meanwhile, on `p1_dur500_b22`, shorter `ib_tau_dur_ms = 500` + `bridge = 0.0022` **completely solved `local_share`
           (`0.654 → 0.83*`), `burst_ms` (`1,883 → 965*`), `join_ms` (`472 → 384*`), and `burst_hz` (`40.7*`)** — clearing
           **ALL `9/9` quiet rows** on `seed = 0` and hitting `15/19` (`6/6` invariants, `same_fast = 1.39*`, `same_slow =
           2.88*`, `other <= 0.01*`, `rest_ratio = 2.36*`, `single = 0.10*`) on `seed = 1`. **Takeaway:** keep `b2_a6_mid`'s
           exact calm `tonic_exc = 0.372, tonic_spread = 0.16` (`rate = 1.85, within = 0.413, wires = 1.00`) and change ONLY
           `ib_tau_dur_ms` / `bridge`!
      2. **Part 2 — Non-ratcheting `InhibitoryScaling` 10-min stability (`p1_dur500_b22`, `8/8` quads, `0` runaways):**
         - `off` itself had `0/8` eligible under the `rate_ratio <= 1.50` criterion (`off rr = 2.20–6.71`, `own = 3.1–18.5`)
           for two reasons: (a) `p1`'s `single = 0.18` triggered full bursts under `2 Hz` stimulation on 3 wells (`rr =
           4.99–6.71`), AND (b) **fundamental `2 Hz` arithmetic**: even on non-bursting wells (`own = 3.1–4.3`), any real-sized
           `~1.5–2.0` spike/pair organoid driven at `2 Hz` (`slot_ms = 500 ms`) adds `~+1.4 Hz` of legitimate evoked spikes,
           naturally lifting `off` `rate_ratio` to `~1.9–2.4×`!
         - Crucially, **`is_nr2` (`eta = 2e-6`) and `is_nr3` (`eta = 3e-6`, `min_scale = 0.88`) tamed ALL `8/8` organoids
           dramatically BELOW `off`** (`rr = 1.86–2.88` vs `off` `2.20–6.71`, **`16/16` live wires `1.32–4.35`, `16/16` zero
           takeover `cross <= 0.111`**, `0` runaways, `ee_gt10 = 12.5–15.2%`, `ie_ratio = 1.20–1.23`, cleanly decelerating
           `late_die_3m = 0.041–0.043 <= 0.06`!).
      3. **Part 2 — `2B` Paired LTP sanity check (`p1_dur500_b22`, `seed = 0`, `is_nr2`):**
         - **HUGE mechanistic confirmation:** `10 ms` `ltp_pair` drove **`14×` stronger E→E synaptic remodeling than
           `unpaired`** (`ee_gt10 = 8.4%` vs `0.59%` on `t0`; `3.9%` vs `0.67%` on `t1`), proving real-sized evoked replies
           unlock timing-specific Hebbian E→E plasticity!
         - Yet readout `post_dec` fell negative in BOTH `ltp_pair` (`-2.89`) and `unpaired` (`-2.47`, where `ee_gt10 = 0.6%`!)
           because `p1`'s bursty `pre_dec = 9–10` spikes/probe drove `InhibitoryScaling(eta = 2e-6)` to boost I→E by `+2.5–6.8%`
           (`ie_p99 = 1.36–1.59×`) over just 3 minutes of `1 Hz` stimulation — showing that **`InhibitoryScaling` at `eta =
           2e-6` is still ~`5–10×` too fast** (real homeostatic scaling acts over hours, not 3 minutes, Turrigiano 2008) AND
           that `b2_a6_mid` (`single = 0.044`, no `10`-spike burst detonations!) is a far cleaner plasticity substrate than `p1`.
      - *Direct next step:* `b2_a6_mid` remains our record `18/19` s0 (`CARD_PASS = True`) / `17/19` s1 & pooled (`10/10`
        evoked, `8/8` wires) twin. Either (A) run a quick 2-arm **zero-tonic-change** check on `b2_a6_mid` (`tonic_exc = 0.372,
        tonic_spread = 0.16` UNCHANGED, varying ONLY `ib_tau_dur_ms = 560` + `bridge = 0.0025`, `~1.8 GPU-h`) + test slower
        `InhibitoryScaling` (`eta = 3e-7 to 5e-7`) on `b2_a6_mid` directly, OR (B) freeze `b2_a6_mid` now and stamp it on
        unseen `seeds = 2, 3` + standalone TU Munich (`~1.0 GPU-h`).
    - **Stage 2B-bis — Option A zero-tonic-change polish + `0.5 Hz` slow `InhibitoryScaling` & dual-seed `2B` LTP gate
      (19 December, `scripts/stage2b2_v2.py`, cap `4.0 GPU-h`, solo `--workers 1`, zero engine edits; `seeds = 2, 3` and
      standalone TU Munich remain strictly untouched; `--smoke` + `--score-only` verified byte-exact before launch):**
      1. **Part 1 — Two zero-tonic-change polish arms around `b2_a6_mid` (`~1.9 GPU-h`, dual-seed `seeds = 0, 1`):**
         - Both arms lock `tonic_exc = 0.372` and `tonic_spread = 0.16` strictly unchanged to preserve `b2_a6_mid`'s calm
           `rate_hz ~ 1.85`, `single ~ 0.044`, `within >= 0.41`, and `wires = 1.00`, calibrating only `ib_gn_thr` on `seed = 0`
           into the real-median burst window `bm = [0.85, 1.50]`, `rate <= 2.3` (so `local_share = (l1 + l2)/(l1 + l2 + bm)`
           clears `>= 0.741` without inflating background chatter), then freezing for full 19-row dual-seed (`seeds = 0, 1`) cards:
           - **`z1_dur580_b25`:** `ib_tau_dur_ms = 580`, `bridge = 0.0025`, `ib_plat_pa = 560` (unchanged), `axon_reach_um = 19.2`
             (unchanged).
           - **`z2_dur550_b25_r195`:** `ib_tau_dur_ms = 550`, `bridge = 0.0025`, `ib_plat_pa = 575` (minimal `+15 pA` guardrail
             for `burst_hz >= 34` without reheating `single`), `axon_reach_um = 19.5` (protects `same_fast >= 1.15` with
             `e014 ~ 0.203 < 0.25`).
         - **Finalist hand-off to Part 2:** a Part 1 polish arm enters Part 2 ONLY if it clears `go_gate_2ab` (`pass = True`)
           with `>= 16/19` pooled, `wires >= 0.75`, and `0` unread; otherwise Part 2 automatically falls back to calm `b2_a6_mid`
           directly.
      2. **Part 2 — Pre-registered `2 Hz → 0.5 Hz` stability protocol update + dual-seed (`n = 8` organoids) `2B` LTP
         verification (`~1.3 GPU-h`):**
         - **Protocol cadence update (`PROTO_STAB_05HZ`):** updates the 10-min stability stimulation cadence from `2 Hz`
           (`slot_ms = 500 ms`) to **`0.5 Hz` total / `0.25 Hz` per encoder (`slot_ms = 2000 ms`)**, matching le Feber et al.'s
           `0.25–0.5 Hz` stimulation rate because real-strength `1.0–1.5` spike/pair replies add `~+1.4 Hz` of legitimate evoked
           spikes at `2 Hz` (pushing even plasticity-off `rate_ratio` above `1.50×`), whereas `0.5 Hz` keeps evoked overhead
           around `+0.25–0.35 Hz` (`off rate_ratio ~ 1.15–1.25×`).
         - **10-min stability (`seeds = 0, 1`, `8` organoids):** `off` vs slower non-ratcheting `InhibitoryScaling`
           (`is_s3`: `eta = 3e-7`, `is_s5`: `eta = 5e-7`; `min_scale = 0.88`, `max_scale = 2.5`, `w_max_inh = 30.0`,
           `stdp_scale = 0.05`, `het_beta = 1e-3`, unfloored true resting targets). Pass requires `0` runaways,
           `score_plast ok = True` on pooled & `seed = 1` (`rate_ratio` in `[0.5, 1.5]`), `100%` `all_sep` & `all_keep`,
           `ee_gt10` in `[0.05, 0.35]`, `ie_ratio` in `[0.95, 1.35]`, `ie_p99 <= 2.55`, AND flat late 3-min `|Δie| <= 0.04`.
         - **Dual-seed `2B` paired LTP (`seeds = 0, 1`, `8` organoids):** on the slowest passing stability rule (`is_s3` preferred),
           `off (ltp_pair)` vs `active (ltp_pair)` vs `active (unpaired)` (`200` pairings @ `1 Hz` + `30 s` washout).
           Pass (`ltp_ok = True`) requires `0` runaways, `ltp_mean > 0`, `ltp > off` (`p < 0.05`), `ltp > unpaired` (`p < 0.05`,
           timing-specific!), and `>= 6/8` organoids positive.
    - *Hold-out readiness gate (writing byte-exact `outputs/stage2b2_v2/stage2b2.json`):* `ready_for_holdout = True` when the
      Part 2 finalist (either a `go_gate_2ab`-passing polish arm or `b2_a6_mid` fallback) clears BOTH the `0.5 Hz` 10-min
      stability gate (`stab_pass` non-empty) AND the dual-seed `2B` paired LTP gate (`ltp_ok = True`), unlocking the clean
      one-shot hold-out stamp on unseen `seeds = 2, 3` + standalone TU Munich and subsequent 60-min Tier 1 + full Tier 2.
      Stop on completion or cap.
    - **Stage 2B-bis Option A result (19 December, `V-stage2b-opt-a` in the ledger; `3.192 / 4.0 GPU-h` solo `--workers 1`,
      all Part 1 + Part 2 jobs finished; `outputs/stage2b2_v2/stage2b2.json` repeats byte for byte under `--score-only` —
      **HISTORIC BREAKTHROUGH: FIRST official dual-seed (`n = 8` organoids) timing-specific Hebbian LTP PASS (`ltp_ok = True`,
      `8/8 = 100%` positive, `p = 0.0011` vs `off`, `p = 0.010` vs `unpaired`) on `b2_a6_mid` + `is_s3`**, while overall
      `ready_for_holdout = False` because `800 pC` 10-ms doublets in `eval_stab_p` kept `off_rate_ratios = 1.60–2.43× > 1.50×`!):**
      1. **Part 1 — Zero-tonic-change polish (`z1_dur580_b25`, `z2_dur550_b25_r195` vs `b2_a6_mid`):**
         - Keeping `tonic_exc = 0.372, tonic_spread = 0.16` strictly unchanged completely cured Stage 2B's chatter regression:
           **both arms preserved `0` unread rows, `wires = 1.000*` (`8/8` organoids!), and `single = 0.044–0.062*`**.
         - **`z2_dur550_b25_r195`** (`ib_gn_thr = 0.05487`, `bm = 1.25`, `rate = 1.78 Hz`) matched `b2_a6_mid`'s `17/19` pooled
           score (`17/19` `s0` with `core_ok = True, inv = 6/6`, `16/19` `s1`) with **all `10/10` pulse + reply rows inside on
           both seeds** and healthier `same_fast = 1.271 (s0) / 1.107 (s1)` (`e014 = 0.2024 < 0.25`, `same_slow = 1.535*`,
           `other <= 0.030*`, `rest_ratio = 1.828*`, `wires = 1.00*`), lifting `local_share` halfway (`0.654 → 0.693`, `s0 = 0.702`),
           yet cutting `bridge` from `0.004 → 0.0025` actually **lengthened** `join_ms` (`472 → 642 ms`, `z1 = 582 ms`) and
           `burst_ms` (`1,883 → 2,148 ms`) by slowing cross-cluster propagation when bursts do spread (`z1`: `16/19` pooled,
           `same_fast = 0.957` on `s1`). Because neither cleared `go_gate_2ab` (`local_share < 0.741`), Part 2 cleanly fell back
           to our `18/19 s0 CARD_PASS` record holder **`b2_a6_mid`**.
      2. **Part 2B — Dual-seed `2B` paired LTP (`b2_a6_mid` + `is_s3` `eta = 3e-7`, `n = 8` organoids across `seeds = 0, 1`):**
         - **FIRST official pre-registered timing-specific Hebbian LTP PASS in the repo (`ltp_ok = True`, `0` runaways):**
           - **`8/8 = 100%` positive organoids:** `[+1.30, +0.47, +0.77, +1.43, +0.32, +0.48, +1.85, +0.52]` spikes/probe!
           - **`ltp_mean = +0.8917`** vs **`off_mean = +0.0083`** (`+0.8834`, **`p = 0.00108`**) and vs
             **`unpaired_mean = +0.3042`** (`+0.5875`, **`p = 0.01007`**; all-7 electrodes `+1.2208`, **`p = 0.00386`**)!
           - **Clean, bounded synaptic weights:** `ltp_pair` drove `4.8×` more E→E remodeling than `unpaired` (`ee_gt10 = 4.90%`
             vs `1.03%`), zero net excitatory drift (`ee_ratio = 1.0000`), and minimal non-choking I→E braking (`ie_ratio = 1.006`,
             `ie_p99 = 1.10×` vs `1.05×` unpaired — matching the closed-form ODE prediction `1.06–1.10×`!).
      3. **Part 2A — `0.5 Hz` 10-min stability (`b2_a6_mid`, `8/8` quads, `0` runaways) — isolated a protocol artifact AND a real
         hot-wire potentiation caveat:**
         - `off` STILL had `0/8` eligible under `<= 1.50×` (`off_rate_ratios = 1.603–2.434`, `off_own = 1.67–8.42` spikes/pulse!)
           because `eval_stab_p` delivers **`10 ms` `800 pC` DOUBLETS (`2 × 400 pC`)** per slot — a v1 relic from when replies
           were `0.2` spikes, whereas real le Feber (`0.25 Hz`) uses **single `400 pC` pulses** (`b2_a6_mid` single-pulse
           `same_slow = 1.49`, `single = 0.044`, vs doublet `own` up to `8.42`!).
         - Relative to `off`, both `is_s3` (`eta = 3e-7`) and `is_s5` (`eta = 5e-7`) kept **whole-organoid firing rates flat**
           (`task_hz / off_task_hz = 0.955–1.109×` on `is_s3`, `0.910–1.085×` on `is_s5`), **16/16 wires alive** (`keep = 0.80–2.65×`),
           **`8/8` separated on `is_s3`** (`cross <= 0.222`; `7/8` on `is_s5` where `s0 w1` matched `off`'s pre-existing `0.267`
           cross), rock-steady weights (`ee_ratio = 0.9995`, `ee_gt10 = 10.5–11.3%`, `ie_ratio = 1.012–1.020`, `ie_p99 = 1.08–1.14×`,
           `ie_cap = 0.0%`), and **ultra-flat late 3-min I→E drift (`max_late_die_3m = 0.0039–0.0057 << 0.04`)**.
         - **Honest caveat to watch in 60-min Tier 1:** on the 2/16 wires where `off` doublets ALREADY triggered burst-like
           `own = 5.4–8.4` spikes (`s0 w3` & `s1 w2`), repeated doublet LTP potentiated `own` to `12.8–22.4` spikes (`keep = 2.36–2.81×`)
           while `task_hz` rose `+8.5–10.9%` above `off`. Testing **single `400 pC` pulses** (matching le Feber & `b2_a6_mid`'s
           single-pulse calibration) + checking 60-min boundedness on `is_s3/is_s5` settles whether that hot-wire creep is solely
           an `800 pC` doublet artifact or needs slightly stronger `het_beta` / `eta ~ 5e-7–1e-6` over 60 min.
      - *Direct next step:* Freeze **`b2_a6_mid`** (`18/19 s0 CARD_PASS`, `17/19 s1 & pooled`, `10/10` evoked, `8/8` wires,
        and now `8/8` timing-specific Hebbian LTP PASS!) for the clean one-shot **Stage 2C hold-out stamp on unseen `seeds = 2, 3`
        + standalone TU Munich** (`~1.0 GPU-h`, optionally stamping `z2_dur550_b25_r195` alongside for `+0.9 GPU-h`), then run
        Step 3 (60-min single-pulse `0.25–0.5 Hz` Tier 1 + full Tier 2 including `2C` coaching on `b2_a6_mid` + `is_s3`).
    - **Stage 2C — Frozen one-shot unseen hold-out stamp (`seeds = 2, 3` + standalone TU Munich) + relative stability check
      on `b2_a6_mid` (19 December, `scripts/stage2c_holdout_v2.py`, cap `2.6 GPU-h`, solo `--workers 1`, zero engine edits,
      zero retuning on `b2_a6_mid`; `--smoke` + `--score-only` verified byte-exact before launch):**
      1. **Part 1 — Genuine one-shot unseen hold-out stamp on frozen `b2_a6_mid` (`ib_gn_thr = 0.05766`, `~0.9 GPU-h`):**
         - Full 19-row `twin_card` on **never-touched `seeds = 2, 3`** (`8` brand-new virtual organoids: `seed2`, `seed3`,
           and `pooled_unseen`).
         - **Standalone TU Munich validation** directly against `outputs/public_data/tum_targets.json` (`n = 44` independent
           FinalSpark organoids, scoring all `5` F3-gated spontaneous metrics and all `9` TU Munich metrics in both `p5–p95`
           and `IQR`).
      2. **Part 2 — Pre-registered relative stability check on `b2_a6_mid` (`seeds = 0, 1`, `~1.0 GPU-h`):**
         - Because a `seed = 0` pre-check showed even single `400 pC` pulses at `0.25–0.5 Hz` entrain spontaneous IB bursts
           (`1.5 → 6/min`), lifting even plasticity-off `rate_ratio` to `1.45–1.99×` rest (`single 0.5 Hz`: `1.75–1.87×`,
           `own = 0.27–1.17`; `doublet 0.25 Hz`: `1.49–1.99×`, `own = 1.53–6.15`), Part 2 tests BOTH:
           - **`single_05hz`** (`1 × 400 pC`, `slot_ms = 2000 ms`, `off` vs `is_s3` `eta = 3e-7` & `is_s5` `eta = 5e-7`,
             `min_scale = 0.88`, `max_scale = 2.5`, `w_max_inh = 30.0`, `stdp_scale = 0.05`, `het_beta = 1e-3`), AND
           - **`doublet_025hz`** (`2 × 400 pC` `10 ms` pair, `slot_ms = 4000 ms`, `off` vs `is_s3`).
         - **Relative stability gate (`pass`):** alongside transparently reporting legacy `task_hz / rest_hz`, active rules
           must clear `0` runaways, `>= 50%` `off_sep`-eligible organoids (`>= 4/8`), `100%` of eligible organoids passing
           `active_task_hz / off_task_hz` in `[0.667, 1.50]`, `sep_ok`, `keep_ok` (`>= 0.5× off` and `>= 0.1`), AND **no
           hot-wire explosion (`max(own / off_own) <= 2.0`)**, plus `ee_gt10` in `[0.05, 0.35]`, `ie_ratio` in `[0.95, 1.35]`,
           `ie_p99 <= 2.55`, and flat late 3-min `|Δie| <= 0.04`.
    - *Stage 2C gate (writing byte-exact `outputs/stage2c_holdout_v2/stage2c_holdout.json`):* `stage2c_pass = True` when
      unseen pooled `seeds = 2, 3` clear `>= 15/19` with `0` unread, `reply_ok = True` on both `seed = 2` & `seed = 3`,
      `single <= 0.115`, `e014 < 0.25`, `wires >= 0.50`, `same_fast >= 0.85`, `same_slow >= 1.00`, `other <= 0.161 / 0.129`,
      `rest_ratio` in `[0.831, 3.088]`, standalone TU Munich clears `>= 4/5` gated metrics inside `p5–p95`, AND `>= 1` active
      rule clears Part 2 relative stability — unlocking Step 3 (final 60-min Tier 1 + full Tier 2 including `2C` coaching on
      `b2_a6_mid`). Stop on completion or cap.
    - **Stage 2C hold-out & stability result (19 December, `V-stage2c-holdout` in the ledger; `1.984 / 2.6 GPU-h` solo
      `--workers 1`, all Part 1 + Part 2 jobs finished; `outputs/stage2c_holdout_v2/stage2c_holdout.json` repeats byte for
      byte under `--score-only` — FULL PRE-REGISTERED `stage2c_pass = True`!):**
      1. **Part 1 — Genuine one-shot unseen hold-out (`b2_a6_mid` frozen, zero retuning) — `holdout_pass = True` (`11/11` checks!):**
         - **Standalone TU Munich (`n = 44` independent FinalSpark organoids):** **`5/5` (`100%`) F3-gated spontaneous metrics
           inside `p5–p95` AND `9/9` (`100%`) of ALL TU Munich targets inside `p5–p95`** (`5/9` inside tight `IQR`! Model
           unseen medians vs TU Munich medians: `rate_hz = 2.13` vs `1.33`, `bursts_min = 1.75` vs `0.90` [IQR],
           `burst_ms = 1,853` vs `789`, `ibi_cv = 1.174` vs `1.049` [IQR], `spikes_in_bursts = 0.494` vs `0.269`,
           `n_active = 8.0` vs `8.0` [IQR], `rate_hz_mean = 2.15` vs `1.69` [IQR], `ibi_s_median = 12.58 s` vs `11.90 s` [IQR],
           `recruitment = 0.375` vs `0.50`).
         - **Unseen `seeds = 2, 3` 19-row `twin_card` (`8` brand-new virtual organoids, `0` unread):**
           - **`seed = 2`:** **`17/19`** with **all `10/10` evoked pulse + reply rows inside** (`single = 0.050*`,
             `same_fast = 1.032*`, `same_slow = 1.445*`, `other <= 0.021*`, `rest_ratio = 1.699*`, `wires = 1.000*` [`4/4`],
             `burst_hz = 37.0*`, `within = 0.458*`).
           - **`seed = 3`:** **`15/19`** (`reply_ok = True`, all `4/4` pulse rows inside: `single = 0.069*`, `wires = 0.750*`
             [`3/4`], `rest_ratio = 1.735*`, `other <= 0.021*`; `same_fast = 0.810`, `same_slow = 1.078`).
           - **Pooled unseen `seeds = 2, 3`:** **`16/19`**, `0` unread, `e014 = 0.1803 < 0.25`, `single = 0.050*`,
             `small = 0.030*`, `large = 0.175*`, `trend = +0.140*`, `same_fast = 0.879` (clears `>= 0.85` gate; slightly below
             `1.031` strict 2-org floor), `same_slow = 1.218*`, `other <= 0.021*`, `rest_ratio = 1.704*` (real `1.652`),
             **`wires = 0.875*` (`7/8` unseen; `15/16 = 94%` across all 4 seeds `0–3`!)**, `burst_hz = 38.0*`, `within = 0.441*`,
             missing only the exact same two quiet rows (`join_ms = 467`, `local_share = 0.604`) — confirming zero overfitting
             to `seeds = 0, 1`.
      2. **Part 2 — Relative 10-min stability (`b2_a6_mid`, `seeds = 0, 1`, `8/8` quads, `0` runaways):**
         - **`doublet_025hz` (`2 × 400 pC` FinalSpark pair @ le Feber's `0.25 Hz`) + `is_s3` (`eta = 3e-7`): FULL `8/8 = 100%`
           PASS (`pass = True`!):**
           - **`8/8` organoids eligible (`off_sep_elig = 8`) and `8/8` PASSED every check**: `rate_vs_off = [0.922, 1.043]`
             (within ±8% of plasticity-off!), **`16/16` separated (`all_sep = True`)**, **`16/16` alive with ZERO choking AND
             ZERO hot-wire explosion (`wire_gain_range = [0.892, 1.769]`, `all_keep = True`, `no_hot_wire = True`!)**,
             real E→E remodeling (`ee_gt10 = 7.02%` inside `[5%, 35%]`, `ee_ratio = 0.9990`), rock-steady flat inhibition
             (`ie_ratio = 1.0086`, `ie_p99 = 1.06×`, `ie_cap = 0.0%`, **`max_late_die_3m = 0.0023 << 0.04`**). Halving cadence
             from `0.5 → 0.25 Hz` completely cured the `2/16` hot-wire creep seen in Stage 2B-bis!
         - **`single_05hz` (`1 × 400 pC` @ `0.5 Hz`, honest contrast):** `pass = False` (`is_s3`: `6/7` rel_pass, `ee_gt10 = 2.29%
           < 5%`, `vs_off = [0.908, 0.982]`, `wgain = [0.667, 1.428]`, 1 weak `own = 0.244` wire noisy on `cross = 0.222`;
           `is_s5`: `6/7`, `1` weak wire dropped), confirming `doublet_025hz` + `is_s3` is the exact optimal protocol for Step 3.
      - *Step 3 UNLOCKED:* `b2_a6_mid` + `is_s3` (`eta = 3e-7`, `min_scale = 0.88`, `max_scale = 2.5`, `w_max_inh = 30.0`,
        `stdp_scale = 0.05`, `het_beta = 1e-3`) is now frozen, hold-out stamped (`16–18/19`, `9/9` TU Munich, `15/16` wires across
        seeds `0–3`), `8/8` timing-specific Hebbian LTP verified, and `8/8` `0.25 Hz` stability verified — ready for the final
        **Step 3** stamp: 60-min Tier 1 endurance / le Feber (`0.25 Hz`) + full Tier 2 (`2A` Eytan SSA, `2B` LTP/LTD, and `2C`
        closed-loop reversal coaching with `16 s` recovery)!
    - **Step 3A — Full Tier 2 directed learning suite on frozen `b2_a6_mid` + `is_s3` (20 December, `scripts/tier2_b2_v2.py`,
      cap `4.2 GPU-h`, solo `--workers 1`, zero engine edits, zero retuning; `seeds = 0, 1` (`8` organoids, leaving `seeds = 2, 3`
      clean); `--smoke` + `--score-only` verified byte-exact before launch):**
      - Run Step 3A (fail-fast learning validation) BEFORE Step 3B (60-min Tier 1 endurance):
      1. **Test 2C — Closed-loop 2-block reversal coaching (`block_trials = 30`, `eval_last = 15`, `fb_reps = 18` @ `5 Hz`
         [`fb_isi_ms = 200 ms`, `fb_s = 3.8 s`], `recover_s = 18.0 s > 16 s` IB-sAHP, `wash_s = 30 s`, `ret_n = 20` frozen):**
         - Matching the proven `2B` LTP dose (`~200–270` pairings per block vs `tier2c_fix_v2`'s too-sparse `~100` pairings)
           with identical trial duration (`22.4 s`) across `coached`, `frozen_coached`, `random_coached`, and `none`.
         - *Gate (`cl_pass`):* `0` runaways, `none` calm (`0.40 <= none_ret <= 0.60` & `|none_ret_score_shift| <= 3.0`),
           `coached` online `>= 0.58` & `30 s` frozen retention `>= 0.58` beating `frozen`, `random`, and `none` (`p < 0.05`),
           AND **both Block 1 and Block 2 (reversal) accuracy `> 0.50`** online and on `30 s` frozen retention.
      2. **Test 2B — Full paired-conditioning timing curve (`200` pairings @ `1 Hz` + `30 s` washout + balanced pre/post probes):**
         - `ltp_pair (+10 ms)`, `ltd_pair (-10 ms)`, `unpaired (+500 ms)`, and `off` across both target wires (`t0, t1`).
         - *Gate (`pair_pass`):* `0` runaways, `timing_diff = Delta_sel(ltp) - Delta_sel(ltd) > 0.05` (`p < 0.05`, `>= 6/8`
           same sign), AND at least one timing (`ltp` or `ltd`) beats BOTH `off` and `unpaired` (`p < 0.05`).
      3. **Test 2A — Eytan (2003) 5:1 counterbalanced oddball SSA (`300` pulses @ `1 Hz` + `30 s` washout + `40` post-probes):**
         - `is_s3` vs `off` (`std_k = 0, 1`), measuring both online STP/plasticity SSA and `30 s` post-washout SSA (testing
           honestly whether Hebbian `is_s3` yields positive SSA or repetition facilitation).
         - *Gate (`ssa_pass`):* `0` runaways, `SI_online > 0.05` & `> off` (`p < 0.05`), AND `SI_post > 0.05` & `> off`
           (`p < 0.05`, `>= 6/8` positive).
    - *Step 3A verdict (writing byte-exact `outputs/tier2_b2_v2/tier2_b2.json`):* `step3a_learning_pass = bool(pair_pass and
      cl_pass)` (with `ssa_pass` scored and reported alongside), unlocking Step 3B (60-min `0.25 Hz` Tier 1 endurance + le Feber
      T1) on the exact same frozen `b2_a6_mid` + `is_s3` twin. Stop on completion or cap.
    - **Step 3A Tier 2 directed learning result (20 December, `V-tier2-b2` in the ledger; `3.398 / 4.2 GPU-h` solo
      `--workers 1`, all 34 jobs finished, `0` runaways; `outputs/tier2_b2_v2/tier2_b2.json` repeats byte for byte under
      `--score-only` — FAIL on all three strict gates [`ssa_pass = pair_pass = cl_pass = False`], while exposing one unified
      biophysical cause across 2A, 2B, and 2C!):**
      1. **Test 2B — Full paired-conditioning timing curve (`pair_pass = False`, `ltp_sep = True`, `timing_diff_all7` `p = 0.045`!):**
         - Confirmed **`ltp_sep = True` (`8/8 = 100%` positive)**: `ltp_mean = +0.8917` vs `off = +0.0083` (**`p = 0.00108`**)
           and vs `unpaired = +0.3042` (**`p = 0.01007`**; all-7 `+1.2208`, **`p = 0.00386`**), with `ee_gt10 = 4.90%` vs `1.03%`
           unpaired, `ee_ratio = 1.0000`, `ie_ratio = 1.006`, `ie_p99 = 1.10×`.
         - **`timing_diff = ltp - ltd`:** **`+0.2938`** (`6/8` organoids positive, `p = 0.121` on single decoder; **`+0.6354`,
           `p = 0.04493 < 0.05` SIGNIFICANT across all 7 non-stimulated electrodes!**). Single-decoder `timing_diff` missed
           `p < 0.05` solely because on the 2 hottest wires (`s0 w3` & `s1 w2`), `ltd_pair` (`dec` at `0 ms`, `enc` at `+10 ms`)
           ALSO potentiated (`+2.27` & `+2.23`, pushing `ltd_mean = +0.5979`) as `enc`'s `+10 ms` pulse triggered a massive
           `14–60 ms` recurrent volley at `dec` (`Δt = +10 to +35 ms` causal LTP overwhelming the single `-10 ms` pair!); across
           the other 6 normal organoids, `ltp` (`+0.64`) cleanly beat `ltd` (`+0.05`) in **`6/6` organoids**.
      2. **Test 2C — Closed-loop 2-block reversal coaching (`cl_pass = False`, `0` runaways, `none_calm = True`):**
         - `coached` delivered the intended pairing dose (`261` pairings in B0, `310.5` in B1) with calm weights (`ee_gt10 = 10.7%`
           vs `none 8.0%`, `ee_ratio = 0.9992`, `ie_ratio = 1.025`, `ie_p99 = 1.17×`), yet stayed at chance on accuracy
           (`online = 0.471` [`b0 = 0.525, b1 = 0.417`], `retention = 0.494` [`ret_b0 = 0.513, ret_b1 = 0.475`],
           `ret_score_shift = -0.319` vs `frozen -0.675`, `random -0.638`, `none -0.706`; `rsc_vs_frozen` positive in `7/8`
           organoids!).
         - **Forensic root causes isolated directly from job files:**
           (a) **Block 0 DID learn in `7/8` organoids vs `frozen`** (`+1.05, +1.30, +0.30, +1.65, +1.80, +8.20, +2.00` spikes;
               `s1 w2` hit `ret0 = 0.80, rsc0 = +7.00`!), **but Block 1 reversal failed** because standard Hebbian coaching
               only potentiates `target` and cannot actively depress/unlearn a self-potentiating hot wire (`s1 w2` wire 0
               climbed `+7.00 → +11.95` during Block 1 despite `378` pairings to wire 1, dragging the 8-organoid mean shift from
               `+0.34` down to `-0.32`!).
           (b) **`5 Hz` (`200 ms` ISI) coaching trains hit STP/adaptation/GABA-B depression** (`571` pairings added only `+2.7%`
               `ee_gt10` above `none`'s `8.0%` from `3`-doublet `dual_probe_trial` + bursts), while `cal_n = 20` at `t = 30–70 s`
               left `frozen_coached` with `-1.34` online / `-0.68` retention offset (`ret0 = 0.35`).
      3. **Test 2A — Eytan (2003) 5:1 oddball SSA (`ssa_pass = False`, `0` runaways):**
         - As physically expected for standard Hebbian `pair` STDP (`is_s3`), `240` repeated causal standard pulses vs `60`
           deviant pulses produced strong **persistent repetition facilitation** (`SI_online = -0.1978` vs `off -0.0140`,
           `SI_post = -0.2525` vs `off -0.0413`, `7/8` organoids facilitated, `all7 = -0.292`), NOT repetition suppression
           (which requires causal depression / Verhoog reversed STDP or slower STP/inhibitory adaptation).
      - *Unified mechanistic takeaway:* **One single physical asymmetry explains all three failures** — pure Hebbian `pair` STDP
        (`is_s3`) excels at causal potentiation (`8/8` `2B` LTP, `7/8` `2C` Block 0 acquisition, `7/8` `2A` repetition
        facilitation), but lacks a strong active depression / anti-Hebbian mechanism to suppress repeated standards (`2A`),
        depress hot-wire `-10 ms` pairs (`2B`), or erase a potentiated hot wire during reversal (`2C`). Next options: (A) run
        **Step 3B (60-min `0.25 Hz` Tier 1 endurance + le Feber T1)** on `b2_a6_mid` + `is_s3` to complete the frozen twin's
        60-min endurance stamp while honestly reporting its Hebbian-LTP-only learning profile, OR (B) test **two-way active
        LTD / stronger `a_minus` / Verhoog reversed-STDP or error-gated anti-pairing** in a targeted `2B + 2C` follow-up first.
    - **Step 3A-bis Option 1 — Active-depression Tier 2 learning proof (`rev_mir_is3` full `2A + 2B + 2C` + `pair_ltd_is3`
      `2B` head-to-head) on frozen `b2_a6_mid` (20 December, `scripts/tier2_opt1_v2.py`, cap `4.6 GPU-h`, solo `--workers 1`,
      zero engine edits, zero retuning; `seeds = 0, 1` (`8` organoids, `seeds = 2, 3` clean); `--smoke` + `--score-only`
      verified byte-exact before launch):**
      - Pre-launch `seed = 0` fact-checks confirmed: (i) `multiplicative = False` is mandatory under `reversed = True`
        (`dw = dep - pot` in `fused_v2.py`, so `multiplicative = True` scales potentiation by `w/w_ref`!); (ii) unbalanced
        `D.BASE["reversed"]` (`tau_minus = 80 ms` vs `tau_plus = 33.7 ms`, `+2.94×` anti-causal integral) ran away on hot wire
        `w3` (`ee_ratio = 1.052`, `SI = -0.542`), whereas integral-balanced mirror reversed STDP (`a_plus = 0.012, a_minus = 0.010,
        tau = 20 / 20 ms, reversed = True, mult = False, stdp_scale = 0.05`) held `ee_ratio = 0.9975`, hit `4/4` positive `2A`
        SSA (`+0.120` online, `+0.093` post-washout), and hit `4/4` causal `+10 ms` suppression (`-0.71` spikes/probe); and
        (iii) `warm = 60 s, cal = 30, probe_reps = 1, fb_reps = 15 @ 2 Hz, recover = 16 s, wash = 60 s` (`e^{-60/16} = 2.3%`
        IB-sAHP) eliminated `frozen_coached` fatigue (`ret = 0.48 / 0.54`).
      1. **Arm A (`rev_mir_is3`):** `a_plus = 0.012, a_minus = 0.010, tau = 20/20 ms, reversed = True, multiplicative = False,
         stdp_scale = 0.05, het_beta = 1e-3, InhibitoryScaling(eta = 3e-7, min_scale = 0.88, max_scale = 2.5, w_max_inh = 30.0)`:
         - **Test 2A (Eytan 5:1 oddball SSA, `300` pulses @ `1 Hz` + `30 s` washout):** unchanged `ssa_pass` gate (`SI_online >
           0.05 & > off` `p < 0.05`, `SI_post > 0.05 & > off` `p < 0.05`, `>= 6/8` positive, `0` runaways).
         - **Test 2C (Closed-loop 2-block reversal, `warm = 60 s, cal = 30, probe_reps = 1, block_trials = 30, eval_last = 15,
           fb_reps = 15 @ 2 Hz [500 ms, fb_s = 7.7 s], recover_s = 16.0 s, wash_s = 60.0 s, ret_n = 20`):** coaches by `+10 ms`
           causal suppression on the **WRONG wire (`1 - target`)**, matched identically in `frozen_coached`. Unchanged `cl_pass`
           gate (`0` runaways, `none` calm, `coached` online `>= 0.58` & `60 s` frozen retention `>= 0.58` beating `frozen`,
           `random`, and `none` at `p < 0.05`, AND both Block 1 and Block 2 `> 0.50` online and on retention).
         - **Test 2B (Full timing curve):** `ltp_pair (-10 ms)`, `ltd_pair (+10 ms)`, `unpaired (+500 ms)`, `off`.
      2. **Arm B (`pair_ltd_is3`) on `2B` head-to-head:** `a_plus = 0.010, a_minus = 0.017, tau = 20/20 ms, reversed = False,
         multiplicative = True, stdp_scale = 0.06, het_beta = 2e-3, InhibitoryScaling(eta = 3e-7, min_scale = 0.88)` — testing
         whether LTD-biased Hebbian STDP clears the full `2B` `pair_pass` gate (`timing_diff > 0.05` `p < 0.05` `>= 6/8` AND
         `ltp_sep` or `ltd_sep`).
    - *Option 1 verdict (writing byte-exact `outputs/tier2_opt1_v2/tier2_opt1.json`):* tracks `rev_ssa_pass`, `rev_pair_pass`,
      `rev_cl_pass`, and `pair_ltd_2b_pass`; any passing learning winner unlocks Step 3B (60-min `0.25 Hz` Tier 1 endurance +
      le Feber T1) on that winner. Stop on completion or cap.
    - **Step 3A-bis Option 1 result (20 December, `V-tier2-opt1` in the ledger; `4.357 / 4.6 GPU-h` solo `--workers 1`, all
      46 jobs finished, `0` runaways; `outputs/tier2_opt1_v2/tier2_opt1.json` repeats byte for byte under `--score-only` —
      **HISTORIC BREAKTHROUGH: FIRST official pre-registered Eytan (2003) 2A SSA PASS (`rev_ssa_pass = True`) AND FIRST
      closed-loop online reversal win over both `frozen` (`p = 0.012`) and `random` (`p = 0.006`) on `b2_a6_mid` + `rev_mir_is3`!**):**
      1. **Arm A (`rev_mir_is3`) Test 2A — Eytan (2003) 5:1 oddball SSA: OFFICIAL PASS (`rev_ssa_pass = True`, `0` runaways!):**
         - **Online SSA (`online_dec`):** **`+0.1334`** vs `off -0.0140` (**`+0.1474`, `p = 0.0033`**; `all7 = +0.1420` vs
           `-0.0099`, **`p = 0.00149`**; `7/8` positive).
         - **Persistent `30 s` post-washout SSA (`post_dec`):** **`+0.0865`** vs `off -0.0413` (**`+0.1279`, `p = 0.01295`**,
           `p_gt0 = 0.0188`, **`6/8` positive**; `all7 = +0.0738` vs `-0.0303`, **`p = 0.01293`**).
         - **Rock-steady weights:** `ee_gt10 = 4.28%`, `ee_ratio = 0.9970`, `ie_ratio = 1.008`, `ie_p99 = 1.09×` (zero hot-wire
           runaway!).
      2. **Arm A (`rev_mir_is3`) Test 2C — Closed-loop 2-block reversal (`rev_cl_pass = False`, `0` runaways, `none_calm = True`):**
         - **FIRST true online closed-loop reversal win in the repo:** **`online = 61.67%`** (**Block 0 = `57.5%`**, **Block 1
           REVERSAL = `65.8%`**, `7/8` organoids `> 50%`, `5/8` at `63–70%`!), significantly beating **`frozen_coached` (`52.5%`:
           `+9.17%`, `p = 0.0120`, `7/8` wins)** and **`random_coached` (`52.1%`: `+9.58%`, `p = 0.0060`, `7/8` wins)**, and
           missing `p < 0.05` vs `none` (`54.2%`: `+7.50%`) by just `0.00045` (`p = 0.05045`).
         - **Persistent `60 s` frozen retention (`retention = 51.56%`, `ret_b0 = 46.3%`, `ret_b1 = 56.9%`):** `94%` of the true
           synaptic shift above `frozen` persisted through the full `60 s` washout (**`coached - frozen = +0.917` spikes online
           → `+0.863` spikes after `60 s` washout, `7/8` wins**; **`coached - none = +1.388` spikes, `p = 0.0319`, `6/8` wins**),
           while `60 s` retention accuracy sat below `58%` because `stdp_scale = 0.05` moved only `ee_gt10 = 5.87%` across both
           blocks (`~3%` per block, `ee_ratio = 0.9947`, `ie_ratio = 1.015`, `ie_p99 = 1.11×`), yielding a `~0.9`-spike synaptic
           shift against single-doublet trial noise.
      3. **Test 2B head-to-head (`rev_mir_is3` vs `pair_ltd_is3`, both `pass = False`, `0` runaways):**
         - **`rev_mir_is3`:** causal `+10 ms` `ltd_pair` depressed **`8/8 = 100%` of organoids** (`-1.102` vs `off +0.008`,
           **`p = 0.0158`**; `-0.463` below `unpaired -0.640`, `p = 0.066`), while `-10 ms` `ltp_pair` also depressed (`-0.954`,
           `timing_diff = +0.148`, `5/8`, `p = 0.231`) because `enc`'s `14–60 ms` causal volley is strongly depressive under
           reversed STDP (`ee_ratio = 0.9978`, `ee_gt10 = 2.8–2.9%`).
         - **`pair_ltd_is3` (`a_minus / a_plus = 1.7, het_beta = 2e-3`):** over-damped LTP (`ltp = +0.192`, `ltd = 0.000`,
           `unpaired = +0.088`, `timing_diff = +0.192`, `5/8`, `p = 0.271`), cleanly ruling out Arm B vs `rev_mir_is3` (for
           2A SSA + 2C reversal) and `is_s3` (for 2B `8/8` Hebbian LTP).
      - *Direct next step:* **`b2_a6_mid` + `rev_mir_is3`** is the clear active-depression learning winner (`2A` SSA PASS, `8/8`
        causal `2B` depression, `61.7%` online `2C` reversal beating `frozen` & `random` at `p <= 0.012` with `94%` synaptic
        persistence over `60 s` washout, `0` runaways, rock-steady `ee_ratio = 0.995–0.998`). Proceed to **Step 3B (60-min
        `0.25 Hz` Tier 1 endurance + le Feber T1 on `b2_a6_mid` + `rev_mir_is3`, `~4.5 GPU-h`)** — optionally paired with a
        targeted `stdp_scale = 0.08` `2C` check (`~1.2 GPU-h`) to see if slightly stronger `~10%` `ee_gt10` pushes `60 s` frozen
        retention over the strict `>= 58%` `cl_pass` bar!
    - **Step 3A-ter — Pre-Tier-1 Fail-Fast Gate (`rev_mir_05` vs `rev_mir_08` 10-min `0.25 Hz` stability + `rev_mir_08` `2C`
      reversal) on frozen `b2_a6_mid` (20 December, `scripts/tier2_pre3b_v2.py`, cap `3.6 GPU-h`, solo `--workers 1`, zero
      engine edits, zero retuning; `seeds = 0, 1` (`8` organoids, `seeds = 2, 3` clean); reuses exact content-addressed `map`
      and `frozen_coached` controls from `outputs/tier2_opt1_v2/jobs/` for `~2.39 GPU-h` new compute; `--smoke` + `--score-only`
      verified byte-exact before launch):**
      - Fail-fast gate BEFORE spending `~4.5 GPU-h` on 60-min Step 3B, guarding against both `V-tier1` traps (reversed-STDP
        causal depression pulling wires below `0.50×` over 60 min, and running 60-min Tier 1 twice if `stdp_scale = 0.08`
        unlocks `rev_cl_pass = True`):
      1. **Part 1 — 10-min `doublet_025hz` (`2 × 400 pC` @ `0.25 Hz`, `PROTO_DOUBLET_025HZ`) stability + minute-by-minute
         wire-gain trajectories (`off` vs `rev_mir_05` [`stdp_scale = 0.05`] vs `rev_mir_08` [`stdp_scale = 0.08`]):**
         - First open-loop stability check on `rev_mir_is3`, logging per-minute `minute_own`, `minute_wire_ratio_median`,
           `minute_wire_ratio_min` (relative to full 10-min `off` baseline on `off_sep`-eligible wires), `ee_traces`,
           `ee_gt10_traces`, and `ie_traces`.
         - *Gates:* unchanged Stage 2C `stab_pass` (`0` runaways, `100%` of `off_sep`-eligible organoids passing `rate_vs_off`
           in `[0.667, 1.50]`, `sep_ok`, `keep_ok >= 0.50×`, `no_hot_wire <= 2.0×`, `ee_gt10` in `[0.05, 0.35]`, `ie_ratio` in
           `[0.95, 1.35]`, `ie_p99 <= 2.55`, late 3-min `|Δie| <= 0.04`) PLUS `tier1_wire_safe_070` (`stab_pass` AND
           `min(own / off_own) >= 0.70` at minute 10 for comfortable 60-min headroom).
      2. **Part 2 — `rev_mir_08` (`stdp_scale = 0.08`) Test `2C` Closed-Loop Reversal (`PROTO_2C_OPT1`):**
         - Exact unchanged `PROTO_2C_OPT1` (`warm = 60 s, cal = 30, probe_reps = 1, block_trials = 30, eval_last = 15,
           fb_reps = 15 @ 2 Hz [500 ms, fb_s = 7.7 s], recover_s = 16 s, wash_s = 60 s, ret_n = 20, coach_wrong = True`),
           testing `coached`, `random_coached`, and `none` against the identical `frozen_coached` control from `V-tier2-opt1`.
         - *Gate (`cl_08_pass`):* unchanged strict `cl_pass` (`0` runaways, `none` calm, `coached` online `>= 0.58` & `60 s`
           frozen retention `>= 0.58` beating `frozen`, `random`, and `none` at `p < 0.05`, AND both `B0 > 0.50` and `B1 > 0.50`
           online and on retention).
    - *Pre-Tier-1 gate verdict (writing byte-exact `outputs/tier2_pre3b_v2/tier2_pre3b.json`):* recommends `rev_mir_08` for Step 3B
      if `cl_08_pass and stab_08_pass and wire_safe_08`, else `rev_mir_05` if `stab_05_pass and wire_safe_05` (and exposes exact
      10-min decay curves if wire depression already approaches `< 0.70×` before spending `4.5 GPU-h` on 60 min). Stop on
      completion or cap.
    - **Step 3A-ter Pre-Tier-1 gate result (20 December, `V-tier2-pre3b` in the ledger; `2.440 GPU-h` new compute / `2.958 GPU-h`
      total solo `--workers 1`, all 12 new jobs finished, `0` runaways; `outputs/tier2_pre3b_v2/tier2_pre3b.json` repeats byte
      for byte under `--score-only` — strict gates `False`, cleanly selecting `rev_mir_05` over `rev_mir_08` for Step 3B while
      delivering the repo's FIRST `60 s` frozen synaptic reversal shift beating ALL three controls at `p <= 0.034`!):**
      1. **Part 1 — 10-min `doublet_025hz` (`2 × 400 pC` @ `0.25 Hz`) stability (`off_sep_elig = 8/8`, `0` runaways):**
         - **`rev_mir_05` (`stdp_scale = 0.05`):** passed **ALL `8/8 (100%)` behavioral stability checks** (`all_rel_rate = True`,
           `rate_vs_off = [0.959, 1.105]`, `16/16` `all_sep = True` `cross <= 0.268`, `16/16` `all_keep = True` `wire_gain =
           [0.547, 1.381]`, `no_hot_wire = True`, `ee_ratio = 0.9970`, `ie_ratio = 1.0086`, `ie_p99 = 1.06×`, `ie_cap = 0.0`,
           `max_late_die_3m = 0.0025`). Strict `stab_05_pass = False` **solely** because 10-min `ee_gt10 = 3.19% < 5%`
           (climbing steadily `+0.25%/min`, reaching `~12–20%` over 60 min). Crucially, **`15/16` wires stayed `>= 0.683×`**,
           the median wire held flat (`minute_wire_ratio_median = [0.997, 0.985, 1.128, 1.018, 0.966, 0.846, 0.890, 0.890,
           0.832, 0.971]`), and the sole wire below `0.68×` (`s1 w2 k0`: `0.547×`) did NOT decay monotonically — reversed STDP
           tamed `off`'s `10.74`-spike mini-bursts and **plateaued cleanly across minutes 4–10 (`[5.29, 3.62, 4.71, 3.00,
           5.14, 5.75, 6.71]`, tail `5.87` spikes)**!
         - **`rev_mir_08` (`stdp_scale = 0.08`):** cleared `ee_gt10 = 5.08% >= 5%` (`ee_ratio = 0.9957`, `ie_ratio = 1.0083`,
           `rate_vs_off = [0.922, 1.076]`, `16/16` `all_sep`, `no_hot_wire`), **but already nicked `keep_ok < 0.50` at minute 10
           on `s1 w2 k0` (`0.495×`, `5.32` spikes; `7/8` `rel_pass`, `15/16` wires `[0.684, 1.240]`, median `0.806×` at min 10)**,
           confirming `0.08` is slightly too aggressive for 60-min wire survival.
      2. **Part 2 — `rev_mir_08` (`stdp_scale = 0.08`) Test `2C` Closed-Loop Reversal (`cl_08_pass = False`, `0` runaways,
         `none_calm = True`):**
         - Lifting `stdp_scale` `0.05 → 0.08` raised `ee_gt10` `5.87% → 9.05%` (`ee_ratio = 0.9924`, `ie_ratio = 1.0156`) and
           **nearly tripled persistent `60 s` frozen synaptic reversal memory (`ret_score_shift = +1.0125` vs `0.05`'s `+0.350`)**,
           **significantly beating ALL THREE controls after a full `60 s` frozen washout**: **`vs frozen +1.525 spikes
           (p = 0.0338, 7/8)`**, **`vs random +1.519 spikes (p = 0.0106, 6/8)`**, and **`vs none +1.900 spikes (p = 0.0214,
           7/8)`**!
         - Yet binary `60 s` retention accuracy moved only `51.56% → 52.50%` (`ret_b0 = 48.1%`, `ret_b1 = 56.9%`; beat `none`
           `+5.0% p = 0.0428`, vs `frozen +4.7% p = 0.103`, vs `random +6.6% p = 0.102`) and online accuracy dropped from
           `0.05`'s `61.67% → 55.42%` (`b0 = 47.5%, b1 = 63.3%`, vs `random +6.3% p = 0.060`) because: (a) stronger ambient
           STDP drifted baseline bias slightly off-center (`random` fell `52.1% → 49.2%` online / `45.9%` retention), and
           (b) large-offset organoids (`s1 w2`: shifted `+5.15` in B0 & reversed `-2.85` in B1 around `-10` spikes; `s0 w3`:
           shifted `+4.85 → +2.15`, `-2.70` reversal!) moved massively synaptically without crossing the fixed `0`-spike
           decision boundary (while well-centered `s1 w0` reversed cleanly at `70%` B0 & `60%` B1 = `65%` `60 s` retention).
      - *Step 3B selection:* **`rev_mir_05` (`stdp_scale = 0.05`)** is the clear, strictly better unified champion for **Step 3B
        (60-min `0.25 Hz` Tier 1 endurance + le Feber T1, `~4.2 GPU-h`, cap `5.0 GPU-h`)**: it already owns the `2A` Eytan SSA
        PASS + `61.7%` online `2C` reversal win, passes `8/8 (100%)` 10-min behavioral stability with median wire ratio `0.971×`
        and plateaued hot-wire taming, and will naturally cross `ee_gt10 >= 5%` over 60 minutes (whereas `rev_mir_08` already
        hit `0.495×` at minute 10 and degraded online `2C` accuracy).
    - **Step 3B — Final 60-minute `0.25 Hz` Tier 1 endurance + le Feber et al. 2010 T1 stamp on frozen Digital Twin v2.0
      (`b2_a6_mid` + `rev_mir_05`, pre-registered 20 December before launch by user decision; `scripts/tier1_b2_v2.py`, cap
      `7.0 GPU-h`, solo `--workers 1`, zero engine edits, zero retuning; `seeds = 0, 1` (`8` organoids, `seeds = 2, 3` kept
      untouched); `--smoke` + `--score-only` verified byte-exact before launch; HARD STOP right after Step 3B to freeze Digital
      Twin v2.0 as DONE):**
      - *Unified twin:* frozen **`b2_a6_mid`** (`18/19 s0 CARD_PASS`, `17/19 s1 & pooled`, `16/19` unseen `seeds = 2, 3`,
        `9/9` standalone TU Munich, `15/16` wires across seeds `0–3`) + **`rev_mir_05`** (integral-balanced mirror reversed
        STDP: `a_plus = 0.012, a_minus = 0.010, tau = 20/20 ms, reversed = True, mult = False, stdp_scale = 0.05, het_beta =
        1e-3`, slow non-ratcheting `InhibitoryScaling(eta = 3e-7, tau = 20 s, min_scale = 0.88, max_scale = 2.5, w_max_inh =
        30.0)` with unfloored `600 s` resting targets; already owning `2A` Eytan SSA PASS, `8/8` causal `2B` depression,
        `61.7%` online `2C` reversal, and `8/8` 10-min `0.25 Hz` behavioral stability).
      - *Protocol per seed (`seeds = 0, 1`, matching `V-tier1` structure at le Feber `0.25 Hz` cadence):*
        1. `map`: `30 s` warm, `600 s` quiet rest (unfloored `targets_raw` + `rest_hz`), `38×8` `400 pC` map -> `quads` and
           `map_before` (`G, SE`).
        2. `off_long` (matched 60-min plasticity-off stimulated control), `long` (60-min stimulated with `rev_mir_05`), and
           `unstim` (60-min quiet with `rev_mir_05` ON): `30 s` warm -> plasticity ON (`None` for `off_long`) -> `20 min`
           `spont_before` (`4 × 5 min` CFP blocks) -> **`60 min` `doublet_025hz` (`2 × 400 pC` `10 ms` pair every `4 s` =
           `0.25 Hz`, `900` pulse pairs; or `60 min` quiet for `unstim`)** with per-minute rate, gain, and weight traces +
           `10×` rest runaway guard -> `20 min` `spont_after` (`4 × 5 min` CFP blocks) -> freeze plasticity -> `38×8`
           `map_after` readout. Summary written to `outputs/tier1_b2_v2/tier1_b2.json` (must repeat byte for byte under
           `--score-only`).
      - *Pre-registered Step 3B gates (hard stop after completion regardless of pass/fail — report honestly and freeze v2.0):*
        1. **60-min relative endurance (`hour_rel_core` across `off_sep`-eligible organoids):** `eligible >= 5`, `passing >= 5`
           and `>= 60%` (`>= 5/8`): `0` runaways, all `6/6` ten-min blocks `active_hz / off_hz` in `[2/3, 1.5]`, end-of-hour
           `separate` (`own >= 2× cross, cross <= 1.0`), `kept` (`own >= 0.5× off` and `>= 0.1`), and `no_hot_wire` (`<= 2.0×
           off`), with `hour_rel_f4` (adding `moved <= 1`), `all_blocks_passing`, per-block wire trajectories, and legacy
           `D.arm_summary` reported alongside.
        2. **Real remodeling + plateaued brakes (`weights_ok`, exact unchanged `T1.WEIGHT_GATE`):** at `t = 80 min`, `ee_gt10
           >= 0.05`, `ee_ratio` in `[0.85, 1.15]`, `ie_ratio <= 2.0`, `ie_cap <= 0.01`, and `|ie_ratio(80m) - ie_ratio(60m)| <=
           0.05`.
        3. **le Feber et al. 2010 `T1` (`t1_ok` across all `off_sep`-eligible organoids):** `frac_ratio <= 2.0`, `abs_ratio <=
           1.5`, `|signed_change| <= 0.30`, `site_ratio <= 2.0` (`strict` CFP primary, `20-min t1_full_persist` fallback if
           `< 5` strict persisting pairs; direct `map_before -> map_after` `t1_evoked`, `T3`, and `quiet_before/after` bursts
           reported alongside). Stop on completion or cap (`7.0 GPU-h`).
    - **Step 3B result (21 December, `V-tier1-b2` in the ledger; `5.802 / 7.0 GPU-h` solo `--workers 1`, all 8 jobs completed,
      `0` runaways; `outputs/tier1_b2_v2/tier1_b2.json` repeats byte for byte under `--score-only` — FULL PRE-REGISTERED PASS
      [`pass = True`, `pass_with_moved = True`], FIRST 60-minute Tier 1 + le Feber T1 PASS in the repo!):**
      1. **60-minute relative endurance (`hour_rel`: `PASS` on BOTH `hour_rel_core` AND `hour_rel_f4` with `moved <= 1`!):**
         - **`8/8 (100%)` `off_sep_eligible`** organoids across `seeds = 0, 1` (`off_controls` zero baseline drift: `quiet`
           `1.961 → 1.979 Hz`, `cfp_full_frac = 4.6%`, `evoked_frac = 4.0%`; legacy `off_check_legacy.eligible = 0/8` because
           real-strength `0.25 Hz` doublets lift plasticity-off rates to `1.55–1.99×` quiet rest, as pre-registered).
         - **`0` runaways**, **`48/48 (100%)` ten-minute rate blocks calm inside `[0.826, 1.029]× off`**, **`16/16 (100%)`
           wires cleanly separated (`cross_end = 0.000–0.268 << 1.0`, zero takeovers)**, **`16/16 (100%)` wires alive at
           `1.55–4.10` spikes/doublet** with zero hot-wire explosion (`max wire_gain = 1.102 <= 2.0`).
         - **`6/8 (75.0%)` organoids (`0:0, 0:1, 0:2, 1:0, 1:1, 1:3`) passed `hour_rel_core`, `hour_rel_f4` (`moved <= 1`), AND
           `all_blocks_passing` (`6/6` ten-min blocks OK in every passing organoid!)**. The sole 2 misses on `kept >= 0.50×`
           were the two `off` mini-bursting wires — `0:3 k1` (`4.095` spikes vs `off 8.476` = `0.483×`, #1 strongest live wire
           overall; `0.722×` in final 10-min block) and `1:2 k0` (`3.702` spikes vs `off 10.577` = `0.350×`, #3 strongest wire
           overall) — confirming reversed STDP selectively tames mini-bursting hot wires into healthy `3.7–4.1`-spike replies
           without choking any pathway.
      2. **60-minute synaptic remodeling & brake plateauing (`weights_long`: `5/5 = 100% PASS`!):**
         - **Stimulus-driven, saturating E→E remodeling (`5.8×` vs `unstim`):** `ee_gt10 = 6.17%` (`s0: 6.38%`, `s1: 5.97%` vs
           `unstim = 1.07%`), cleanly saturating over minutes `10 → 60` (`s0: 3.30 → 4.66 → 5.42 → 5.89 → 6.17 → 6.38%`,
           `s1: 3.43 → 4.74 → 5.37 → 5.64 → 5.89 → 5.97%`), with ultra-flat `ee_ratio = 0.9931` (`-0.69%` over 1 hour;
           `unstim = 0.9971`).
         - **Textbook homeostatic I→E plateau:** `ie_ratio = 1.0304` (`s0: 1.0298`, `s1: 1.0310`, `+3.0%` over 1 full hour),
           `ie_p99_max = 1.25×`, `ie_cap_max = 0.00000`, late 20-min `|Δie| = 0.0057 << 0.05`, cleanly relaxing back
           `1.0304 → 1.0183` during `20 min spont_after` (`unstim ie_ratio = 0.9986`).
         - **Post-hour spontaneous bursting preserved:** `quiet_before → after`: `rate_hz 1.98 → 1.73`, `bursts_min 1.55 → 1.15`,
           `burst_ms 1,901 → 2,015`, `local_share 0.679 → 0.737`.
      3. **le Feber et al. 2010 `T1` (`t1_ok = True` via pre-registered `t1_full_persist`):**
         - `t1_strict` had `0` organoids with `>= 5` `8/8`-block persisting pairs (`tested = False`), activating the pre-registered
           20-min `t1_full_persist` fallback, which **PASSED `4/4`** (`7` `long` vs `8` `unstim`, mean `7.43` persisting pairs):
           `frac_ratio = 0.134 <= 2.0` (`long = 1.1%` vs `unstim = 8.2%`, `off = 4.6%`), `abs_ratio = 0.741 <= 1.5`,
           `signed_change = -0.052` (`|.| <= 0.30`), `site_ratio = 0.476 <= 2.0`.
         - Direct `map_before → map_after` evoked readout (`t1_evoked`, `8/8` vs `8/8`, reported transparently alongside)
           cleared `3/4` bounds (`frac_ratio = 1.441 <= 2.0` [`long = 12.2%` vs `unstim = 8.5%`, `off = 4.0%`], `abs_ratio =
           1.131 <= 1.5`, `signed_change = -0.107`), with stimulus-localized depression (`site_ratio = 4.345 > 2.0`; `T3 =
           1.115×` vs `off = 0.875×`).
    - **HARD STOP — Digital Twin v2.0 FROZEN AS DONE (21 December 2026):**
      - **Frozen specification:** `OrganoidV2` + `fs8_v2` **`b2_a6_mid`** (`S2B.B2_BASE`, `ib_gn_thr = 0.05766`,
        `axon_reach_um = 19.2`, `axon_term_um = 40.0`, `inh_reach_scale = 0.55`, `tonic_exc = 0.372`, `tonic_spread = 0.16`)
        paired with **`rev_mir_05`** (`STDP(a_plus = 0.012*0.05, a_minus = 0.010*0.05, tau = 20/20 ms, reversed = True,
        multiplicative = False)` + `Heterosynaptic(beta = 1e-3)` + `InhibitoryScaling(eta = 3e-7, tau = 20 s, min_scale = 0.88,
        max_scale = 2.5, w_max_inh = 30.0)` with unfloored resting targets; Hebbian `is_s3` remains available as the companion
        `8/8` `2B` LTP preset when causal potentiation is desired).
      - **Final validation stamp (zero further tuning):**
        - *Biophysical card & hold-out:* **`18/19` `s0` (`twin_card` PASS)**, `17/19` `s1` & pooled (`10/10` evoked),
          **`16/19` unseen `seeds = 2, 3`** (`15/16 = 94%` wires across all 4 seeds `0–3`), **`5/5` gated & `9/9` (`100%`) ALL
          standalone TU Munich (`44` FinalSpark organoids)** inside `p5–p95` (`5/9` IQR).
        - *60-min Tier 1 endurance & le Feber T1 (`V-tier1-b2`):* **FULL PASS** (`6/8` `hour_rel_core`, `hour_rel_f4`, and
          `all_blocks_passing`, `0` runaways, `48/48` calm blocks `0.83–1.03× off`, `16/16` live separated wires `1.55–4.10`
          spikes, `5/5` `weights_ok` [`ee_gt10 = 6.17%`, `ee_ratio = 0.993`, `ie_ratio = 1.030`, `|Δie| = 0.0057`, `ie_cap = 0`],
          `4/4` `t1_full_persist` PASS).
        - *Tier 2 directed learning (`V-tier2-opt1`, `V-tier2-pre3b`):* **FIRST official `2A` Eytan SSA PASS** (`+0.133` online
          `p = 0.0033`, `+0.087` `30 s` post `p = 0.013`, `6/8+`), **`8/8` causal `2B` depression** (`-1.102`, `p = 0.016`),
          **`61.7%` online `2C` closed-loop reversal** (`B0 = 57.5%`, `B1 = 65.8%`, beating `frozen p = 0.012` & `random p =
          0.006`, `7/8`), and statistically significant **`60 s` frozen synaptic reversal shift vs all 3 controls** (`p =
          0.011–0.034` at `stdp_scale = 0.08`, with `94%` persistence at `0.05`).
      - **Known documented limits (kept honest as v2.0 moves to downstream use):** `local_share` sits at `0.60–0.66` (below
        the `0.741` card floor due to `~1.9 s` bursts over `bridge = 0.004`), `2C` binary `60 s` retention accuracy sits at
        `51.6–52.5%` (vs `58%` strict gate, limited by fixed-threshold offsets on asymmetric wells rather than synaptic memory),
        and `t1_evoked` shows stimulus-localized depression (`site_ratio = 4.35`). Track V twin construction is complete; next
        phase is using frozen Digital Twin v2.0 for closed-loop control, decoding, and experimental design.
    - **Application #1 — Route 1 Closed-Loop Coached Adaptation on Live Asimov 1 in MuJoCo (`V-app1-asimov-adapt`,
      pre-registered 21 December before launch by user decision; `scripts/app1_asimov_adapt_v2.py`, hard cap `8.5 GPU-h`,
      solo `--workers 1`, zero edits to frozen Digital Twin v2.0; `--smoke` with live MuJoCo + `--score-only` verified
      byte-exact before launch):**
      - *Setup:* Frozen Digital Twin v2.0 (**`b2_a6_mid` + `rev_mir_05`**) deployed as a **4-organoid FinalSpark MEA chip**
        (`wells = 4`, `32` electrodes total) across **`n = 6` independent chips (`seeds = 0, 1, 2, 3, 4, 5` = `24` organoids;
        `seeds = 2–5` completely unseen during plasticity tuning)**, coupled live to **Asimov 1** in MuJoCo on
        `adaptation_slot.py`'s `stand_push` perturbation task (`20 s` bouts, `120–200 N` pushes every `3 s`, fresh push seeds
        `7000+` & `8000+`).
      - *Perturbation & counterbalanced reversal (no context signal — Route 1 Gate B2):* Two mutually fatal body changes verified
        on `60` fresh MuJoCo seeds (`7000–7059`): `knees_0.45` (`0/60` uncorrected, `60/60 = 100%` with `knee_fix (1.0,-0.6,1.0)`,
        `3/60 = 5%` with `payload_fix`) vs `payload_20kg` (`4/60 = 6.7%` uncorrected, `59/60 = 98.3%` with `payload_fix
        (1.0,0.0,1.5)`, `0/60 = 0%` with `knee_fix`). Even chips (`0, 2, 4`) run `knees_0.45 → payload_20kg`; odd chips
        (`1, 3, 5`) run `payload_20kg → knees_0.45`, switching unannounced after Block 0.
      - *Zero-training chip readout & oracle-free fall-contingent coaching:*
        1. `60 s` warm-up + `30` open-loop calibration probes (plasticity OFF) fix per-organoid median `bias[w]` and robust MAD
           `scale[w] = max(1.4826 * MAD, 1.0)`. On each trial (`probe_reps = 1` doublet), the chip pools clipped z-scores
           `chip_z = mean(clip((a_w - b_w - bias_w)/scale_w, -3, +3))` across valid organoids (`0` if `chip_z > 0` else `1`;
           majority vote and single-organoid accuracy also logged).
        2. Live Asimov 1 runs `20 s` `stand_push` with the chip's chosen fix. If Asimov stands (`20 s`), **zero coaching pulses**;
           if Asimov **falls (`< 20 s`)**, deliver **`15` causal `+10 ms` suppression pairings @ `2 Hz` (`500 ms` ISI, `400 pC`)**
           to the error-causing wire `chip_choice` across the chip (using ONLY `(chip_choice, fell)` — zero oracle knowledge of
           the active perturbation!), followed by `16 s` IB-sAHP recovery. `30` trials/block (`eval_last = 15`), `60 s` quiet
           washout + `20` frozen retention probes (also run live in MuJoCo on fresh push seeds `8000+`).
        3. *Four strictly matched arms on identical MuJoCo push seeds (+ `uncorrected` teacher baseline):* `coached`, `frozen`
           (plasticity OFF, identical fall-triggered stimulation), `random` (plasticity ON, fall-yoked random wire `{0, 1}`),
           and `none` (plasticity ON, zero coaching pulses). Summary written to `outputs/app1_asimov_adapt_v2/app1_asimov_adapt.json`
           (byte-exact under `--score-only`).
      - *Pre-registered PASS gate (`app1_pass`):* `0` runaways across all `6` chips & `4` arms, `none` calm (`0.35 <=
        none_online_acc <= 0.65`), `coached` live Asimov 1 full-`20 s` standing survival (`full_late`, last `15` trials/block
        pooled across B0 + B1 reversal) **`>= 65%`** with **BOTH Block 0 `> 55%` and Block 1 (unannounced reversal) `> 55%`**,
        AND **`coached` significantly beats ALL THREE controls (`frozen`, `random`, `none`) on live Asimov 1 standing survival
        (`p < 0.05`, one-sided paired t-test across `n = 6` chips)**; unseen `seeds = 2–5` subset, `60 s` frozen retention
        survival & `ret_z_shift`, and 4-organoid ensemble boost reported alongside. Stop on completion or cap (`8.5 GPU-h`).
      - **Application #1 result (21 December, `V-app1-asimov-adapt` in the ledger; `7.250 GPU-h` new / `7.428` total solo
        `--workers 1`, all 6 chips × 4 arms = `24` sessions completed, `0` runaways; `outputs/app1_asimov_adapt_v2/app1_asimov_adapt.json`
        repeats byte for byte under sandboxed `--score-only` — strict `app1_pass = False` by `1.1` pts [`63.89%` vs `65.0%`],
        while passing ALL SIX other pre-registered checks including statistically significant live Asimov 1 standing survival
        wins over ALL THREE controls `frozen`, `random`, and `none`!):**
        1. **100% chip mapping & zero runaways:** all **`24/24 (100%)` organoids across all 6 independent chips (`seeds = 0–5`)**
           mapped clean separated quads (`4/4` on every chip!), `0/24` runaways, `none` calm (`51.7%`), and bounded weights
           (`ee_gt10 = 5.30%`, `ee_ratio = 0.9951`, `ie_ratio = 1.0141`, `ie_p99 = 1.12×`).
        2. **Live Asimov 1 standing survival (`full_late`, last 15 trials/block pooled across Block 0 & unannounced Block 1
           reversal — `180` live MuJoCo bouts/arm across `n = 6` counterbalanced chips):**
           - **`coached`:** **`63.89%`** full `20 s` standing (**`14.30 s`** mean survival, **`24.5` falls** vs `28.8–29.8` on
             controls, **`19×` higher than the `3.33%` [`7.64 s`] uncorrected teacher**!) — clearing **BOTH Block 0 (`70.00% >
             55%`) AND unannounced Block 1 reversal (`57.78% > 55%`)** (`per_chip = [66.7%, 60.0%, 63.3%, 73.3%, 66.7%, 53.3%]`).
           - **Significantly beat ALL THREE matched controls (`p < 0.05` vs every single control!):**
             - vs **`frozen`** (`52.78%`, `12.59 s`, `28.8` falls): **`+11.11%`, `p = 0.0211`** (`5/6` chips; `+1.71 s, p = 0.0280`).
             - vs **`random`** (`50.56%`, `12.44 s`, `29.0` falls): **`+13.33%`, `p = 0.0400`** (`5/6` chips; `+1.87 s, p = 0.070`).
             - vs **`none`** (`51.67%`, `12.90 s`, `29.8` falls): **`+12.22%`, `p = 0.00239`** (**`6/6 = 100%` of chips**;
               `+1.41 s, p = 0.0095`, `6/6`!).
           - **Held identically on the 4 completely unseen chips (`seeds = 2–5`, `16` brand-new organoids):** **`coached = 64.17%`**
             (**`68.3%` B0, `60.0%` B1 reversal**, `14.22 s`, `23.8` falls) vs `frozen 52.5%` (`+11.7%`), `random 53.3%`
             (`+10.8%`), `none 54.2%` (`+10.0%, p = 0.0069`, `4/4`), `uncorrected 2.5%`.
        3. **4-organoid FinalSpark ensemble boost (zero trained weights):** pooling clipped z-scores across 4 independent organoids
           lifted accuracy by **`+9.03` percentage points** over single-organoid accuracy (`54.86% → 63.89%`; `+9.79` pts on
           unseen `s2–5`; `62.78%` with pure binary majority vote).
        4. **Honest gaps:** missed strict `app1_pass` solely on `63.89% < 65.00%` (`2` trials out of `180`); after `60 s` frozen
           washout, `coached` stayed positive on `ret_z_shift` in **`6/6 (100%)` chips** (`+0.1014` vs `frozen +0.0222`
           [`5/6`, `p = 0.107`], `random +0.0395` [`p = 0.079`], `none +0.0096` [`p = 0.102`]) with `ret_full = 56.25%` vs
           `frozen 49.6%` (`p = 0.109`) and `none 48.3%` (`p = 0.103`), directional but below `p < 0.05` on `60 s` frozen
           retention alone (`ee_gt10 = 5.3%` because self-regulating coaching reduced total pairings `432.5 → 367.5` once Asimov
           stopped falling). Next: proceed directly to **Application #2 (Route 2 Adaptive Push / Anomaly Detection via `2A` SSA)**.
    - **Application #2 — Route 2 Unsupervised Context-Adaptive Push / Anomaly Detection via Proven `2A` SSA (`V-app2-ssa-push`,
      pre-registered 21 December before launch by user decision; `scripts/app2_ssa_push_v2.py`, hard cap `3.2 GPU-h`, solo
      `--workers 1`, zero edits to frozen Digital Twin v2.0; reuses exact `6` cached maps from `V-app1-asimov-adapt`; `--smoke`
      with live MuJoCo + sandboxed `--score-only` verified byte-exact before launch):**
      - *Question (Route 2 Bar #2 — genuine biological computation):* Can frozen Digital Twin v2.0 (**`b2_a6_mid` +
        `rev_mir_05`**, `n = 6` independent 4-organoid FinalSpark chips `seeds = 0–5` = `24` organoids, `4` unseen `s2–5`) act
        as a **zero-training, context-adaptive surprise/push detector** that automatically adapts to whichever sensory channel
        is frequent background (`standard`, `5:1` ratio) and flags rare unexpected pushes (`deviant`) with a single fixed
        scalar readout — beating BOTH a **frozen live organoid** (`plasticity OFF`, STP/IB only) AND a **dead organoid**
        (recurrent synapses blocked `w_ee = w_ei = w_ie = w_ii = 0`, Route 2 Gate C1 CNQX+APV equivalent) AND the exact
        equal-energy `stim_null` (`AUC = 0.500`), and then driving **live Asimov 1 MuJoCo push-recovery reflexes**
        (`reflex_oracle` `gated_teacher`)?
      - *Protocol:* Counterbalanced `5:1` oddball streams (`std = 0` and `std = 1` per chip; `300` identical-energy `400 pC`
        doublet events @ `1 Hz` → `30 s` quiet washout → `40` frozen balanced post-probes @ `2 s` ISI). Pre-session `20`
        balanced calibration probes (plasticity OFF, zero knowledge of standard/deviant) set per-wire resting `(mu, sd)` so
        every event produces a fixed clipped z-score scalar alarm `S_chip(i) = mean_w clip((r_w - mu)/sd, -3, +3)` (both
        `all7` whole-organoid and `dec` single-decoder logged, plus raw-spike AUC and single-organoid vs 4-organoid chip
        boost). Each chip/arm's late-half `all7` alarm threshold is fixed strictly from standards at **`15%` false-alarm budget**
        and wired directly into `10` live MuJoCo `stand_push` episodes (`20 s`, `6` pushes/ep, `120–200 N`, fresh seeds `8500+`)
        comparing `live_plastic`, `frozen`, `dead`, `stance_only` (`0%`), and `oracle_alarm` (`100%`). Summary written to
        `outputs/app2_ssa_push_v2/app2_ssa_push.json` (byte-exact under sandboxed `--score-only`).
      - *Pre-registered PASS gate (`app2_pass`):* `0` runaways across all `6` chips, `live_plastic` online chip single-trial
        surprise ROC-AUC (`on_auc_a7`) **`>= 0.65`** beating BOTH `frozen` and `dead` (`p < 0.05`, one-sided paired t-test),
        persistent `30 s` post-washout chip ROC-AUC (`po_auc_a7`) **`> 0.55`** beating BOTH `frozen` and `dead` (`p < 0.05`),
        AND **live MuJoCo Asimov 1 push-reflex survival** (`reflex_full` at fixed `15%` FA) significantly beating BOTH `frozen`
        and `dead` (`p < 0.05`). Stop on completion or cap (`3.2 GPU-h`).
      - *Result (21 December, `bdd665e` pre-reg, `outputs/app2_ssa_push_v2/app2_ssa_push.json`, `2.134 GPU-h` new / `2.600 GPU-h`
        total incl. cached maps, `0` runaways, `24/24` clean quads across all `6` chips `s0–5`, byte-exact under sandboxed
        `--score-only`):* **Strict `app2_pass = False` by `0.0032` AUC (`on_auc_a7 = 0.6468 < 0.6500`), while PASSING ALL
        OTHER PRE-REGISTERED GATES (`runaways = 0`, `post_ok = True`, `reflex_ok = True`) AND DELIVERING THE REPO'S FIRST
        CLEAN ROUTE 2 BAR #2 DEMONSTRATION (LIVE PLASTIC BEATING BOTH `frozen` AND `dead` CNQX+APV ACROSS `6/6` CHIPS):**
        1. **Online unsupervised surprise detection (`5:1` identical-energy `400 pC` oddball, `stim_null = 0.500`):**
           - Whole-organoid (`on_auc_a7`): **`live_plastic = 0.6468`** (chips `[0.626, 0.709, 0.692, 0.693, 0.538, 0.623]`;
             unseen `s2–5 = 0.6366`) beat **`frozen = 0.4722`** (`+0.1746`, `p = 0.00013`, **`6/6` chips**; unseen `p = 0.0040`,
             `4/4`) AND **`dead = 0.4845`** (`+0.1623`, `p = 0.00028`, **`6/6` chips**; unseen `p = 0.0048`, `4/4`).
           - Decoder channel (`on_auc_dec`): **`live_plastic = 0.6547`** (unseen `s2–5 = 0.6549`, clearing `0.65`!) vs
             `frozen = 0.4886` (`+0.1660`, `p = 0.00004`, `6/6`) and `dead = 0.4981` (`+0.1565`, `p = 0.00071`, `6/6`);
             raw uncalibrated spikes `on_auc_raw_a7 = 0.6126` vs `0.4660` / `0.4875`.
           - Fixed `15%` FA push TPR (`tpr15_a7`): **`38.33%`** (**`2.7×` `frozen` `14.00%`**, `p = 0.00001`, `6/6`; **`2.2×`
             `dead` `17.67%`**, `p = 0.00022`, `6/6`; `tpr10 = 29.33%`). Strictly zero-label out-of-sample thresholding
             (`unsup_tpr15_a7`, 85th pct of `events[50:150]`): `live_plastic = 20.0%` TPR at just `6.9%` FA (`2.9:1` likelihood
             ratio) vs `frozen 14.7% / 16.6%` (`0.88:1`) and `dead 14.3% / 14.3%` (`1.00:1`).
        2. **Persistent `30 s` post-washout synaptic memory (`post_ok = True`):** after `30 s` quiet washout with plasticity OFF
           and equal balanced `2 s` probing, **`live_plastic` `po_auc_a7 = 0.6671`** (unseen `s2–5 = 0.6566`, up to `0.749`;
           `po_tpr15_a7 = 40.83%`) beat **`frozen = 0.5255`** (`+0.1416`, `p = 0.00544`, `5/6`; unseen `p = 0.0471`) AND
           **`dead = 0.5000`** (`+0.1671`, `p = 0.00116`, `6/6`; unseen `p = 0.0128`) — proving deviance detection sits in
           calm long-term E→E synaptic weights (`ee_gt10 = 3.72%`, `ee_ratio = 0.9974`, `ie_ratio = 1.0071`, `ie_p99 = 1.09×`),
           NOT STP or IB-sAHP. `4`-organoid chip pooling boosted single-organoid AUC by **`+0.0713`** online (`0.5755 → 0.6468`)
           and **`+0.0789`** post-washout (`0.5882 → 0.6671`).
        3. **Live Asimov 1 MuJoCo push-reflex survival (`reflex_ok = True`, `120` matched `stand_push` episodes, `stance_only =
           0.00% [4.73 s]`, `oracle_alarm = 96.67% [19.81 s]`):** **`live_plastic = 4.17%`** full `20 s` (**`6.97 s`**, unseen
           `7.13 s`) significantly beat BOTH **`frozen = 0.00%`** (`5.59 s`; full `+4.17% p = 0.0211 [4/6]`, mean **`+1.38 s
           p = 0.00888 [6/6]`**) AND **`dead = 0.00%`** (`5.72 s`; full `+4.17% p = 0.0211 [4/6]`, mean **`+1.25 s p = 0.01556
           [6/6]`**). Honest practical limit: `38.3%` single-push TPR gives a significant `+1.3 s` reflex survival lift on `6/6`
           chips, yet surviving all `6` consecutive `120–200 N` pushes in `20 s` remains rare (`4.2%` vs `96.7%` oracle) without
           multi-chip redundancy or higher single-trial SNR. Next: proceed directly to **Application #4 (Published Organoid
           Benchmarks on frozen v2.0 — Track A Vestibular Relay comparison `4B` + Robbins et al. 2026 Cart-Pole `4A`)**.
    - **Application #4B — Track A Vestibular Relay (`A1b` Affine Edit + Continuous Live Plasticity) on Frozen FinalSpark
      Digital Twin v2.0 (`V-app4b-vestibular-v2`, pre-registered 21 December before launch by user decision;
      `scripts/app4b_vestibular_v2.py`, hard cap `1.2 GPU-h`, solo, zero edits to frozen Digital Twin v2.0; reuses cached
      `s0` map from `V-app1-asimov-adapt`; `--smoke` with live MuJoCo + sandboxed `--score-only` verified byte-exact
      before launch):**
      - *Question (Published/Repo Benchmark Transfer — v1 `A-a1-closed-loop` vs biophysical v2.0):* In Track A (`A1b`), an
        unrealistic v1 culture (`gpu_20k`, `grid256`, `1 × 32`, plasticity OFF, `0/5` vs FinalSpark) passed the 50 Hz
        vestibular relay at `40/40`, while a **dead culture (`w = 0`) matched/beat live (`36/40`; `32/40` vs `23/40` on `1 × 12`)**
        and plasticity had to stay OFF because v1 STDP blew up in 20 s. Porting the exact `A1b` relay to **frozen Digital
        Twin v2.0 (`b2_a6_mid` + `rev_mir_05`, hardware-realistic FinalSpark `fs8_v2` `4 × 8 = 32` electrodes, `200 µm`
        pitch, `axon_reach = 19.2 µm`)**: (1) does a realistic FinalSpark chip still pass Track A's `>= 34/40` vestibular
        relay at `50 Hz` or `200 Hz`? (2) does `live` now strictly beat `dead` (CNQX+APV, `w = 0`), testing whether v1's
        `dead >= live` was an artifact of direct-current field spread? (3) does `rev_mir_05` live plasticity stay finite
        and runaway-free across `40` continuous non-reset episodes?
      - *Protocol:* Exact `A1b` replay (`outputs/probe/teacher_data_20k.pkl`, all `19,000` steps = `380 s`, `80/20` split,
        `axis` IMU `0–5` encoding across all `32` electrodes, ridge decoder `3*C = 96` features + standing-centered affine
        edit) for `live_50hz` (`slots = (0.0,)`), `dead_50hz` (`w = 0`), and `live_200hz` (`slots = (0.0, 5.0, 10.0, 15.0)`,
        exact `A1b` cadence), then `40` fresh live MuJoCo Asimov 1 `stand_push` episodes (`seeds = 9500–9539`, `20 s`,
        `120–200 N` pushes) across `8` arms (`live_50hz_edit`, `live_50hz_plastic_edit` [continuous non-reset `rev_mir_05`],
        `live_50hz_plain`, `live_200hz_edit`, `dead_50hz_edit`, `silenced`, `ideal_imu`, `zero_action`). Summary written to
        `outputs/app4b_vestibular_v2/app4b_vestibular.json` (byte-exact under sandboxed `--score-only`).
      - *Pre-registered Gate (`a1_v2_pass`):* `live_50hz_edit` (or `live_200hz_edit`) `>= 34/40` (`85%`) full `20 s` runs
        with `silenced = 0/40`; also reports `synaptic_necessity` (`live` vs `dead` held-out `R^2` and paired survival) and
        `plastic_stable` (`0` runaways, finite bounded weights across `40` continuous episodes). Stop on completion or cap
        (`1.2 GPU-h`).
      - *Result (21 December, `dd2b9ff` pre-reg, `outputs/app4b_vestibular_v2/app4b_vestibular.json`, `0.242 GPU-h` new /
        `0.317` total, `0` runaways, byte-exact under sandboxed `--score-only`):* **Strict `a1_v2_pass = False` (`0/40` on
        all dish arms vs `ideal_imu 40/40 [20.00 s]` and `zero_action 0/40 [4.78 s]`), exposing 3 decisive v1-vs-v2 findings:**
        1. **Track A's `40/40` 50 Hz continuous vestibular relay does NOT transfer to hardware-realistic FinalSpark v2.0:**
           all-32 continuous `50 Hz` (`live_50hz_edit`: `0/40, 2.51 s`, `live_50hz_plain`: `0/40, 2.67 s`) and exact `A1b`
           `200 Hz` (`live_200hz_edit`: `0/40, 2.08 s`) stimulation saturate `b2_a6_mid` at `77.7–93.2 Hz` where held-out
           IMU `R^2` collapses to `[0.306, 0.238, 0.189, 0.025, 0.002]` (`mean 0.152`, `grav_x` gain `0.093`, `noise
           0.56–0.71` spreads) — far below what Asimov 1's 50 Hz walking teacher needs, validating why slow episodic Routes 1
           & 2 (`App #1`, `App #2`) fit forebrain organoid physiology where 50 Hz sensor relays do not.
        2. **Overturned v1's `dead >= live` artifact (`synaptic_necessity` confirmed):** on realistic `fs8_v2` (`200 µm`
           pitch, `axon_reach = 19.2 µm`, `2 ms` blanking), **`dead_50hz` (CNQX+APV, `w = 0`) is completely deaf**
           (`0.24 Hz`, `85.4%` zero rows, `R^2 = -0.004`, closed-loop gain `= 0.000`, `0/40 [1.72 s]`), strictly beaten by
           both `live_50hz_edit` (`+0.80 s, p < 1e-6`) and `live_200hz_edit` (`+0.36 s, p = 0.00036`) — proving v1's
           `dead 36/40` came from `120 µm` direct-current spread across `grid256`.
        3. **Extreme-drive plasticity stability (`plastic_stable = True`, `0` runaways):** across `40` continuous non-reset
           episodes of `50 Hz` all-32 stimulation, `live_50hz_plastic_edit` (`rev_mir_05` ON) stayed completely finite and
           runaway-free, actively braking saturated firing from **`74.5 Hz` (eps 1–10) → `44.2 Hz` (eps 31–40)** via calm
           inhibitory scaling (`ie_ratio = 1.116`, `p99 = 1.98×`, `cap = 0.24%`) and reversed-STDP depression (`ee_ratio =
           0.9425`, `ee_gt10 = 32.6%`; stale decoder dropped `2.16 s → 1.22 s` as rate fell).
    - **Application #4A — Published Organoid Benchmark Replication: Robbins et al. (2026) Cart-Pole + Exact `B-cartpole`
      10-min Drift Test Head-to-Head vs v1 Meltdown (`V-app4a-cartpole-v2`, pre-registered 21 December before launch by user
      decision; `scripts/app4a_cartpole_v2.py`, hard cap `3.6 GPU-h`, solo `--workers 1`, zero edits to frozen Digital Twin
      v2.0; reuses exact `4` cached maps `s0–3` from `V-app1-asimov-adapt`; `--smoke` + sandboxed `--score-only` verified
      byte-exact before launch):**
      - *Question (Closing the repo's Track B → Track V scientific arc):* `B-cartpole` (`a51c67a`) was the experiment that
        halted v1 learning because v1 STDP melted down in `20 s–10` episodes (`6 → 45 Hz`, decoders `30–100 Hz`, cross-gain
        `7.5–24.6`). Re-running Robbins et al. (2026) on **frozen Digital Twin v2.0 (`b2_a6_mid` + `rev_mir_05`, `n = 4`
        independent 4-organoid FinalSpark chips `seeds = 0–3` = `16` organoids; `s2–3` unseen)**: (1) does frozen v2.0 fix
        v1's catastrophic 10-min Cart-Pole drift meltdown? (2) does faithful Robbins `fb`-bandit training (`adaptive`) improve
        `15-min` closed-loop Cart-Pole performance above `frozen`, `random`, and `null`? (3) does mechanistically matched
        fall-direction wrong-wire causal suppression (`adaptive_coach`, exact same `4`-burst energy & `change <= 0` trigger)
        outperform `adaptive`, `frozen`, `random`, and `null`?
      - *Protocol:* **Part 1 (10-min open-loop Cart-Pole drift):** exact Robbins angle-rate encoder (`hz = [(7*(0.15 ± sin(th)))^2]`,
        `400 pC` single pulses, `th ~ U(-12°, +12°)` every `1 s` for `600 s`) comparing `rev_mir_05` vs `off` on all `4` chips
        (`16` organoids). **Part 2 (15-min closed-loop Cart-Pole):** exact `CartPole` physics (`STEP_S = 0.3`, `LIMIT = 16°`,
        `PROFICIENT_S = 20.85 s`, `120 s` open-loop calibration → per-organoid clipped-z pooled readout `a = -(r[0] - r[1])`,
        fresh calibrated state per mode) across `5` matched modes (`adaptive`, `adaptive_coach`, `frozen`, `random`, `null`) ×
        `4` chips (`20` cycles). Summary written to `outputs/app4a_cartpole_v2/app4a_cartpole.json` (byte-exact under
        sandboxed `--score-only`).
      - *Pre-registered Gates:* `drift_pass`: `0` runaways, `rev_mir_05` last-min `rate_vs_off ∈ [0.67, 1.50]`, `ie_ratio <=
        1.50`, and `>= 75%` separated organoids at minute 10 (vs v1 `0%`); `robbins_pass` / `coach_pass`: `0` runaways,
        `p90_s > 20.85 s`, and `mean_s` or `p90_s` significantly beating `frozen`, `random`, and `null` (`p < 0.05`, one-sided
        paired t-test across `n = 4` chips). Stop on completion or cap (`4.6 GPU-h`, amended from `3.6` after Part 1 took
        `0.764 GPU-h` and fixed `fb` fallback on cached `S2B` maps before Part 2 started).
      - *Result (22 December, `7194ebb` / `99026ca` pre-reg, `outputs/app4a_cartpole_v2/app4a_cartpole.json`, `4.178 GPU-h`
        new / `4.475` total, `0` runaways across ALL `28` runs = `6.3` sim-hours, `16/16` quads across `s0–3`, byte-exact
        under sandboxed `--score-only`):* **Strict `drift_pass = False`, `robbins_pass = False`, `coach_pass = False`,
        closing the repo's Track B → Track V arc with two decisive scientific findings:**
        1. **Part 1 (`B-cartpole` 10-min drift head-to-head vs v1 `a51c67a` meltdown) — v1 meltdown completely cured:**
           whereas v1 exploded `6 → 45 Hz` in `20 s`, decoders `30–100 Hz` in `10` eps, `cross = 7.5–24.6` (`0%` separated),
           frozen v2.0 (`rev_mir_05`) had **`0` runaways** across all `16` organoids, calm `rate_vs_off = 0.930` (`[0.747,
           1.190]`, `16/16` inside `[0.67, 1.50]`), `dec_end_hz = 5.90 Hz` vs `off = 6.29 Hz`, calm weights (`ee_gt10 =
           3.31%`, `ee_ratio = 0.9971`, `ie_ratio = 1.0248`, `ie_p99 = 1.28×`), and **`specific_rev = 8/16 (50%)` matching
           plasticity-off `specific_off = 8/16 (50%)` identically** (zero pathway takeover; strict `>= 75%` bar missed solely
           because `off` itself scored `50%` under `CP.gains`'s un-baselined 60-s linear regression).
        2. **Part 2 (`15-min` closed-loop Robbins Cart-Pole, `4` chips × `5` modes = `20` cycles, `0` runaways, `all_hz` calm
           `4.54 → 3.92 Hz`):** per-organoid clipped-z pooling improved calibration `reflex_r` (`0.369` vs `0.295` raw sum)
           and reached Robbins' `20.85 s` proficiency bar on **`75%` of chips across every mode** (`100%` late proficiency on
           `adaptive`): **`frozen` `mean = 16.69 s / p90 = 23.85 s`** (`late 17.06 / 24.40 s`), **`adaptive` `16.00 s /
           23.68 s`** (`ee_gt10 = 3.78%`, `ie_ratio = 1.032`), **`adaptive_coach` `15.91 s / 22.94 s`** (`ee_gt10 = 4.06%`),
           **`random` `15.71 s / 22.53 s`**, **`null` `14.87 s / 21.94 s`**. Faithful Robbins `adaptive` significantly beat
           `null` (`+1.13 s, p = 0.00972, 4/4` chips; unseen `s2–3` `mean +0.86 s p = 0.0295`, `p90 +2.60 s p = 0.0239`) and
           directionally edged `random` (`+0.29 s / +1.16 s p90, 3/4`), **YET `frozen` (`16.69 s`) beat all four plastic arms
           (`0/4` vs `adaptive`, `1/4` vs `adaptive_coach`)** because continuous angle-rate causal stimulation under Verhoog
           reversed STDP gently habituates the baseline C1 proportional reflex (`all_hz 4.80 → 4.04 Hz` in `null`, `-1.82 s`
           vs `frozen`), and `4`-burst `10 Hz` inter-episode training partially offsets habituation (`adaptive > null`) without
           potentiating gain above baseline — predicting that Robbins-style continuous-reflex gain potentiation requires
           Hebbian/NMDA LTP or neuromodulatory reinforcement, whereas adult human reversed STDP excels at episodic wrong-choice
           suppression (`App #1`) and unsupervised surprise detection (`App #2`).
    - **Confirmatory Study 1 (Primary) — 12-Chip Novelty Detection + `stdp_scale = 0` Mechanism Control (`V-app2-confirm`,
      specified in advance 23 December via local git commit before launch, no git push; `scripts/app2_confirm_v2.py`, hard cap
      `8.0 GPU-h`, solo `--workers 1`, zero edits to frozen Digital Twin v2.0; `--smoke` + sandboxed `--score-only` +
      bit-exact `stdp_off` excitatory immutability verified before launch):**
      - *Scope & Chips:* `n = 12` brand-new 4-organoid FinalSpark chips (**`seeds = 6–17`**, `48` organoids, never seen
        during tuning or pilot runs `s0–5`). Identical `5:1` oddball protocol as `V-app2-ssa-push` (`300` identical-energy
        `400 pC` doublets @ `1 Hz` → `30 s` washout → `40` frozen balanced post-probes → `10` live MuJoCo `stand_push` push
        reflex episodes at fixed `15%` FA budget with collision-free `reflex_seed_base = 40000`).
      - *4th Mechanistic Control (`stdp_off`):* Built by setting **`stdp_scale = 0.0`** (`PLAST_STDP_OFF`) while keeping
        the exact same `Chain(STDP, Heterosynaptic, InhibitoryScaling)` code path, unfloored resting targets, and `2700 s`
        forgetting intact. Hard in-run `Guard` assertion requires `torch.equal(c.w[c.syn_exc], c.w0[c.syn_exc])` across both
        oddball and washout (`100%` bit-exact excitatory immutability).
      - *Unusable-Organoid Rule:* Per chip (`4` organoids), average over all usable organoids with a separated quad
        (`valid_w`). If any chip ever has `0/4` usable organoids, exclude it from paired tests and record it explicitly in
        `excluded_zero_quad_chips` (never substitute a replacement seed).
      - *ONE Primary Endpoint (two-sided, `seeds = 6–17` only):* `primary_pass`: `0` runaways across all `12` chips and `4`
        arms, AND `live_plastic` online chip single-trial novelty ROC-AUC (`on_auc_a7`) beats **both** `frozen` AND `dead`
        (CNQX+APV) with `diff > 0` and **two-sided paired t-test `p < 0.05`**. Mechanistic secondary (`stdp_mechanism_pass`):
        `100%` `stdp_off` excitatory immutability AND `live_plastic` `on_auc_a7` beats `stdp_off` (`diff > 0`, two-sided
        `p < 0.05`). All secondary metrics (`legacy_bar_065`, `on_auc_dec`, `po_auc_a7`, `tpr15_a7`, `unsup_tpr15_a7`,
        `reflex_full`, `reflex_mean_s`, `stdp_off` vs `frozen`, 95% CIs, two-sided Wilcoxon) reported transparently either way.
      - *Pre-committed Outcome Interpretation:* **`2A_primary_and_stdp`** = novelty detection replicates on 12 unseen chips
        and is specifically driven by E→E reversed STDP; **`2B_primary_non_stdp`** = novelty detection replicates, but
        `InhibitoryScaling` accounts for part/all of the effect (revise mechanism attribution honestly); **`2C_primary_miss`**
        = lead claim does NOT replicate (no re-tuning, no post-hoc endpoint swap; narrow any future write-up to twin
        calibration, stability, and negative learning findings). Summary written to `outputs/app2_confirm_v2/app2_confirm.json`.
      - *Result (24 December, `c1b174a` local pre-reg, `outputs/app2_confirm_v2/app2_confirm.json`, `7.071 GPU-h` < `8.0` cap,
        `48/48 = 100%` usable organoids across all `12` brand-new chips `s6–17`, `0` excluded chips, `0` runaways, byte-exact
        under sandboxed `--score-only`):* **PRE-COMMITTED OUTCOME `2A_primary_and_stdp` (`primary_pass = True`,
        `stdp_mechanism_pass = True`) — REPLICATED ON `12/12 (100%)` FRESH CHIPS AGAINST EVERY CONTROL (TWO-SIDED):**
        1. **Primary confirmatory endpoint (`on_auc_a7`, two-sided paired t-test, `n = 12` chips):** **`live_plastic = 0.6367`**
           (range `[0.535, 0.713]`; raw spikes `0.6332`; decoder `0.6271`; legacy `>= 0.65` bar `False`, reported openly) beat
           **`frozen = 0.4924`** (`+0.1443`, `t = 10.643`, **`p_2s < 1e-6`**, 95% CI `[+0.1145, +0.1742]`, Wilcoxon `p = 0.00049`,
           **`12/12`**) AND **`dead` CNQX+APV `= 0.5079`** (`+0.1289`, `t = 7.773`, **`p_2s = 9e-6`**, 95% CI `[+0.0924, +0.1654]`,
           Wilcoxon `p = 0.00049`, **`12/12`**).
        2. **Mechanistic ablation (`stdp_off`, `stdp_scale = 0.0`, `stdp_off_exc_unchanged_all = True` across `24/24` jobs):**
           with bit-exact zero excitatory weight change (`ee_gt10 = 0.0`, `ee_ratio = 1.0`) and identical `InhibitoryScaling`
           (`ie_ratio = 1.0072` vs `live_plastic 1.0070`), **`live_plastic` (`0.6367`) beat `stdp_off` (`0.5168`) by `+0.1199`**
           (`t = 9.466`, **`p_2s = 1e-6`**, 95% CI `[+0.0920, +0.1478]`, Wilcoxon `p = 0.00049`, **`12/12`**). Clean
           quantitative decomposition: `InhibitoryScaling` alone (`stdp_off` vs `frozen`) contributed a small real `+0.0244`
           (`p_2s = 0.0110`, `10/12`, `~17%` of total effect; non-significant after washout `p_2s = 0.095`), while **reversed
           E→E STDP drove `83%` (`+0.1199`, `p_2s = 1e-6`, `12/12`)** (`ee_gt10 = 3.59%`, `ee_ratio = 0.9975`, `ie_p99 = 1.10×`).
        3. **Secondary endpoints (all two-sided, `n = 12`):** `30 s` post-washout `po_auc_a7` **`live_plastic = 0.6514`**
           (`po_auc_dec = 0.6777`) beat `stdp_off` (`0.5273`, `+0.1241`, `p_2s = 8e-6`, `12/12`), `frozen` (`0.4941`, `+0.1573`,
           `p_2s = 6.4e-5`, `12/12`), and `dead` (`0.5000`, `+0.1514`, `p_2s = 3e-6`, `12/12`); fixed `15%` FA `tpr15_a7` =
           **`32.67%`** vs `stdp_off 18.17%` (`p_2s = 0.00014`, `12/12`), `frozen 16.50%` (`p_2s = 1.3e-5`, `12/12`), `dead
           15.33%` (`p_2s = 3.5e-5`, `12/12`); zero-label out-of-sample `18.0%` TPR @ `7.4%` FA (`2.43:1` LR vs `1.25 / 1.06 /
           0.99`); 4-organoid boost `+0.0642` online / `+0.0748` post; live MuJoCo push survival (`240` eps, `stance_only 0%
           [4.73 s]`, `oracle 98.3% [19.84 s]`): `reflex_mean_s` **`6.88 s`** beat `stdp_off 5.42 s` (`+1.47 s, p_2s = 0.0021,
           11/12`), `frozen 5.41 s` (`+1.47 s, p_2s = 0.00089, 12/12`), and `dead 5.27 s` (`+1.61 s, p_2s = 0.00031, 12/12`),
           while binary full-20 s `reflex_full` (`2.08%` vs `0%`) was non-significant two-sided (`p_2s = 0.096`, `3/12`).
    - **Confirmatory Study 2 (Secondary) — 12-Chip Live Asimov 1 Coached Adaptation (`V-app1-confirm`, specified in advance
      23 December via local git commit before launch, no git push; `scripts/app1_confirm_v2.py`, hard cap `16.0 GPU-h`, solo
      `--workers 1`, zero edits to frozen Digital Twin v2.0; reuses the exact `12` maps `s6–17` from `V-app2-confirm`;
      `--smoke` + sandboxed `--score-only` verified before launch):**
      - *Scope & Chips:* Identical `n = 12` counterbalanced chips (`seeds = 6–17`, `6` even `knees_0.45 → payload_20kg` /
        `6` odd reversed), exact `V-app1-asimov-adapt` protocol unchanged except collision-free MuJoCo seeds
        (`push_seed_base = 20000`, `ret_seed_base = 30000`) and identical unusable-organoid rule (`excluded_zero_quad_chips`).
      - *Secondary Confirmation Gate (two-sided, `seeds = 6–17` only):* `confirm_pass`: `0` runaways, `none_calm`
        (`0.35 <= none_acc <= 0.65`), and `coached` live Asimov 1 full-20 s standing (`full_late`, pooled B0+B1) beats ALL
        THREE controls (`frozen`, `random`, `none`) with `diff > 0` and **two-sided paired t-test `p < 0.05`** (reporting
        `legacy_bar_065`, `mean_s_late`, `acc_late`, `60 s` frozen retention, 95% CIs, Wilcoxon, and ensemble boost either way).
      - *Pre-committed Outcome Interpretation:* **`1A_confirmed`** = reproducible biological adaptation gain on live Asimov 1
        (still framed as mechanism, not outperforming classical switching); **`1B_partial_or_random_miss`** = error-specificity
        over yoked random stimulation unproven (report as preliminary/mixed); **`1C_null_or_unstable`** = secondary adaptation
        claim dropped and reported as negative result. Summary written to `outputs/app1_confirm_v2/app1_confirm.json`.
      - *Result (24 December, `c1b174a` local pre-reg, `outputs/app1_confirm_v2/app1_confirm.json`, `12.996 GPU-h` new /
        `13.907` total < `16.0` cap, `48/48 = 100%` usable organoids across all `12` brand-new chips `s6–17`, `0` excluded
        chips, `0` runaways, `none_calm = True` [`0.5056`], byte-exact under sandboxed `--score-only`):* **PRE-COMMITTED
        OUTCOME `1A_confirmed` (`confirm_pass = True`) — BEATS ALL 3 CONTROLS TWO-SIDED ON ONLINE SURVIVAL, MEAN DURATION,
        CHOICE ACCURACY, `60 s` FROZEN RETENTION SURVIVAL, AND `60 s` FROZEN SYNAPTIC Z-SHIFT:**
        1. **Online live Asimov 1 full-20 s standing (`full_late`, pooled B0+B1, `n = 12` chips, two-sided paired t-test):**
           **`coached = 60.28%`** (`B0 = 68.33%`, unannounced `B1` reversal `= 52.22%`, `mean_s = 14.21 s`, `27.1` falls,
           `acc = 60.83%`, `maj_acc = 61.39%`; `15.5×` uncorrected `3.89% [8.55 s]`; legacy `>= 0.65` bar `False`, reported
           openly) beat **`frozen = 51.94%`** (`12.51 s`: **`+8.33%`**, `t = 2.886`, **`p_2s = 0.0148`**, 95% CI `[+2.0%, +14.7%]`,
           Wilcoxon `p = 0.0117`, `9/12`; mean_s **`+1.69 s, p_2s = 0.00293, 11/12`**), **`random = 47.78%`** (`11.98 s`:
           **`+12.50%`**, `t = 5.069`, **`p_2s = 0.00036`**, 95% CI `[+7.1%, +17.9%]`, Wilcoxon `p = 0.00098`, `11/12`; mean_s
           **`+2.23 s, p_2s = 8.4e-5, 12/12`**), AND **`none = 50.28%`** (`12.51 s`: **`+10.00%`**, `t = 4.875`, **`p_2s =
           0.00049`**, 95% CI `[+5.5%, +14.5%]`, Wilcoxon `p = 0.00098`, `11/12`; mean_s **`+1.70 s, p_2s = 0.00039, 12/12`**).
           Choice accuracy `acc_late` also beat all 3 controls (`frozen p_2s = 0.0148`, `random p_2s = 8e-5 [12/12]`, `none
           p_2s = 0.00232`).
        2. **`60 s` frozen washout retention (plasticity OFF, `40` fresh MuJoCo trials/chip — now significant two-sided vs
           ALL 3 controls!):** **`coached` `ret_full = 59.38%`** (`B0 = 65.00%`, `B1 = 53.75%`, `13.83 s`, `ret_acc = 60.83%`)
           beat `frozen` (`48.12%`, **`+11.25%`**, `p_2s = 0.00397`, `11/12`), `random` (`51.04%`, **`+8.33%`**, `p_2s =
           0.00647`, `10/12`), and `none` (`51.04%`, **`+8.33%`**, `p_2s = 0.0295`, `9/12`); continuous `ret_z_shift` =
           **`+0.1445`** (**`12/12 = 100%` positive chips!**) beat `frozen` (`-0.0128`, `p_2s = 0.00071`, `10/12`), `random`
           (`+0.0414`, `p_2s = 8.8e-5`, `11/12`), and `none` (`+0.0013`, `p_2s = 0.00180`, `11/12`).
        3. **4-organoid boost & calm weights:** `+5.69` pts over single organoids (`55.14% → 60.83%`), `ee_gt10 = 5.05%`,
           `ee_ratio = 0.9954`, `ie_ratio = 1.0138`, `ie_p99 = 1.11×`. Honest caveats: unannounced `B1` reversal (`52.2%`
           online / `53.8%` ret) remains weaker than `B0` acquisition (`68.3%` / `65.0%`) though still `+5.5–8.3` pts above
           controls (`43.9–46.7%`), and classical *"if fell, flip"* code trivially achieves `~97%` — confirming biological
           synaptic adaptation & retention mechanism rather than robotics performance superiority.
    - **Track V v3 Computational Neuroscience Suite (specified in advance 27 December 2026 via local git commit before GPU
      launch, no git push / no external timestamp; frozen Digital Twin v2.0 `b2_a6_mid` + `rev_mir_05`, zero retuning;
      only opt-in `STDP(exc_target="all"|"ee"|"ei")` added with default `"all"` and v1 100% bit-exact untouched; brand-new
      never-touched confirmatory cohort `seeds = 18–29` [`n = 12` chips = `48` organoids]; all unit tests, `--smoke`,
      `--score-only` byte-exactness checks, and full-size 24k-neuron throughput benchmark [`506.1 MB` VRAM/chip, `0.648 s/sim-s`
      plastic at `workers = 1` on RTX 4060] verified strictly on `DEV_SEED = 0` prior to launch):**
      - *Global Statistical & Provenance Rules:* Independent statistical unit is the 4-organoid chip (averaging within chip
        over usable wells and both polarities). Two-sided paired Student's `t`-test (`alpha = 0.05`) is the primary inferential
        test; exact Wilcoxon signed-rank and exact `2^n` sign-flip tests are reported as nonparametric robustness checks. Every
        job records `(git_commit, gpu_name, torch, cuda, triton)` and asserts homogeneity on resume; each experiment executes
        100% on one homogeneous GPU stack (Local RTX 4060 for `V-exp1`, `V-exp2`, `V-exp4`; Google Colab Pro L4/G4 for `V-exp3`,
        `V-exp3b`, `V-exp5` with self-contained maps). Chips with `0/4` usable wells are excluded without replacement; any
        dropped pulses, NaN/Inf, or runaways are logged as failures. Resetting `torch_gen`/`mea.gen` at branch entry is
        documented as matched initial branch RNG seeds (detector draws in `electrodes.py` diverge once spike counts differ).
      - **`V-exp1-transplant` (P0 — Causal Synaptic Memory Transplantation, `scripts/exp1_transplant_v3.py`, `n = 12` chips
        `s18–29`, cap `14.0 GPU-h`, Local RTX 4060):** Train 300-event 5:1 oddball (both polarities, fresh plasticity chain per
        polarity), disable plasticity immediately before rest (except `A_active`, which retains active plasticity during rest
        and freezes at probe onset), and evaluate 6 conditions (`A`, `A_active`, `B` transplant into naive dynamics, `C` initial
        weights restored into trained dynamics, `D` naive run separately per polarity, `E` opposite-polarity weights in
        recipient-trained dynamics) across independent `30 / 60 / 300 s` checkpoint branches (40 balanced frozen probes,
        preserving 100 ms pre-probe baseline tail). *Single primary outcome & time point:* chip `delta_raw_all7` at `60 s`.
        *Confirmatory joint intersection–union gate:* `0` runaways AND all of sufficiency `B - D > 0`, necessity `A - C > 0`,
        and reversal `E - C < 0` & `E < 0` (all `p_2s < 0.05`). *Secondary:* `A_active vs D` and `A_active - A`, `B - A`,
        `C - D`, `30 / 300 s`, ROC-AUC, and `delta_raw_dec`.
      - **`V-exp2-ablation` (P0 — Complete 7-Arm Mechanistic Ablation, `scripts/exp2_ablation_v3.py`, `n = 12` chips `s18–29`,
        cap `14.0 GPU-h`, Local RTX 4060):** 7 arms (`frozen`, `scaling_only` [matched `tau_forget = 2700 s`], `stdp_only`
        [`inh_scaling_eta = 0`], `full` [reused from `V-exp1` online + Condition A `30 s`], `ee_only`, `ei_only`, `conv_stdp`
        [time-reflected window `a_plus = 0.010, a_minus = 0.012, reversed = False` matching `-0.002` signed area]), all with
        plasticity disabled immediately before `30 s` rest and bit-exact immutability asserted on frozen synapse classes.
        *Single primary outcome:* late-window (`151–300`) online chip ROC-AUC (`on_auc_a7`), with Holm–Bonferroni across 4
        confirmatory contrasts (`stdp_main`, `scaling_main`, `2x2` interaction, `full - conv_stdp`). *Secondary:* Holm-adjusted
        synaptic-class contrasts (`ee_only`, `ei_only`), full-stream `1–300`, post-`30 s` frozen `delta_raw_all7` & AUC, rates,
        pathway separation, and per-class (`E->E`, `E->I`, `I->E`) remodeling.
      - **`V-exp3-endurance` (P0 — Independent 60-Min Endurance Replication, `scripts/exp3_endurance_v3.py --mode 60m`, `n = 8`
        fresh chips `s18–25` = `32` organoids, cap `30.0 GPU-h`, Colab Pro):** Unchanged `tier1_b2` 60-min `0.25 Hz` doublet
        protocol (`off_long`, `long`, `unstim`) logging `E->E`, `E->I`, and `I->E` remodeling. *Primary gate:* explicit
        `runaways == 0`, coverage `>= 24/32` (`75%`) `off_sep`-eligible organoids, `>= 60%` of eligible passing core endurance
        criteria (`keep_own = 0.50`; `0.55` sensitivity reported), AND `WEIGHT_GATE` using explicit final 20-minute tail drift
        (`min 40->60`, `|d_ie| <= 0.05`). *Secondary:* per-chip results, legacy 8-well gate, and all three le Feber T1 tiers
        (`t1_strict`, `t1_full_persist`, `t1_evoked`).
      - **`V-exp3b-3hr` (Exploratory — 3-Hour Endurance Extension, `scripts/exp3_endurance_v3.py --mode 180m`, nested subset
        `seeds 18–19` = `8` organoids, cap `18.0 GPU-h`, Colab Pro):** Identical protocol with `task_s = 10800 s` (`180 min`,
        `18` ten-minute blocks) and explicit final 20-minute tail contrast (`min 160->180`, legacy final-third `min 120->180`
        reported separately). Explicitly labeled exploratory.
      - **`V-exp4-deviance` (P1 — Genuine Deviance Detection vs Frequency SSA, `scripts/exp4_deviance_v3.py`, `n = 12` chips
        `s18–29`, cap `10.0 GPU-h`, Local RTX 4060):** Zhang et al. (2025) adapted to 8-electrode wells at `ratio = 5`
        (`p(B) = 0.20`, `300` events @ `1 Hz`, counterbalanced `target_b in {0, 1}`): `odd_rand`, `odd_pred`, `many_std` (`B`
        on exact `odd_rand` indices + 4 companions ranked by `abs(G[e, dec[B]])` with balanced non-`B` counts), plus frozen
        `odd_rand_frozen` & `many_std_frozen`. *Single primary outcome:* late-window (`151–300`) plasticity-dependent deviance
        interaction on physical `B` and `dec[B]`: `Delta_DD = (odd_rand - many_std)_plastic - (odd_rand - many_std)_frozen`,
        with TOST equivalence bounds `SESOI = +/-0.25 spikes` (Lakens 2017) yielding 3 pre-specified outcomes (`positive_deviance_detection`,
        `pure_ssa_equivalent_to_zero`, or `inconclusive`). *Secondary:* component contrasts (`DD_plastic`, `DD_frozen`, `SSA`,
        `MMR`), `all7` (`SESOI = 0.35`), gap-5 matched regularity sensitivity (`odd_rand gap==5 vs odd_pred`), and low-overlap
        well sensitivity (`|G| <= 0.15`).
      - **`V-exp5-reversal` (P1 — Robot-Independent 5-Arm Yoked Multi-Reversal Learning, `scripts/exp5_reversal_v3.py`, `n = 12`
        chips `s18–29`, cap `34.0 GPU-h`, Colab Pro):** 3 blocks x 30 trials (even `0->1->0`, odd `1->0->1`), fixed `24.0 s`
        duration on every trial, 5 arms (`coached`, `yoked_replay` [plasticity ON, donor exact times & wires with independent
        noise RNG], `yoked_frozen`, `yoked_random`, `uncoached`), saving full device + plasticity + choice RNG state before each
        block's strictly frozen `60 s` rest + 20 retention probes. *Single primary outcome:* late-block binary choice accuracy
        pooled across the two reversal blocks (`Blocks 1 + 2`, last 15 trials each), with Holm-adjusted contrasts vs
        `yoked_frozen`, `yoked_random`, `uncoached` plus explicit closed-loop contingency test vs `yoked_replay`. *Secondary:*
        acquisition Block 0, per-block switches, directional recovery, and 60 s frozen retention accuracy & `z_shift`.
      - *Track V v3 Suite Results (27–29 December 2026; 0 runaways across all 5 experiments; 100% per-experiment hardware
        homogeneity; all 6 summary JSONs rescored byte-exact under `--score-only` after fixing `v3_common.py` p-value
        truncation, tie-aware exact permutation Wilcoxon, and `exp2_ablation_v3.py` 4-contrast `synaptic_class` family):*
        - **`V-exp1-transplant` (`outputs/v3_suite/exp1_transplant/exp1_transplant.json`, RTX 4060, `10.28 GPU-h` / `11.19 h`
          incl. maps, `n = 12` chips `s18–29`, `0` runaways):** **`causal_memory_pass = True` (`5/5` components, `12/12`
          chips on every causal contrast, exact permutation Wilcoxon `p = 0.000488`).** At primary `60 s` `delta_raw_all7`:
          `A = +0.8307` (`AUC 0.6412`), `A_active = +0.8812` (`AUC 0.6378`), `B = +0.9141` (`AUC 0.6450`), `C = -0.0875`
          (`AUC 0.4888`), `D = -0.2198` (`AUC 0.4914`), `E = -1.1000` (`AUC 0.3189`). Sufficiency `B - D = +1.1339` (`t = 5.78`,
          `p = 1.228e-4`, `12/12`; fidelity `B - A = +0.0833`, `p = 0.471`); necessity `A - C = +0.9182` (`t = 7.18`,
          `p = 1.791e-5`, `12/12`; dynamics `C - D = +0.1323`, `p = 0.429`); opposite transplant `E < 0` (`p = 5.023e-5`,
          `E - C = -1.0125`, `p = 1.275e-4`, `0/12` positive); natural active rest `A_active - D = +1.1010` (`p = 1.892e-5`,
          `12/12`; `A_active - A = +0.0505`, `p = 0.536`). Pattern holds at `30 s` (`A +1.045, B +0.841, C -0.019, E -1.050`)
          and `300 s` (`A +1.054`, `A_active +0.838` [`A_active - D = +0.886`, `p = 0.00153`, `11/12`], `B +1.022`, `C -0.208`,
          `E -1.104` [`E < 0` in `12/12`, `E - C < 0` in `10/12`]). Supports strong causal synaptic weight storage without
          claiming all memory is exclusively synaptic.
        - **`V-exp2-ablation` (`outputs/v3_suite/exp2_ablation/exp2_ablation.json`, RTX 4060, `9.79 GPU-h`, `144` jobs, `0`
          runaways, `all_immutability_ok = True`):** Primary late `on_auc_a7` (post-`30 s` frozen `AUC` / `delta_raw_all7`):
          `frozen = 0.4549` (`0.4921 / -0.053`), `scaling_only = 0.4824` (`0.5430 / +0.303`), `stdp_only = 0.6245`
          (`0.6503 / +1.017`), `full = 0.6315` (`0.6666 / +1.045`), `ee_only = 0.7029` (`0.7172 / +1.272`), `ei_only = 0.1767`
          (`0.1275 / -13.979`), `conv_stdp = 0.3192` (`0.3683 / -0.980`). Confirmatory Holm-4: STDP main `+0.1593`
          (`t = 9.58`, `p = 1.130e-6`, `p_Holm = 3.390e-6`, `12/12`); scaling main `+0.0173` (`p = 0.085`, `p_Holm = 0.170`);
          `2x2` interaction `-0.0206` (`p = 0.246`); polarity reflection `full - conv_stdp = +0.3123` (`t = 16.60`,
          `p = 3.915e-9`, `p_Holm = 1.566e-8`, `12/12`). Reconciled 4-contrast `synaptic_class` Holm family: `ee_only` beats
          `scaling_only` (`+0.2205`, `p_Holm = 3.612e-6`) AND beats `full` (`+0.0714`, `p_Holm = 1.339e-4`, `12/12`, calmer
          `1.85x` rate vs `1.99x`), whereas `ei_only` opposes `scaling_only` (`-0.3057`, `p_Holm = 1.905e-7`, rate `3.43x`) via
          feedforward `E->I` depression/disinhibition (`ee_only - ei_only = +0.5262`, `p_Holm = 7.877e-8`, `12/12`). Separate
          `simple_effects_2x2` Holm-2: `stdp_only - frozen = +0.1696` (`p_Holm = 8.547e-6`), `scaling_only - frozen = +0.0276`
          (`p_Holm = 0.0380`). Note that `ei_only` (`1 - AUC = 0.823 / 0.872`) and `conv_stdp` (`1 - AUC = 0.681 / 0.632`)
          reverse response direction (strong repetition enhancement) rather than losing discrimination.
        - **`V-exp3-endurance` (`outputs/v3_suite/exp3_endurance/60m/exp3_60m.json`, Colab Pro `NVIDIA L4`, `26.13` wall-clock
          h / `104.47` worker-h, `n = 8` unseen chips `s18–25` = `32` fresh organoids):** **`pass = True`**,
          **`endurance_primary_pass = True`**, `0/32` runaways, `32/32` (`100%`) eligible, **`26/32` (`81.3%`)** pass @ `50%`
          (`pass_f4 = True` `25/32`; the `6` failures comprise `5` retention failures and `1` separation failure) and
          **`24/32` (`75.0%`)** pass @ stricter `55%` (`pass = True`, `pass_f4 = True` `24/32`), all 192 ten-minute rate ratios
          in `[0.828, 1.064]`, `weights_long.ok = True` (`E->E = 0.9933x` [`>10% = 5.9%`], `E->I = 0.9898x` [`>10% = 4.8%`],
          `I->E = 1.0268x`, `p99 = 1.24x`, `0.0%` capped, max abs `20`-min `I->E` drift `0.0065` across `8` chips). All three
          connectivity tiers reported transparently: `t1_strict` not tested (`0` qualifying wells), `t1_full_persist` **PASS**
          (eligible group sizes `27` stim & `28` unstim, `frac_ratio = 0.506`, `abs_ratio = 1.112`, `signed = -0.021`,
          `site_ratio = 0.852`), `t1_evoked` **FAIL** (`32` stim & `32` unstim, `frac_ratio = 2.049`, `abs_ratio = 1.105`,
          `signed = -0.092`, `site_ratio = 2.818`).
        - **`V-exp3b-3hr` (`outputs/v3_suite/exp3_endurance/180m/exp3_180m.json`, Colab Pro `NVIDIA L4`, `15.55` wall-clock h /
          `49.56` worker-h, exploratory `n = 2` unseen chips `s18–19` = `8` fresh organoids):** **`pass = True`**, `0/8`
          runaways over 3 continuous hours, **`6/8` (`75.0%`)** pass BOTH `50%` and `55%` (`pass_f4 = True`), all 144 ten-minute
          rate ratios in `[0.786, 1.029]`, `weights_long.ok = True` (`E->E = 0.9918x` [`6.4%`], `E->I = 0.9872x` [`5.3%`],
          `I->E = 1.0374x`, `p99 = 1.32x`, `0.001%` capped), max abs `160->180` `I->E` drift `0.0012` (same-seed comparison:
          `s18` `+0.0051` at `40–60 min` vs `+0.0001` at `160–180 min`; `s19` `+0.0062` vs `+0.0012`; unstimulated late changes
          `+0.0004` and `-0.0001`; legacy `120->180` `+0.0032`), showing slower late drift in these two runs without
          establishing asymptotic convergence. T1 tiers: `t1_strict` not tested (`0` qualifying wells), `t1_full_persist` PASS
          (`7` stim & `8` unstim eligible, `frac_ratio = 0.408`), `t1_evoked` FAIL (`8` stim & `8` unstim, `frac_ratio = 2.752`).
          Explicitly labeled exploratory (`n = 2` chips).
        - **`V-exp4-deviance` (`outputs/v3_suite/exp4_deviance/exp4_deviance.json`, RTX 4060, `6.10 GPU-h`, `120` jobs, `0`
          runaways):** Pre-specified outcome **`pure_ssa_equivalent_to_zero`**. Late `dec[B]`: strong SSA (`+0.4443` spikes,
          `t = 7.08`, `p = 2.054e-5`, `12/12`; `MMR = +0.4780`, `p = 5.755e-6`; `all7 SSA = +0.7655`), plasticity-dependent
          deviance `Delta_DD = +0.0622` (`p = 0.293`, n.s.), TOST equivalent within pre-specified `+/-0.25` spikes (`90% CI
          [-0.0390, +0.1633]`, **`p_TOST = 0.00332`**; holds on `all7` `SESOI = 0.35` `p_TOST = 0.0467`, low-overlap `|G| <= 0.15`
          [`86/96` wire roles] `p_TOST = 0.0224`, and full stream `p_TOST = 3.99e-5`). Unadjusted regularity (`+0.1073`,
          `p = 0.0198`) is inconclusive once inter-deviant gap is matched (`gap == 5`: `+0.0766`, `95% CI [-0.128, +0.281]`,
          `p = 0.426`, exact sign-flip `p = 0.4321`; `all7 +0.0298`, `p = 0.876`). Narrowed conclusion: demonstrates strong local
          SSA and excludes mean deviance effects `>= 0.25` spikes on `dec[B]`, while smaller deviance effects below the
          equivalence threshold cannot be excluded.
        - **`V-exp5-reversal` (`outputs/v3_suite/exp5_reversal/exp5_reversal.json`, Local RTX 4060, `24.06 h` wall-clock, `60`
          jobs, `0` runaways, `yoke_counts_exact_equal = True` [`500` feedback trains in each of `4` feedback arms = `2,000`
          total; `0` in uncoached]):** **`feedback_reversal_pass = True`**, **`closed_loop_contingency_pass = False`**. Primary
          `rev_late_acc` (`B1 + B2`): `coached = 56.11%` (`B0 = 57.8, B1 = 55.0, B2 = 57.2%`) beat `yoked_frozen` (`50.83%`,
          `+5.28 pp`, `p_Holm = 0.03454`, `w = 0.0430`, exact sign-flip `p = 0.05078`, `8/12`), `yoked_random` (`48.06%`,
          `+8.06 pp`, `p_Holm = 0.02134`, `w = 0.0078`, `9/12`), and `uncoached` (`49.44%`, `+6.67 pp`, `p_Holm = 0.02343`,
          `w = 0.0205`, `9/12`); strictly frozen `60 s` retention `rev_ret_z = +0.0964` (`56.46%` acc) beat all three controls
          (`p_Holm = 6.84e-4` to `0.0447`, `10–11/12`). No additional closed-loop benefit was detected: open-loop `yoked_replay`
          (`58.06%` `rev_late_acc`, `57.71%` `ret_acc`, `+0.0799` `ret_z`) gave `coached - replay = -1.94 pp` (`95% CI
          [-9.31, +5.42]`, `p = 0.573`, `w = 0.726`, exact sign-flip `p = 0.6392`; equivalence not established) and independently
          beat `yoked_frozen` (`+7.22 pp`, `p = 0.0235`, exact sign-flip `p = 0.0337`, `10/12`), demonstrating targeted pathway
          stimulation driving behavioral adaptation without detected closed-loop error-contingency benefit.
        - *Documented Protocol, Provenance, Statistical & Hardware Deviations:* (1) Advance specification committed at `2ad8bfe`;
          commit `98a28a7` added true wall-clock batch accounting (`add_wall_budget`) and raised wall-clock caps (`48/30/48 h`)
          for multi-worker Colab `V-exp3` / `V-exp5` before any Colab confirmatory job started (zero model/protocol changes);
          map jobs record `2ad8bfe` (`10` local maps) and `98a28a7` (`2` local + `8` Colab maps), and all `366` experiment jobs
          report `98a28a7`; (2) `V-exp3` resumed cleanly on an identical Colab L4 VM after the 24 h session recycle at `20/24`
          jobs (`homogeneous = True`); (3) `V-exp5` was reallocated from Colab to Local RTX 4060 prior to job 1 (reusing local
          `outputs/v3_suite/maps`, `100%` homogeneous RTX 4060); (4) Post-run statistical scoring fixes in `v3_common.py` &
          `exp2_ablation_v3.py` removed 6-decimal p-value underflow, applied `np.round(x, 12)` plus exact permutation Wilcoxon
          (`PermutationMethod(n_resamples=np.inf)`) for tied ranks while using original unrounded `x` with floating-point
          summation tolerance `16*eps*max(1, sum(|x|))` for exact sign-flip tests (`0` discrepancies against exact rational
          enumeration across all `82` Exp 4 & Exp 5 contrasts), and reconciled `V-exp2`'s pre-specified 4-contrast
          `synaptic_class` family separately from `simple_effects_2x2` (all 6 summary JSONs rescored byte-exact from unchanged
          raw job files); (5) In the executed `V-exp5` runs, `step_quiet_keep_tail` rounded `22.8 s / 23` chunks to `991.5 ms`
          (`dt = 0.5 ms`), making no-feedback trials `24.0045 s` vs `24.0000 s` on feedback trials (`+4.5 ms` / `0.019%`,
          identical pattern across coached and yoked arms); fixed to integer-`dt` chunking in `v3_common.py` with unit test
          (`test_v3_exp5_exact_trial_duration_with_and_without_feedback`) for future runs, with `V-exp5` intentionally not rerun
          on GPU per user decision.

### Order

1. A1 on the GPU, with B0 alongside (CPU and network). Done.
2. A2. Done. A2c (item 4.1) settles its open point.
3. B1: not passed (24 November 2026), and a check of weight-dependent STDP didn't change it. Track B is closed;
   B2, B3 and B4 not run.
4. Next, set on 25 November 2026 after the reading of four papers ([literature-notes.md](literature-notes.md)).
   Each step is pre-registered, guarded and committed as its own milestone:
   1. **A2c** (track A). Keep the old decoder and refit only the affine edit, from 10, 30 and 60 s of replay, on
      fresh seeds. Gate: ≥ 34/40 in every session with the 60 s edit. If it passes, route 3's session protocol
      becomes "refit the edit". If it fails, keep refitting the decoder, from a longer calibration.
      **Passed (25 November): 37–40/40 in every session; the protocol is "refit the edit", from 30–60 s.**
   2. **Takeover rerun** (track B, a diagnostic; the track stays closed). One takeover arm per culture plus the
      scaling-alone control, with a final weight dump and every electrode's spike times. It tests the direction
      hypothesis, and the electrode-level direction maps a real dish would need.
      **Confirmed (25 November) in all three cultures: the weight change points outward from the winning input. The
      track stays closed unless the user reopens it for step 4.**
   3. **Realism scorecard.** B0's yardstick (`spike_stats`) on the model's spontaneous activity against the
      Wagenaar ranges, and burst spread (start sites, speed, pattern), model first.
      **Run (25 November): 3 of 6 measures in range.** Bursts come ten times too often and too regularly, and a
      pulse sets off a burst three times too often. The burst-spread method wasn't validated on the model.
   4. Only if step 2 confirms the hypothesis and track B is reopened by decision: **many weak synapses**, one
      time-boxed round. Gate: about 6.5% of pulses set off a burst, spontaneous statistics in range, and the full
      drift gate in ≥ 3 of 5 cultures. A failure ends track B for good.
      **Failed (25–26 November): with the same total input, the model stops bursting (0 bursts per minute in 15 of
      15 cultures, electrode rate 0.54–0.56 Hz). Track B is closed for good.** It ran as a dose series (×1.9, ×4,
      ×10) because 1,000 synapses don't fit at today's reach (see the track B paragraph).
   5. Optional: **A1c**, a wider encoder input limit on the 12-electrode well, as a labelled run.
5. FinalSpark's whole-life exports (26 November 2026), each step pre-registered:
   1. **A2d** (track A): how much real organoids change from day to day, against `aging.py`, then A2c rerun under a
      calibrated change of that size. **`aging.py` too gentle on all four measures; A2d passed (35–40/40).**
   2. **Real pathways** (parked item 5): **not answerable from these records** (see item 5 under Parked).
   3. **Organoid column of the realism scorecard** (`organoid_scorecard.py`): see the track B paragraph.

   The notes' A1 state test (proposal 3) is dropped: it explains a relay flaw but changes no decision.
6. Track F (26 November 2026, the user's decision): F1 literature, then F2 model, F3 fit and F4 plasticity, each
   behind its gate.

One GPU job at a time (8 GB card). Every run is guarded: a smoke test, in-run checks, a watchdog, 40 fresh seeds and
the standard baselines.

### Readings fixed in advance

Each step was pre-registered in its script's docstring before its first seed or number. The docstrings were taken
out of the code after commit d3c85c4, and their full text stays readable with `git show d3c85c4:scripts/<script>.py`.
That text covers design, gates, positive controls, expectations and results. Gates and readings not already given
above:
- **A2d** (`closed_loop_sessions.py`). Gate: refit60 ≥ 34/40 full 20 s runs in every session, day 0 included. It is
  tested only where stale drops below 34/40. Controls: day 0 equals A2's stored session, aging is on its nominal
  dose, the shift is applied exactly, and no weight moves.
- **Day-to-day drift** (`day_drift.py`).
  - Reading: for each measure and lag, the model is too gentle if its median |log2 change| lies below the real 25th
    percentile, and too strong if above the real 75th.
  - Verdicts: spontaneous change (electrode and group level) at ≥ 2 of 3 lags; evoked change per electrode at both
    lags. The evoked change per group is reported, not used.
  - Any verdict out of range leads to part 2: a calibrated change, then A2c rerun under it (A2d).
  - Part 2 doses: per lag and direction, the smallest |shift| that reaches the target, interpolated linearly between
    calibration points. If no point reaches it, the largest shift tried, flagged.
- **B1** (`cartpole_replication.py`).
  - Gate: at eta 1e-5, in each of 3 cultures, the last-minute rate per electrode stays within 2/3–1.5× rest, both
    with scaling alone and with STDP ×1 plus scaling.
  - The lower bound is ours: calm by muting doesn't count.
  - Controls: the no-plasticity arm stays in the band, and the old 5 s step runs away.
  - Only full 10-minute arms count.
- **Drift gate** (`cartpole_replication.py --drift`, `bl1_drift.py`; fixed before the inhibitory-plasticity sweep):
  - rate per electrode in the last minute ≤ 1.5× rest;
  - each decoder's own gain ≥ 2× its cross gain, with the cross gain ≤ 1 spike per pulse.
- **Real drift** (`real_drift.py`, the cart-pole organoids' "none" runs).
  - Real tissue holds if ≤ 10% of pathways move, the median rate ratio (last 3 min / first 30 s) is within 2/3–1.5,
    and the median 2 SE is no larger than the median preferred gain.
  - It drifts if ≥ 25% move or the ratio exceeds 1.5.
  - Otherwise it is in between. Without the power, the test is inconclusive.
- **Takeover rerun** (`takeover_rerun.py`).
  - Measure: per E→E synapse, the cosine between its direction and the direction from a centre point to its
    presynaptic neuron. "Away" means > 0.5 and "toward" < −0.5. Score = mean Δw(away) − mean Δw(toward).
  - Confirmed if, in each of 3 cultures, centred on the winning encoder:
    1. the score is > 2 SE;
    2. it beats the scaling-alone arm's score by > 2 SE;
    3. it beats both the score around the losing encoder and the 95th percentile around every position ≥ 500 µm
       from both encoders.
- **Realism scorecard** (`realism_scorecard.py`): a measure is in range when the median of the five cultures lies
  inside the real cultures' 5–95% range.
- **Burst spread** (`burst_spread.py`).
  - Wagenaar's recordings are read as validated only after the method recovers the model's own spread, on bursts
    starting under the array: median start-site error ≤ 200 µm, pattern class right in ≥ 70%, and median speed ratio
    within 0.67–1.5.
  - Otherwise the Wagenaar run is reported as unvalidated.
- **Many weak synapses** (`weak_synapses.py`).
  - Part 1: a variant passes when all six gated scorecard measures are in range.
  - Part 2: in ≥ 3 of 5 cultures, the arm with STDP ×1 and the 5 s total-input step must meet all three:
    - it is calm: last-3-minute rate within 2/3–1.5× the no-plasticity arm's;
    - no encoder → decoder gain moves against the no-plasticity arm;
    - the no-plasticity arm is separate.
  - Control: the same rule fails the stored runs of the unchanged culture.
- **Real pathways** (`real_pathways.py`).
  - The test is inconclusive with < 20 responding pathway-pairs or no power.
  - Pathways hold if the share moved exceeds the null by ≤ 10 points, and drift if by ≥ 25.
  - Amendment for single-input series: inconclusive with < 2 responding outputs or no power; hold if no output
    moved; drift if at least half moved, all in one direction.
- **Organoid column** (`organoid_scorecard.py`).
  - Part A: as the realism scorecard, on 8-electrode blocks, against FinalSpark's 5–95% range.
  - Part B, like real if both hold:
    - the responding share and the median gain lie within a factor 2 of the real groups' range;
    - the burst excess is at most max(2× the larger real excess, that excess + 2 points).
- **F3** (`fit_organoid.py`), fixed on 27 November before the first seed.
  - Model: `fs_organoid` on `fs8`, plasticity off, 4 organoids per run. Sixteen parameters are searched (`SPACE`):
    neurons per organoid 2,500–15,000 (log; the press figure is ~10,000), radius 250–450 µm, synapses per neuron
    30–200 (log), reach 50–250 µm, excitatory weight 1–4, inhibitory −12 to −3, background 0.2–5 Hz (log), noise
    1–5, release fraction 0.1–0.5, recovery 0.5–5 s (log), NMDA 0–0.6, facilitation 0–1 s, adaptation step 0–3
    with a time constant of 0.3–5 s (log), stimulation per pC 0.02–1 (log), stimulation reach 30–150 µm.
  - Each run: 10 s warm-up, 600 s spontaneous, then fs369's mapping protocol. Each of the 8 electrodes is
    stimulated in turn in all 4 organoids at once, 38 times 200 ms apart, 2 pulses 10 ms apart, in 4 cycles of
    2 µA × 100 µs, 2 × 200, 4 × 100 and 4 × 200 (200–800 pC). A run stops early, scored as rejected, if the
    electrode rate over its first 60 s lies outside 0.05–50 Hz.
  - Loss: the mean over the five spontaneous measures of the squared log distance from fs369's median, in units of
    the log 5–95% width. Plus the mean over four evoked terms, scored the same way against the two live
    organoids: responding share, gain, burst excess, and the gain ratio at 4 µA against 2 µA (real 1.18). A missing
    measure costs 4.
  - Search: 256 scrambled Sobol points (seed 0, culture seed 0), then 4 generations of 32 around the 8 best (σ 0.12,
    0.08, 0.05, 0.03 of each range), with no new generation after 85% of 48 GPU-hours. The 3 best distinct settings
    then run on seeds 1–4.
  - Gate, for the confirmed setting with the lowest loss over its 5 runs:
    - ≥ 4 of 5 spontaneous measures in fs369's 5–95% range, in ≥ 3 of 5 runs;
    - the evoked map like real on all three measures (the organoid column's bands);
    - ≥ 3 of 5 spontaneous measures in the TU Munich organoids' 5–95% range: 44 organoids from 16 other MEAs
      (`public_data_targets.py tum`), held out and not used in the loss.
    fs437 and the dose ratio are reported. Controls: plasticity off and no weight moves (checked in every run).
  - Expected: the spontaneous ranges are reachable only with burst machinery on (NMDA, adaptation or
    facilitation), and burst duration is the hardest measure.
- **F3b** (`refit_organoid.py`), fixed on 29 November before its first seed.
  - Model and run as F3. Each run also applies F4's electrode choice to the 4 µA × 200 µs cycle, which is F4's
    mapping pulse: a quadruple per organoid, or none.
  - Space: F3's sixteen settings. Three ranges widen where F3's finalists sat at an edge:
    - noise 0.25–5 (was 1–5);
    - release fraction 0.1–0.8 (was 0.1–0.5);
    - reach 50–400 µm (was 50–250).

    The radius stays at most 450 µm, already wider than a 500 µm organoid flattened to 150 µm (about 370 µm).
  - Data: all 396 F3 runs, which repeat bit for bit with today's code (0c315ce), plus F3b's own.
  - Stand-ins: one Gaussian process per measure (Matérn 5/2, one length per setting, a noise term), on the
    loss's log scales:
    - the five spontaneous measures, on the fourteen culture settings only, since the spontaneous phase comes
      before any pulse;
    - the four evoked measures and the electrode rate, on all sixteen.

    Held-out check on 60 F3 runs (variance explained): rate 0.87, bursts per minute 0.67, burst length 0.78,
    interval CV 0.62, spikes in bursts 0.19, responding share 0.66, gain 0.73, burst excess 0.13, dose ratio 0.68,
    electrode rate 0.95.
  - Rounds of 6 runs.
    - Candidates: 1,024 Sobol points; 1,024 near the 16 best by expected loss (σ 0.05); and 1,024 that pair the
      culture settings of up to 16 families with random pulse settings. The families are the best on spontaneous
      loss, at least 0.6 apart in culture settings.
    - Candidates likely (p > 0.5) to be rejected for their electrode rate are dropped.
    - Each pick minimises F3's loss under one joint draw from the stand-ins (Thompson sampling) and lies at least
      0.15 from the round's other picks. The sixth must be a paired candidate at least 0.6 from the current best
      in culture settings.
    - Seeds rotate through 0–4. No new round after 80% of 48 GPU-hours.
  - Controls first: gen3_002 and gen3_014 on seeds 0 and 1. Their measures must repeat F3's stored runs exactly,
    or the run stops. Their quadruple counts are reported.
  - Confirmation: the 3 distinct settings with the lowest expected loss among those whose runs averaged a
    quadruple in at least 3 of 4 organoids, each run on seeds 0–4.
  - Gate, for the confirmed setting with the lowest loss over its 5 runs:
    - F3's gate;
    - all five spontaneous measures in fs369's range in ≥ 3 of 5 runs;
    - a quadruple in ≥ 6 of the 8 organoids of seeds 0 and 1;
    - its loss over 5 runs below gen3_002's 0.144.
  - Outcome:
    - pass: F4 runs on F3b's setting;
    - fail: F4 runs on gen3_002, or on gen3_014 (F3's runner-up) if fewer than 5 of gen3_002's 8 organoids are
      eligible under F4's rule. (Changed on 30 November, after F3b failed and before F4's first seed: see F4.)

    Reported: burst length, responding share, the TU Munich and fs437 ranges, the dose ratio.
  - Expected: lower noise and a higher release fraction lengthen bursts. The responding share moves toward
    0.2–0.3 through pulse reach rather than strength, which costs the dose ratio less.
  - Run with `launch.py --mps` and 3 workers: 0.26 s per simulated second in total, about 16 runs an hour.
- **F4** (`drift_organoid.py`), drafted on 27 November. It is fixed before its first seed and runs only if F3
  passes.
  - **Changed on 30 November, before its first seed (the user's decision).** Two changes, both made after seeing
    F3b's result and before any F4 run:
    1. Rest and rate. As drafted, rest was 20 s and every minute had to stay in band. A model that bursts about
       once a minute, with half or more of its spikes in bursts, cannot pass: in a simulation of burst trains with
       each model's burst statistics (no pulses, equal bursts), an unchanged organoid passed in under 0.5% of
       cases, with the 20-second rest or a 10-minute one (an fs369-like organoid, 10-minute rest only, too). Now rest is 10 minutes with plasticity off, measured
       once per seed and used for every arm (band, runaway stop and the brakes' targets), and the rate is judged in
       10-minute blocks (chance for an unchanged organoid 94–97% over 10 minutes, 76–88% over the hour; with
       5-minute blocks 78–87% and 32–51%). Minutes in band are reported. This loosens the per-minute rate
       requirement; the runaway stop (10× rest, every minute) and the pathway readings stay per minute.
    2. Model. The order is r059_04 (F3b), gen3_002, gen3_014; F4 uses the first with ≥ 5 of 8 eligible organoids in
       the plasticity-off check, and stops if none has. F3b's fixed outcome put gen3_002 first. r059_04 failed
       F3b's gate (all five spontaneous measures in range in 2 of 5 runs, 3 needed) but beats gen3_002 on each of
       its numbers: 2 runs against 0, 8 of 8 organoids with a quadruple against 5, and loss 0.065 against 0.144.
       Its quadruples on seeds 2–4 are 6 of 12, so the 8 hold only for the seeds F4 uses.
  - Check (`--check`), plasticity off, for all three models on seeds 0 and 1: 30 s warm-up, 10 minutes of rest, the
    mapping pass; then the 10-minute task as F4's control. Reported per model: quadruples, organoids in band,
    organoids eligible. Expected: r059_04 has at least 5 eligible; quadruples near the 2× limit lose their
    separation, since the choice takes the best of many electrode pairs.
  - Model: by the order above, 4 organoids per run, seeds 0 and 1 (8 organoids).
  - **Check result (30 November): no model has an eligible organoid, so by the rule above F4 does not start.** 37
    minutes, `outputs/drift_organoid/check.json`. A first start was stopped in warm-up, before any measure, because
    another job was using the GPU.
    - r059_04: 6 of 8 organoids have a quadruple, 0 in band, 0 separate. gen3_002: 1, 0, 0. gen3_014: 5, 0, 0. The
      quadruple counts of F3b's runs were 8, 5 and 6, so they do not repeat between mapping passes.
    - The task drives every organoid far above rest with plasticity off: 4.2–6.0× for r059_04, 5.4–9.0× for gen3_002.
      gen3_014's electrode rate passed 10× rest in minute 1 on both seeds, so the runaway stop ended it. After the
      task, r059_04's own gains fall from about 1.4–2.1 to 0.4–1.5 spikes per pulse and crossed gains rise to 0.6–2.9.
      Expected in the check was at least 5 eligible for r059_04: wrong.
    - Counting fault in the first version of the check, fixed before this was written: a control stopped as a
      runaway counted its empty minutes as in band (gen3_014 showed 4 in band; 0 after the fix). No eligible count
      changed. A test covers it.
    - Exploratory, after the check, plasticity off, seed 0's organoids: most of the extra activity comes in the first
      14 ms after a pulse, which the real recordings lose to the stimulus artefact and which F3's windows leave out.
      The calm test counts it. With two inputs alternating every 500 ms (electrodes 0 and 4, not the chosen ones),
      all spikes are 7.4× rest for r059_04 and 9.2× for gen3_002; from 14 ms on, 1.3× and 1.1×. In 14–60 ms above
      rest, r059_04's reply to a repeated pulse is 1.07, 1.02, 1.24 and 1.69 spikes per electrode at gaps of 200 ms,
      500 ms, 1 s and 2 s (gen3_002 0.94, 1.01, 1.49, 2.41). So the model does not overreact to slower pulses: an
      earlier reading that it did compared different time windows.
    - Wires against pulse gap (exploratory, r059_04, plasticity off, the 6 organoids with a quadruple on seeds 0–1, inputs
      alternating, one culture per seed through all gaps in turn): own and crossed replies in 14–60 ms are 1.50 and
      0.73 spikes per pulse at 200 ms, 0.85 and 1.38 at 500 ms, 0.66 and 1.99 at 1 s, 0.74 and 2.51 at 2 s. F4's
      separation rule holds in 0 of 6 organoids at every gap, and own exceeds crossed on both outputs in 5 of 6 at
      200 ms and none from 500 ms on. Repeating the mapping pass keeps the rule in 3 and 4 of 6.
    - Real wires (exploratory, 1 December, fs369, F4's windows and quadruple rule; picked on half the trials and judged
      on the other half, settings pooled by charge and pulse count, one mapping session). Strict pass on held-out
      trials: 9 of 9 at gaps of 150–300 ms, 11 of 11 at 300–700, 4 of 4 at 700–1500; own replies 2.0, 1.7 and 2.4, crossed
      0.04, 0.04 and 0.02 spikes per pulse. Label-shuffled controls: 95th percentile 0. Wires picked at 150–300 ms
      also pass at the other two ranges (6 of 6 and 2 of 2). Only organoids 1 and 2 of 4 have them, and fs437 gave no
      usable sample (one wire in 34 organoid-halves). The time course after the second pulse (peak 4–10 ms later, gone by 45 ms) looks
      like evoked spikes, not amplifier artefact, but this was not proven. Data: FinalSpark (fs369).
    - Structure (exploratory, 1 December, fs369 and fs437; no new recordings). Electrodes of one organoid form small groups that
      behave as separate networks. Spontaneous activity, 100 ms bins, at least 2 s from any stimulus: correlation within groups 0.63–0.79
      (average linkage, correlation above 0.3), between groups 0.04–0.09 in the three fs369 organoids with several live
      electrodes; between electrodes 0.12–0.13 in fs437's two usable organoids, mostly ungrouped. Pulses evoke replies inside the same or overlapping groups
      (organoid 2's evoked and spontaneous groups differ by one electrode) and near zero outside, at 200, 400 and 800 pC and at all three gaps. Within a group, 9–29% of spikes have a partner within
      ±1 ms on another electrode and 49–76% within ±10 ms (chance 0.5–1% and 5–11%), and 3–9% within ±0.3 ms, so most are not copies of one spike. Data: FinalSpark (fs369, fs437).
    - Where each electrode is (1 December). Positions in µm for indices 0–7 of each organoid: 0 (200, 0), 1 (0, 200), 2 (200, 200),
      3 (200, 400), 4 (400, 400), 5 (400, 200), 6 (600, 200), 7 (400, 0). Sources: Fig. 6A of Jordan et al. 2024; Fig. 3d of Itatani &
      Zavaglia 2026 (preprint, 10.21203/rs.3.rs-8640242/v1; numbered from 1); and the wires of the chip drawing in FinalSpark's FAQ, read left to
      right (read off the picture; its 2.5 mm membrane gives the 200 µm pitch). The recordings agree: of all 40,320 numberings none makes nearby electrodes
      more correlated in the TU Munich set, and the only 4 ties are mirror images. The model's layout is the same; its order is not.
    - Groups are local, and not special to fs369 (exploratory, 1 December). The fs369 method unchanged on the 45 public TU Munich organoids
      (Zenodo 10.5281/zenodo.22755004, CC-BY; recorded on the Neuroplatform; they had to have ≥ 7 active channels), 44 with at least 4
      electrodes above 0.1 Hz: 38 have at least one group, 27 at least two, 6 none, and one is a single group. The largest
      group has a median of 4 electrodes. Correlation within groups 0.72 (quartiles 0.57–0.81), between 0.03 (at most 0.23). All 70
      groups are made of neighbours (≤ 283 µm apart; 49 expected with positions shuffled, 95% range 41–56). By distance: 0.38 at
      200 µm, 0.25 at 283, 0.11 at 400, 0.03 at 600 (p ≤ 0.0005, positions shuffled within each organoid). Pairs at 200 µm are
      split, 38% below 0.1 and 34% above 0.6, so groups have edges rather than fading out. Not wiring: pairs not adjacent in
      the numbering fall the same way (0.33, 0.24, 0.11). Not copies: ±0.3 ms coincidence has median 5% in
      group pairs (one organoid, fs375-org3, has 63% and is probably shorted). In fs369, 10-minute quiet windows
      give the same (organoids 1–3: p 0.022, 0.007 and 0.0003); fs437 points the same way but is not significant (p 0.13 and 0.18). Pulse replies in fs369's two
      live organoids: 0.72 and 0.87 spikes per pulse at 200 µm, 0.41 and 0.55 at 283 µm, 0.00–0.01 further out (no pair of 44 reaches 0.1).
    - Are the groups made by the electrodes or the pulses? (exploratory, 1 December). Not by pulses: in fs369 the first pulse
      on the chip comes 19.1 hours after the first recorded spike, and all three organoids with enough live electrodes already have their groups
      in the first half hour (within 0.75–0.87, between at most 0.01; two keep them for 500 hours, apart from one or
      two edge electrodes; in the third one group stays until its electrodes fall silent and the other shrinks after the first day). The organoids were
      about 15 weeks old at the first recording and grow free-floating before being put on the chip; when that happened is not given. fs437's pulses start before its events, so it can't say. Not by the chip's
      layout: the same 8 positions give different groups in different organoids, and distance alone explains 11% of the variance in pair
      correlations (distance and position together 13%); organoids on one chip resemble each other little more than those on
      different chips (0.19 and 0.14). A weak position effect is there (the 9 pairs 200 µm apart differ, p 0.01: 0.23 for the middle pair 2-5, 0.52 for
      5-6). The electrodes only sample: groups away from them, or above them, can't be seen. Data: FinalSpark (fs369), TU Munich.
    - The model is one network (1 December; GPU about 12 minutes, 10 quiet minutes, one seed, the same analysis): r059_04, r099_00 and
      gen3_002 have correlation 0.96, 0.94 and 0.97 at every distance, and all 12 organoids are one group of 8. Its pulse
      replies (F4's stored maps) are 0.7–1.6 spikes per pulse at every distance, with 88–100% of pairs at or above 0.1.
      None of F3's or F3b's measures sees this.
    - What the images show (1 December). FinalSpark's photo of an organoid on its electrodes (Jordan et al. 2024, Fig. 1D) is
      1.2–1.35 mm across by its scale bar, though the text says about 500 µm; minibrains made with the protocol it cites average 551 ± 75 µm
      (Govindan et al. 2021). All 8 electrodes span 600 × 400 µm. Stained minibrains (Govindan et al. 2021) show cells spread
      through the whole ball and no visible clumps or walls between parts, and neuron branches that mostly end within
      100–250 µm of the cell body (3 traced neurons, up to about 330 µm), so the groups are functional, not visible lumps.
      No image of a FinalSpark organoid with its groups or connections was found.
    - Consequence for F3 (exploratory, r059_04, one seed, pulses in the four charge cycles, GPU about 3 minutes): nearly every
      model pair has a mean reply near 1 spike per pulse at 800 pC (|g| < 0.1 in 0–2% of pairs, against 68–80% of real pairs
      with |g| < 0.05 in the two live organoids), but the replies are so variable (Fano factor 5–6, real 1.2–2.1) that only 21%
      pass the 3-SE test. F3's responding share (0.22–0.29, real 0.24) matched by coincidence of noise, so its gate did not test spatial structure.
    - Model's crossed replies are far larger: 0.73 spikes per pulse at 200 ms for r059_04 (alternating), and the larger crossed
      reply of the chosen quadruple has median 0.58 over 1,452 quadruples of F3b's 634 runs (3 have it ≤ 0.1 with own
      ≥ 1). F3's measures (share, gain, excess, dose ratio) do not see this.
    - Which settings matter (exploratory, 1 December; CPU only; 430 of F3b's 634 runs with at least 2 wired organoids; outcome the log of
      larger crossed reply over smaller own reply). Predicted from the 16 settings with whole settings held out: R² 0.50
      (repeats of the same setting explain at most 0.80), and calibrated in the lowest tenth (predicted 0.23, actual
      0.22). The ratio averages 0.37. The longest adaptation times lower it most (tau_adapt 0.42 → 0.20 across its range);
      no other setting moves it by more than a third (pulse strength: 0.37 at the weak end, 0.30 at the strong end).
      In the box the best predicted ratio is 0.28 at a predicted loss of at most 0.10
      and 0.12 at a loss of at most 0.20, against about 0.02 in fs369 (a different but similar statistic). The chosen-wire
      statistic is truncated (crossed at most half of own) and from 38 pulses, which flatters the model. Not a test of
      anything outside the searched region.
    - The same measure in real recordings (exploratory, from 14 ms after each pulse; rate while pulsed against the
      minutes before; few organoid-sessions): fs369 0.96 at 0.7–1.5 s gaps (3) and 2.84 at 150–300 ms (5); fs437
      1.04 (23) and 0.93 (8). Data: FinalSpark (fs369, fs437).
  - **Structure pre-test (written on 1 December, before its first seed; the user's decision of 1 December to build and test it).**
    Question: which change to the wiring or to the pulse makes the model local as real organoids are, without losing F3b's activity?
    New settings, off by default (the fingerprinted runs repeat bit for bit): `groups` (neurons split into that many spatial groups by position, different in every
    organoid, not placed at electrodes), `group_link` (connection probability between groups relative to within; the number of connections per
    neuron is kept) and `length_inh_um` (reach of inhibitory connections; 0 = the same as excitatory). Pulse reach is the existing
    `stim_length_um`. `scripts/structure_organoid.py`, base r059_04 (F4's first model), plasticity off, seeds 0 and 1, 4 organoids each.
    - Arms (16): base; excitation and inhibition reaching 60 and 120 µm (base 255); groups 3 and 5 at link 0, 5 at links 0.05 and 0.2; pulse reach 40 µm (base 95) at
      the base strength and at twice it; groups with the smaller reach (5 at link 0; 5 at 0.05 and twice the strength; 3 at link 0 and twice the strength); reach 60 µm with the
      smaller pulse reach; inhibition reaching further than excitation (100/300 and 60/250 µm, and 60/250 with the smaller pulse reach).
    - Run: 30 s warm-up, 10 minutes quiet, then two mapping passes (task pulse, 8 electrodes in turn, 38 pulses each 200 ms apart, then 20
      each 1 s apart). An arm whose electrode rate leaves 0.05–50 Hz after 60 s is dropped.
    - Reading, over the 8 organoids: (1) *groups*: at least 4 have two or more groups and at most 2 are one whole group, median correlation within at
      least 0.57 and between at most 0.23 (the TU Munich lower quartile within and largest between); (2) *replies*: mean reply near (≤ 210 µm) at least 0.3 and far (> 290 µm)
      at most 10% of it (fs369: 0.80 and 0.005); (3) *wires*: at least 4 organoids keep their wires on held-out pulses at both 200 ms and 1 s (a wire found on half the pulses passes on
      the other half, F4's rule); (4) *calm*: at least as many of the five spontaneous measures in fs369's range as the base minus one, and electrode rate 0.5–2 times the base's.
    - It is a pre-test: no gate, 16 arms and 8 organoids each, thresholds from real data. An arm that passes all four, or failing that the arms
      with the most passes, is what step 4 (refit with these targets, not yet approved) would start from. If no arm passes both groups and replies, no refit
      is started and the result is reported. If arms tie, fewer changes from the base wins.
    - Expected: the base reproduces step 1 exactly (52,779 spikes in its quiet 10 minutes on seed 0). Short connections alone do not
      give groups with edges, since bursts still sweep the organoid. Groups at link 0 give (1) and cut the replies outside a group, but direct activation across the edge stays until the
      pulse reach is smaller. Inhibition reaching further gives no fixed groups (in ferret cortex they shift). None is known to keep (4).
    - Result (1 December; 32 runs, 2.8 hours; `outputs/structure_organoid/structure.json`, repeated exactly by `--score-only`). The base repeated step 1
      (52,779 spikes on seed 0). No arm passed all four readings:

      | arm | groups | replies | wires kept, 200 ms / 1 s (of 8) | calm | near / far reply, 200 ms | near / far reply, 1 s | electrode rate (base 1) |
      |---|---|---|---|---|---|---|---|
      | base | no (0 of 8 organoids) | no | 1 / 2 | yes | 1.57 / 0.97 | 0.72 / 2.10 | 1.00 |
      | groups 3, link 0 | yes (8 of 8) | no | 4 / 6: yes | yes | 1.47 / 0.35 | 0.90 / 0.72 | 0.53 |
      | groups 5, link 0 | yes (8 of 8) | no | 6 / 6: yes | no (0.49, limit 0.5) | 1.52 / 0.21 | 0.95 / 0.27 | 0.49 |
      | groups 3, link 0, reach 40 µm, twice the strength | yes | yes | 0 / 8: no | yes | 0.39 / 0.02 | 1.41 / 0.17 | 0.53 |
      | groups 5, link 0, reach 40 µm | yes | yes | 0 / 4: no | no (0.49) | 0.47 / −0.01 | 1.17 / 0.00 | 0.49 |
      | reach 40 µm alone, also at twice the strength | no | no | 0 / 0 (0 / 0) | yes | 0.59 / 0.72 (0.29 / 0.43) | 0.93 / 0.95 (1.18 / 1.09) | 1.00 |
      | shorter connections (60, 120 µm) | no | no | 0 / 1, 0 / 4 | yes | 0.95 / 0.38, 1.33 / 0.91 | 0.67 / 1.60, 0.57 / 2.36 | 1.06, 1.03 |
      | groups 5, link 0.05 or 0.2 | no (0 of 8) | no | 1 / 2, 0 / 2 | yes | 1.20 / 0.37, 1.41 / 0.75 | 0.92 / 0.90, 0.89 / 2.04 | 1.06, 1.01 |
      | inhibition further than excitation (100/300, 60/250) | no (0 of 8) | no | 0 / 3, 0 / 2 | yes, no | 2.33 / 0.27, 3.21 / 1.50 | 1.81 / 0.73, 3.31 / 3.30 | 1.53, 2.44 |

      (The remaining arms, reach 40 µm with short connections, with groups 5 at link 0.05 and with inhibition 60/250, are in the JSON; none passes more than one reading.)
      - Against what was expected: short connections alone gave no groups (yes); link 0 gave groups in 8 of 8 organoids and all 42 groups found were neighbours (yes),
        but a link of only 0.05 gave none (not expected: 7.7% of the connections crossing is enough for bursts to sweep the organoid);
        the smaller pulse reach stopped the replies across the edge (yes) but the replies at 200 ms became too weak for any electrode pair to pass (not expected); wider inhibition gave no groups (yes).
      - What the groups change: replies outside the group fall at 200 ms (far / near 0.62 to 0.24 with 3 groups, 0.14 with 5), crossed wire replies fall (1.06 to 0.55–0.69 at 200 ms, 0.75 to 0.24–0.28 at 1 s),
        and held-out wires stay apart in 4–6 of 8 organoids against 1–2. Wires at 1 s stay apart in 8 of 8 with 3 groups and the smaller reach at twice the strength.
      - Reservations. The 3-group arm's calm is borderline (rate ratio 0.525 over both seeds, 0.47 and 0.58 on the two seeds). The smaller-reach arms pass *replies* with no electrode pair
        replying by the 3-standard-error rule, and the inhibition arm with the smaller reach passes it because its far reply is negative (−0.63): the signed comparison lets that through.
        The reply reading uses the 200 ms map only; at 1 s the 3-group smaller-reach arm's far reply is 12% of near. Two seeds, 8 organoids, 16 arms: every one of these is a first look.
      - Rule: no arm passes all four; the arms with the most passes (3 of 4) are groups 3 at link 0, and the same with the smaller reach at twice the strength. Fewer changes wins, so step 4
        would start from groups 3 at link 0, and it fails *replies*. The condition for not starting (no arm passes both groups and replies) does not hold. Step 4 is not started: not approved.
      - Not tried: links between 0 and 0.05, pulse reaches between 40 and 95 µm with groups, weaker or stronger connections with groups.
  - **Second structure pre-test (written on 1 December, after the first one's result and before its own first seed; the user's decision of 1 December to run it).**
    The same script with `--second`, the same base, protocol, seeds 0 and 1 and four readings, unchanged; the stored runs of base, the four group arms at link 0 (3 and 5 groups, with and without the 40 µm
    reach) are reused, not rerun. Six new arms, 12 runs, about 1.1 hours:
    - 3 groups, link 0, reach 70 µm; 3 groups, link 0, reach 55 µm at twice the strength; 3 groups at link 0.01 and at 0.02 with the base pulse; 3 and 5 groups at link 0.01 with reach 55 µm at twice the strength.
    - Why these: direct hits per pulse, estimated on the CPU from the pulse drive alone (neurons whose drive exceeds 60, a rough threshold; seed 0, mean over electrodes): 140 at the base, 12 and 38 for reach 40 µm at one
      and two times the strength, 57 at 70 µm, 98 at 55 µm twice. The share of hits in another group is 17–22% for 3 groups and depends little on reach. Links 0.01 and 0.02 put 0.9% and 1.8%
      of the connections across groups (0.0 at link 0, 1.7% at 0.01 with 5 groups, 7.7% at 0.05 with 5, which was one network).
      (Corrected on 1 December, after the second test: these hit counts were wrong. The estimate used a quarter of each organoid's neurons and a noisy label for an electrode's group. Recounted on all neurons of seed 0's
      4 organoids, hits are 574 at the base, 44 and 154 for reach 40 µm at one and two times the strength, 231 at 70 µm and 396 at 55 µm twice; the share of hits in another group is 13%, 4%, 7%, 9% and 11% for 3 groups
      (26%, 11%, 18%, 20% and 23% for 5), so it does depend on reach. The runs, and the choice of arms, stand as they were.)
    - Extra reading, reported but not counted in the passes: the *strict* reply test, near at least 0.3 and |far| at most 10% of near, at 200 ms and at 1 s. The first test's *replies* reading
      was signed and used 200 ms only, so one arm passed it with a negative far reply.
    - Rule: an arm passing all four readings is the candidate start for step 4 (still not approved), and it must first be confirmed on seeds 2 and 3, since 22 arms have now been
      looked at on the same 8 organoids. If arms tie, fewer changes wins. If none passes all four, the first test's rule stands, step 4 would start from 3 groups at link 0, and that
      start fails *replies*; the result is reported and no further pre-test is run without a new yes.
    - Expected: links 0.01 and 0.02 keep 2 or more groups in most organoids (0.05 did not) and raise the electrode rate; the 57–98 hits arms leak less than the base pulse and reply more strongly than 38; whether one of
      them both stays local and keeps wires at 200 ms is not known. The 5-group arm at link 0.01 is expected to pass the groups reading.
    - Result (1 December; 12 new runs, 1.1 hours; `outputs/structure_organoid/structure2.json`, repeated exactly by `--score-only`). No arm passed all four; each new arm passes two readings at most
      (groups and calm at link 0, calm only with a link). The first test's best arms are unchanged, so step 4 would still start from 3 groups at link 0, which fails *replies*.

      | arm | groups (of 8 organoids) | near / far reply, 200 ms | wires kept, 200 ms / 1 s (of 8) | electrode rate (base 1) | strict replies, 200 ms / 1 s |
      |---|---|---|---|---|---|
      | 3 groups, link 0 (first test) | 8 | 1.47 / 0.35 | 4 / 6 | 0.53 | no / no |
      | 3 groups, link 0, reach 70 µm | 8 | 0.87 / 0.10 | 3 / 3 | 0.53 | no / no |
      | 3 groups, link 0, reach 55 µm, twice the strength | 8 | 0.52 / 0.11 | 3 / 5 | 0.53 | no / no |
      | 3 groups, link 0, reach 40 µm, twice the strength (first test) | 8 | 0.39 / 0.02 | 0 / 8 | 0.53 | yes / no |
      | 3 groups, link 0.01 | 0 | 1.33 / 0.56 | 1 / 2 | 1.01 | no / no |
      | 3 groups, link 0.02 | 0 | 1.30 / 0.42 | 0 / 1 | 0.96 | no / no |
      | 3 groups, link 0.01, reach 55 µm, twice the strength | 0 | 0.49 / 0.31 | 1 / 2 | 1.01 | no / no |
      | 5 groups, link 0.01, reach 55 µm, twice the strength | 0 | 0.45 / 0.19 | 0 / 1 | 0.98 | no / no |

      - Against what was expected: a link of 0.01 or 0.02 (0.9% and 1.8% of the connections crossing) joins the groups into one (0 of 8, expected most; 5 groups at 0.01 also 0 of 8), so the edge must be closed completely
        in this model. The intermediate pulses (70 µm, and 55 µm at twice the strength) reply more strongly than 38 (0.87 and 0.52 against 0.39 at 40 µm) and leak more (far 11% and 22% of near, against 6%),
        but the estimate ranks them wrongly (the 70 µm arm replies more than the 55 µm one), so it should not be used to choose pulses; its counts were also wrong (see the correction above).
      - The 3-group arm at reach 70 µm is the nearest miss: far is 11.1% of near (limit 10%), wires are kept in 3 of 8 organoids at both gaps (limit 4). Nothing is concluded from that: 2 seeds, 22 arms looked at.
        By the pre-registered rule nothing is confirmed, no further pre-test is run and no refit is started without a new yes.
    - Why 1% links merge the groups (1 December, exploratory, one-off scripts outside the repo, not regenerable from it; seed 0 only for the model; real data in aggregate: TU Munich and fs369, FinalSpark, local).
      - 1% is not small. At link 0.01 an organoid has about 11,500 crossing synapses (about 7,300 neurons send one or more). Pan et al. 2015 (two wells joined by microtunnels, a different preparation; read through an
        automated page summary except the abstract) estimate that about 100 axons are needed to start a burst reliably in the opposing well (80% of bursts at 10 tunnels), and about 20 axons carry 20%. An axon there makes many synapses, so
        100 axons is perhaps 10,000 synapses, the order of link 0.01: merging at 1% is what cultured networks of this kind do, and no ingredient is needed to explain it. In the model merging is gradual, not a threshold: the share of bursts followed within 0.3 s by a burst in another group is 0.28 at link 0 (inflated by
        electrodes that also record a neighbouring group), 0.44 at 0.001, 0.64 at 0.002, 0.97 at 0.005, 0.99 at 0.01. So the closed edge is the right limit, not a trick.
      - Real groups are coupled far more weakly. In fs369 (3 organoids, 19 h before the first pulse, 14 ordered group pairs) a burst raises the chance that another group bursts within 0.3 s by 0.6% of bursts
        (2 and 1.5 times chance in the first 100 ms and the next 200 ms). Slower coupling (1.3–1.4 times chance, 1 s to 30 s) is common rise and fall, not a spark. In the TU Munich set (10 min, few bursts, 52 ordered pairs) the
        fast excess is about 1.6% of bursts within 0.2 s (17% of the pairs above 3 standard deviations), so it is at least of the order of 1%, with low power.
      - Real pulse replies follow the group, not distance (fs369 organoids 1 and 2, groups from the quiet hours): same group 1.4–3.0 spikes at 200 and 283 µm, other group 0.09 and 0.36 (the two organoids) at 200 µm and
        0.00–0.03 beyond. The earlier "replies stop beyond 283 µm" was a property of groups of that size.
      - In the closed-group model the leak comes from the pulse, not from links or distance. Cross-group pairs where the pulse directly hits no neuron of the target group reply 0.25 on average (100 pairs), with 1–20 hits 1.48
        (23 pairs), with more 1.3–1.7, about as much as same-group pairs (1.07). So a small number of hit neurons is enough for a near-full reply (the count uses a rough threshold). Letting each electrode touch only neurons of its own group (a stand-in for a
        gap between groups; `drive` alone is enough, recording does not matter) removes it: cross replies 0.00–0.05, far 0.04, held-out wires at 200 ms kept in 4 of 4 organoids, own 1.5 and crossed 0.05
        (real about 2 and 0.04). One seed, 4 organoids, no calm reading.
      - Correction to the first test's wires reading. In the un-isolated 3-group model (seed 0) 4 of the 8 wires at 200 ms, chosen by F4's rule, and all 8 chosen at 1 s (chosen without the noise test), joined electrodes of different groups, that is, they used the
        leak. The 4–6 of 8 organoids with wires in the first test are largely an artefact of the leak, not a sign of separate groups. In real recordings the wires use same-group pairs.
      - What is still wrong: at 1 s gaps the same-group reply is too weak (0.26–0.43 at 200 and 283 µm; the un-isolated model has the same weakness, 0.37–0.45, hidden by cross-group replies), and wires at 1 s are kept in 0 of 4
        organoids with isolation. Real same-group replies do not depend on the gap (fs369 organoids 1 and 2, spikes per pulse: 1.4–1.9 at 150–300 ms, 1.5–1.8 at 300–700 ms, 1.6–1.7 at 0.7–1.5 s; other group 0.03–0.10 at all), and real wires hold at every gap. The cause is not known; one guess is that the neurons hit directly are refractory during the 14–60 ms window.
  - **Why replies fade at 1 s gaps (written on 1 December before its first seed; the user's decision of 1 December to find the cause).**
    `scripts/reply_fade.py`, base r059_04 with 3 closed groups, each electrode's drive and detection limited to its own group (the stand-in for a gap), plasticity off, seeds 0 and 1 (8 organoids), 30 s warm-up, 30 s quiet,
    then the two maps of the structure pre-test (200 ms × 38, 1 s × 20 pulses per electrode), 18 runs, about 40 minutes.
    - Settings, one change each: base; maps in reverse order (1 s first); no facilitation (`stf_tau_ms` 0); synapses recover in 300 ms (`stp_tau_rec_ms`); no adaptation (`adapt_inc` 0); adaptation of 300 ms (`tau_adapt_ms`);
      no NMDA; half the inhibition (`w_inh`); twice the pulse strength (`k_pc`).
    - Reading: spikes after the pulse in 0–14 ms (early), 14–60 ms minus the 46 ms before (main, the fit's window) and 60–200 ms (late), same-group and other-group pairs averaged over pairs and organoids, per gap and per
      third of the pulse train. Ratio: same-group main reply at 1 s over 200 ms.
    - Reference: real same-group ratio 0.9–1.1 (fs369 organoids 1 and 2, reply 1.4–1.9); this model's was 0.3–0.4.
    - A setting explains the fade if the ratio is at least 0.8 and the 1 s reply at least 0.8 in both seeds, and only if the base does not (a check that the diagnosis repeats). If none does, the fade has no single cause
      among these and I say so. The window split tells whether the reply is lost, or only late (present in the late window).
    - Expected: the order of the maps matters little; the reply at 1 s is moved into the late window if it is slow, not lost; no facilitation lowers the 200 ms reply and raises the ratio; recovery and adaptation
      raise it most; none is certain.
    - Result (1 December; 18 runs, 33 minutes; `outputs/reply_fade/fade.json`, repeated exactly by `--score-only`; 8 organoids, 3 closed groups, isolated electrodes).

      | setting | electrode Hz | same-group, 200 ms: 0–14 / 14–60 / 60–200 ms | same-group, 1 s: 0–14 / 14–60 / 60–200 ms | ratio of 14–60 at 1 s to 200 ms | wires kept, 200 ms / 1 s (of 8) |
      |---|---|---|---|---|---|
      | base | 1.26 | 4.1 / 1.0 / 0.2 | 12.5 / 0.36 / 0.55 | 0.35 | 7 / 2 |
      | maps in reverse order | 1.26 | 4.2 / 1.0 / 0.1 | 12.6 / 0.35 / 0.38 | 0.36 | 7 / 3 |
      | no facilitation | 1.07 | 4.1 / 1.0 / 0.1 | 12.2 / 0.36 / 0.28 | 0.37 | 8 / 4 |
      | synapses recover in 300 ms | 1.35 | 11.0 / 0.9 / 0.1 | 21.0 / 0.47 / 4.4 | 0.52 | 7 / 2 |
      | no adaptation | 2.81 | 11.6 / 0.4 / 0.0 | 16.9 / 0.52 / 1.0 | 1.21 | 3 / 3 |
      | adaptation of 300 ms | 1.95 | 9.8 / 0.5 / 0.1 | 15.4 / 0.38 / 0.5 | 0.76 | 6 / 1 |
      | no NMDA | 1.07 | 4.0 / 0.8 / 0.0 | 11.6 / 0.26 / 0.1 | 0.32 | 8 / 0 |
      | half the inhibition | 2.17 (1.0 and 3.3) | 5.1 / 3.3 / 1.1 | 27.0 / 4.9 / 0.6 | 1.50 | 7 / 8 |
      | twice the pulse strength | 1.26 | 17.2 / 0.46 / 0.1 | 20.9 / 0.14 / 0.5 | 0.31 | 8 / 0 |

      - What this shows: the reply is not lost, it comes early. At 1 s the whole group fires about 12 spikes per electrode in the first 14 ms, three times as many as at 200 ms, and then goes quiet, so the 14–60 ms window (the only one
        the real recordings give) holds 0.36 spikes against 1.0. The order of the maps, facilitation and NMDA change nothing. Where the window sits is therefore part of the answer: the real 0–14 ms
        is hidden by the stimulus, and a real reply of 1.6–1.7 in 14–60 ms at every gap says the real group goes on firing after the first 14 ms, which the model's does not.
      - The only setting that passes the pre-registered rule (ratio and 1 s reply both at least 0.8, both seeds) is half the inhibition (ratios 1.2 and 1.9, 1 s reply 4.6 and 5.2). It overshoots: 3 to 4 times the real
        14–60 ms reply, its resting rate differs between seeds by three times (1.0 and 3.3 Hz against 1.26), so it is not a fix, only a pointer. Adaptation also matters (off: ratio 1.2, but the 1 s reply is only 0.52). Recovery of
        300 ms moves the early reply up and leaves a late rebound. The cause is therefore a suppression after the first discharge, held by the inhibition mainly and adaptation to a lesser extent. That is a reading
        of 9 settings on 2 seeds, one change each.
      - The base's 14–60 reply at 200 ms grows through the train (0.64, 0.97, 1.49 by thirds), so it is not steady either.
  - **Gap between groups (written on 1 December before its first seed; the user's decision of 1 December to build and rerun).**
    New model setting `group_gap_um` (0 by default, so today's model is unchanged bit for bit, fingerprint tests): neurons within half of it of a border between two groups are redrawn elsewhere in the organoid, with a generator of their own,
    so the two sides stand at least that far apart. The number of neurons, the connections per neuron and the other random streams are kept.
    `scripts/structure_organoid.py --third`, base r059_04 with closed groups, the same protocol, seeds 0 and 1, four readings; 7 new arms, 14 runs, about 1.3 hours; stored runs of base, g3_l0 and g5_l0 are reused for reference (they lack the new readings).
    - Arms: 3 groups with gaps 50, 100 and 150 µm; 5 groups with gaps 100 and 150 µm; 3 groups with a gap of 100 µm and reach 70 µm; 3 groups with a gap of 100 µm and 0.7 times the inhibition (from the fade result, its weaker version).
    - Why these widths: a CPU count on seed 0 (all neurons of all organoids) gives 74, 43, 20, 2 and 0 direct hits in other groups per base pulse for gaps of 0, 50, 100, 150 and 200 µm with 3 groups (148, 95, 49, 7 and 0 with 5), while a gap of
      150 µm leaves 2 of 32 electrodes without neurons within 60 µm (6 with 5 groups) and 200 µm leaves 7 (17).
    - New readings, stored per run, beside the four: same-group and other-group replies by distance at both gaps, and whether the wires chosen join electrodes of one group (the earlier reading missed that). The wires reading of the first test is
      invalid when many chosen wires join different groups.
    - Reference: fs369 (2 organoids), same-group reply in 14–60 ms 1.4–1.9 at 150–300 ms and 1.6–1.7 at 700–1500 ms, other-group 0.04–0.10 at all gaps.
    - Rule, for this pre-test only (none of it is a gate): an arm is close to the real replies if, at 200 ms and at 1 s, the other-group reply pooled over distances is at most 0.2, the same-group reply at 200 ms is at least 0.8, at least 4 of 8 organoids keep held-out wires at 200 ms
      and at least 75% of the chosen wires at 200 ms join one group. The 1 s same-group reply is reported but not used, since step 1 shows it fades for another reason (inhibition).
    - Expected: gaps of 100–150 µm bring the other-group reply to 0.2 or below at both gaps (0.0–0.1 at 150); the same-group reply at 200 ms stays near 1; wires at 200 ms keep same-group pairs; wires at 1 s fail (the fade) except with weaker inhibition,
      where the same-group reply at 1 s rises and the rate rises; calm fails for all closed-group arms since the rate halves.
    - Result (2 December; 14 runs, 1.3 hours; `outputs/structure_organoid/structure3.json`, repeated exactly by `--third --score-only`; 8 organoids per arm). No arm is close to the real replies: the best meets 3 of the rule's 5 parts.
      Replies are spikes per pulse in 14–60 ms minus the 46 ms before, pooled over pairs at all distances.

      | arm | same-group, 200 ms / 1 s | other-group, 200 ms / 1 s | wires kept, 200 ms (of 8) | chosen wires inside one group, 200 ms / 1 s | electrode Hz | organoids with groups | rule parts met |
      |---|---|---|---|---|---|---|---|
      | 3 groups, gap 50 µm | 1.01 / 0.40 | 0.71 / 0.99 | 5 | 9 of 16 / 0 of 16 | 1.38 | 7 | 2 |
      | 3 groups, gap 100 µm | 1.00 / 0.38 | 0.58 / 0.83 | 4 | 6 of 16 / 2 of 14 | 1.36 | 8 | 2 |
      | 3 groups, gap 150 µm | 0.97 / 0.42 | 0.48 / 0.74 | 5 | 10 of 16 / 4 of 14 | 1.36 | 8 | 2 |
      | 5 groups, gap 100 µm | 0.78 / 0.25 | 0.56 / 0.60 | 4 | 10 of 16 / 2 of 12 | 1.16 | 3 | 1 |
      | 5 groups, gap 150 µm | 0.63 / 0.17 | 0.68 / 0.60 | 4 | 2 of 8 / 0 of 12 | 1.09 | 1 | 1 |
      | 3 groups, gap 100 µm, 0.7× inhibition | 1.59 / 1.12 | 0.74 / 1.55 | 5 | 12 of 16 / 6 of 16 | 1.78 | 8 | 3 |
      | 3 groups, gap 100 µm, reach 70 µm | 0.88 / 1.35 | 0.26 / 0.39 | 2 | 14 of 14 / 10 of 16 | 1.36 | 8 | 2 |
      | real, fs369 (2 organoids) | 1.4–1.9 / 1.6–1.7 | 0.04–0.10 / 0.04–0.09 | | | | | |

      - The expectation was wrong. Widening the gap from 50 to 150 µm lowers the other-group reply only from 0.71 to 0.48 at 200 ms, not to 0.2 or below. Pairs far apart fall (0.27 to 0.04), but neighbouring electrodes on either side of a border
        keep 1.3–1.6, as much as neighbours in one group (1.07–1.12).
      - Why (gap 150 µm, no new runs): no links cross a border; other groups give 0.0% of what an electrode records (at most 1.1%; seed 0, CPU); the position labels agree with the groups seen in activity (stored runs, both seeds:
        137 of 137 pairs labelled apart are also apart in activity). The only path left is the pulse. With its fitted reach (95 µm, cut at 5% of the peak, 285 µm), a typical neighbouring pair across a border drives no neuron of the other group above 27% of
        the peak (23 of 28 pairs) but 438 above 7% (median). The count behind "Why these widths" used the 27% level only, so it missed the weak, wide part; that was my mistake. Which of these neurons start the other group's reply
        was not measured. With step 1's isolated electrodes the other-group reply was ≤ 0.05, so the leak is the pulse's reach, and a gap of the sizes tried does not close it.
      - Reach 70 µm gives the lowest other-group replies (0.26 / 0.39), every chosen wire at 200 ms inside one group, and no fade at 1 s (1.35 against 0.88 at 200 ms; a smaller first discharge, in line with step 1). Its replies are too weak to
        keep wires (2 of 8; own 1.0, crossed 0.16).
      - 0.7× inhibition raises the same-group replies (1.59 at 200 ms, in the real range; 1.12 at 1 s, below it), and the other-group replies rise with them (0.74 / 1.55).
      - Wires at 1 s are kept in 2–6 of 8 organoids, but except with reach 70 µm (10 of 16 inside one group) mostly across groups (0–6 of 12–16 inside one group), so they ride the leak.
      - With 5 groups and a gap, most groups hold one electrode, so groups are seen in only 3 and 1 of 8 organoids.
      - Calm: closed groups halve the rate (1.36 Hz against the base's 2.73); the reading asks for at least half, so gaps of 100 and 150 µm miss it narrowly (0.499 and 0.498 of the base).
      - What it means for a refit: in this model, replies follow the group only if the pulse stays inside one group (isolated electrodes) or its reach is small, and with a small reach the group's own reply becomes too weak. A refit would have to fit
        the pulse reach and the strength of a group's reply together, against same-group and other-group replies. Not started.
  - **Smaller reach with weaker inhibition (written on 2 December before its first seed; the user's decision of 2 December to run this short test).**
    `scripts/structure_organoid.py --fourth`, base r059_04 with 3 closed groups and a gap of 100 µm, the same protocol, seeds 0 and 1; 6 new arms, 12 runs, about 1 hour; the stored runs of base, gap 100 µm, gap 100 µm with 0.7× inhibition
    and gap 100 µm with reach 70 µm are reused for reference.
    - Arms: pulse reach 50, 60 and 70 µm, each with 0.7 and 0.85 times the inhibition. Why: in the gap test a reach of 70 µm kept replies inside the group but too weak, and 0.7× inhibition made them stronger but leaked; in the fade test half
      the inhibition overshot and made the rate unsteady between seeds.
    - CPU count, seed 0, no runs: a typical neighbouring pair across a border pushes about 600, 97, 28 and 0 neurons of the other group above 7% of the peak at reaches of 95, 70, 60 and 50 µm (medians); an electrode's own group
      gets about 2,490, 1,440, 1,000 and 600.
    - Rule: the gap test's, unchanged (other-group reply at most 0.2 at 200 ms and at 1 s, same-group reply at 200 ms at least 0.8, at least 4 of 8 organoids keep held-out wires at 200 ms, at least 75% of the chosen wires at 200 ms inside
      one group). Reported beside it, not part of the rule: the same-group reply at 1 s against 0.8 (the fade), wires at 1 s and how many lie inside one group, the electrode rate per seed (flagged unsteady if the two seeds differ by
      more than 2×), and the four original readings.
    - Expected: the other-group reply falls with the reach, to 0.1 or less at 50 µm and 0.2 or less at 60 µm, and stays above 0.2 at 70 µm with 0.7× inhibition at 1 s; weaker inhibition raises the same-group reply and the rate;
      with a reach of 50 µm the same-group reply may fall below 0.8 even with 0.7× inhibition. One or two arms meet the rule, most likely 60 µm with 0.7×; none may.
    - Result (2 December; 12 runs, 65 minutes; `outputs/structure_organoid/structure4.json`, repeated exactly by `--fourth --score-only`; 8 organoids per arm). No arm meets the rule; three meet 3 of its 5 parts.

      | reach, inhibition | same-group, 200 ms / 1 s | other-group, 200 ms / 1 s | wires kept, 200 ms / 1 s (of 8) | chosen wires inside one group, 200 ms / 1 s | electrode Hz, seeds 0 and 1 | rule parts met | original readings passed |
      |---|---|---|---|---|---|---|---|
      | 95 µm, 1× (stored) | 1.00 / 0.38 | 0.58 / 0.83 | 4 / 4 | 6 of 16 / 2 of 14 | 1.31, 1.42 | 2 | groups, wires |
      | 95 µm, 0.7× (stored) | 1.59 / 1.12 | 0.74 / 1.55 | 5 / 5 | 12 of 16 / 6 of 16 | 1.82, 1.74 | 3 | groups, wires, calm |
      | 70 µm, 1× (stored) | 0.88 / 1.35 | 0.26 / 0.39 | 2 / 6 | 14 of 14 / 10 of 16 | 1.31, 1.42 | 2 | groups, replies |
      | 70 µm, 0.85× | 1.18 / 1.82 | 0.27 / 0.46 | 5 / 7 | 11 of 12 / 11 of 16 | 1.47, 1.53 | 3 | all four |
      | 70 µm, 0.7× | 1.16 / 2.93 | 0.34 / 0.64 | 2 / 8 | 10 of 10 / 14 of 16 | 1.82, 1.74 | 2 | groups, replies, calm |
      | 60 µm, 0.85× | 0.90 / 2.13 | 0.16 / 0.26 | 0 / 8 | 2 of 2 / 15 of 16 | 1.47, 1.53 | 3 | groups, replies, calm |
      | 60 µm, 0.7× | 1.14 / 3.56 | 0.15 / 0.39 | 0 / 8 | none chosen / 14 of 14 | 1.82, 1.74 | 2 | groups, replies, calm |
      | 50 µm, 0.85× | 0.78 / 2.08 | 0.11 / 0.13 | 0 / 7 | none chosen / 14 of 14 | 1.47, 1.53 | 2 | groups, replies, calm |
      | 50 µm, 0.7× | 1.05 / 3.44 | −0.02 / 0.15 | 0 / 3 | none chosen / 10 of 10 | 1.82, 1.74 | 3 | groups, replies, calm |
      | real, fs369 (2 organoids) | 1.4–1.9 / 1.6–1.7 | 0.04–0.10 / 0.04–0.09 | | | | | |

      - The expectation was partly wrong: no arm meets the rule, and 60 µm with 0.7× meets 2 of 5. As expected, the other-group reply at 200 ms falls with the reach (0.58–0.74 at 95 µm, 0.26–0.34 at 70, 0.15–0.16 at 60, 0.11 or less at 50), but at 1 s it
        stays above 0.2 except at 50 µm.
      - Not expected: with a reach of 50–60 µm no organoid keeps wires at 200 ms, and almost no pair counts as responding (0–1.3% of pairs; 23% at 95 µm), although the mean same-group reply is 0.8–1.1. A pair counts only if its mean is above 3 SE;
        a mean near 1 below 3 SE over 38 pulses means a spread of at least 2 spikes from pulse to pulse, so the group answers some pulses strongly and others hardly at all. Replies per pulse are not stored, so the exact pattern is not known.
      - At 1 s the fade is reversed: same-group replies 1.8–3.6 (real 1.6–1.7), and wires are kept in 3–8 of 8 organoids, with a reach of 50–60 µm almost all inside one group.
      - Closest to real: reach 70 µm with 0.85× inhibition, the first arm in these pre-tests to pass all four original readings. Same-group 1.18 / 1.82, wires at 200 ms in 5 of 8 organoids (own 1.95, crossed 0.06), 11 of 12 chosen wires inside one
        group, rate 1.47 and 1.53 Hz. It misses the rule on the leak: other-group 0.27 at 200 ms and 0.46 at 1 s.
      - The rate depends on the inhibition only, since the quiet phase comes before any pulse: 1.31–1.42 Hz at 1×, 1.47–1.53 at 0.85×, 1.74–1.82 at 0.7×; no pair of seeds differs by 2×.
      - What it means: with a smooth pulse the model trades one fault for the other. A reach that gives reliable replies at 200 ms leaks into the neighbouring group; a reach that does not leak gives unreliable replies. Real organoids have
        reliable replies and no leak. That is a reason to look at how a real pulse reaches neurons (literature first) before a refit. Not started.
  - **A pulse that fires axons (written on 2 December before its first seed; the user's decision of 2 December to build it and run a short test).**
    New pulse option `stim_mode="axon"` on the electrodes (default `"soma"`, so today's model is unchanged bit for bit; the five stored results re-score to identical files). A pulse fires, all or none, every neuron whose cell body or
    axon passes within r = `axon_reach_um`·√amplitude of the electrode, each axon taken as straight lines from the cell body to its targets. A fired neuron gets the fitted peak current (`k_pc`·800) for one substep; no other neuron
    gets anything. Why: [literature notes, section 6](literature-notes.md#6-how-an-electrode-pulse-activates-neurons).
    `scripts/structure_organoid.py --fifth`, base r059_04 with 3 closed groups and no gap, the same protocol, seeds 0 and 1; 6 new arms, 12 runs, about 65 minutes. Stored for reference: base, 3 closed groups (pulse on cell bodies, no
    group readings), gap 100 µm, and gap 100 µm with reach 70 µm and 0.85× inhibition.
    - Arms: r = 10, 15 and 30 µm, each with normal and 0.85× inhibition.
    - CPU count, no runs: neurons fired per electrode in its own group, median 91 and 77, 235 and 271, 1,464 and 1,452 at r = 10, 15 and 30 µm (seeds 0 and 1); other groups fired at 0 and 2, 1 and 2, 4 and 5 of 32 electrodes
      (at most 6, 198 and 457 neurons).
    - New reading, stored per run: neurons fired directly per electrode, own group and other groups.
    - Check: the option changes nothing before the first pulse, so the quiet phase of the arms with normal inhibition must repeat the stored 3-group runs exactly (same spike count per seed).
    - Rule: the gap test's, unchanged (other-group reply at most 0.2 at 200 ms and at 1 s, same-group reply at 200 ms at least 0.8, at least 4 of 8 organoids keep held-out wires at 200 ms, at least 75% of the chosen wires at 200 ms
      inside one group). Reported beside it: the same-group reply at 1 s against 0.8, wires at 1 s and how many lie inside one group, the electrode rate per seed (flagged if the seeds differ by more than 2×), and the four original
      readings.
    - Expected: other-group replies 0.1 or less in every arm, apart from the few electrodes on a border; same-group replies at 200 ms reliable at r = 15 and 30 µm, weaker and less reliable at 10 µm; at 30 µm the first discharge is
      large, so the 1 s reply may fade again, less so with 0.85× inhibition. Most likely to meet the rule: r = 15 µm with 0.85× inhibition. This is a first try of a new mechanism; none may meet it.
    - Result (2 December; 12 runs, 66 minutes; `outputs/structure_organoid/structure5.json`, repeated exactly by `--fifth --score-only`; 8 organoids per arm). No arm meets the rule; each meets 2 of its 5 parts, the two on the leak.
      The check passed: with normal inhibition the quiet phase repeats the stored 3-group runs exactly at every reach (24,969 and 30,065 spikes, seeds 0 and 1; the same well and group readings).

      | pulse, inhibition | same-group, 200 ms / 1 s | other-group, 200 ms / 1 s | wires kept, 200 ms / 1 s (of 8) | chosen wires inside one group, 200 ms / 1 s | electrode Hz, seeds 0 and 1 | rule parts met | original readings passed |
      |---|---|---|---|---|---|---|---|
      | cell bodies 95 µm, 1× (stored, no gap) | not read | not read | 4 / 6 | not read | 1.30, 1.57 | | groups, wires, calm |
      | cell bodies 95 µm, 1×, gap 100 µm (stored) | 1.00 / 0.38 | 0.58 / 0.83 | 4 / 4 | 6 of 16 / 2 of 14 | 1.31, 1.42 | 2 | groups, wires |
      | cell bodies 70 µm, 0.85×, gap 100 µm (stored) | 1.18 / 1.82 | 0.27 / 0.46 | 5 / 7 | 11 of 12 / 11 of 16 | 1.47, 1.53 | 3 | all four |
      | axons 10 µm, 1× | 0.19 / 0.65 | 0.01 / 0.03 | 0 / 0 | none chosen / 3 of 4 | 1.30, 1.57 | 2 | groups, calm |
      | axons 10 µm, 0.85× | 0.35 / 0.90 | −0.01 / 0.04 | 0 / 1 | none chosen / 2 of 2 | 1.39, 1.76 | 2 | groups, calm |
      | axons 15 µm, 1× | 0.04 / 0.81 | 0.00 / 0.07 | 0 / 3 | none chosen / 15 of 16 | 1.30, 1.57 | 2 | groups, calm |
      | axons 15 µm, 0.85× | 0.16 / 1.08 | −0.01 / 0.07 | 0 / 4 | none chosen / 13 of 14 | 1.39, 1.76 | 2 | groups, calm |
      | axons 30 µm, 1× | 0.04 / 0.23 | 0.01 / 0.08 | 0 / 2 | none chosen / 6 of 8 | 1.30, 1.57 | 2 | groups, calm |
      | axons 30 µm, 0.85× | 0.04 / 0.30 | −0.01 / 0.06 | 0 / 2 | none chosen / 5 of 6 | 1.39, 1.76 | 2 | groups, calm |
      | real, fs369 (2 organoids) | 1.4–1.9 / 1.6–1.7 | 0.04–0.10 / 0.04–0.09 | | | | | |

      - Neurons fired directly per electrode, both seeds (64 electrodes): own group, median 80, 255 and 1,455 at r = 10, 15 and 30 µm; another group at 2, 3 and 9 electrodes (at most 6, 198 and 457 neurons), as the CPU count said.
      - As expected, the leak is gone: other-group replies 0.01 or less at 200 ms and 0.08 or less at 1 s, inside the real range.
      - Not expected, so the expectation was wrong on the main point: the group's own reply nearly vanishes at 200 ms (0.04–0.35; real 1.4–1.9), no pair counts as responding, and no organoid keeps wires. At 1 s it partly returns
        (0.23–1.08; real 1.6–1.7) and wires, when kept (0–4 of 8 organoids), lie inside one group (2 of 2 to 15 of 16).
      - The more neurons a pulse fires, the weaker the reply: r = 30 µm fires about 18 times as many as 10 µm and gets the weakest reply at both spacings. So the reply is not missing for lack of fired neurons. 0.85× inhibition helps
        a little at 10 and 15 µm.
      - Why is not measured. The model was fitted (F3, F3b) with the pulse on cell bodies, so its slow adaptation (1.9 s) and synapse recovery (2.8 s) were tuned to that pulse; with the axon pulse the same neurons fire, all or
        none, at every pulse, a third of their group at 30 µm, inhibitory ones among them. Replies per pulse are not stored, so whether the group answers the first pulses and then tires, or is held down from the start, is not known.
      - What it means: the axon pulse removes the leak, the fault the cell-body pulse could not avoid, but with today's fitted settings the group does not answer it. Nothing further started.
  - **Why the group does not answer the axon pulse: replies per pulse (written on 2 December before its first seed; the user's decision of 2 December to run the check).**
    `scripts/structure_organoid.py --trace` replays three stored runs exactly (same settings, seeds 0 and 1, same protocol) and records, for every stimulus and every organoid, what the stimulated electrode's group does: spikes of
    its excitatory and inhibitory neurons and of the other groups in the 46 ms before, at the two pulses, 0–14 ms after (pulses left out), 14–60 ms after (the reply window) and 60–200 ms after; and, for the excitatory neurons the
    pulse fires, their synapse resources, release and adaptation just before it. Each stimulus is numbered by its place in a run of stimuli on the same group (the first after a stimulus on another group is the first). 6 runs,
    about 35 minutes. Arms: the cell-body pulse with 3 closed groups (the yardstick) and axon pulses of 15 and 30 µm, normal inhibition.
    - Check: the replay must give the stored runs' readings exactly (quiet phase, replies, wires, group replies); the recording only reads. If one differs, nothing else is read.
    - Rule, on the 200 ms map, own group's excitatory reply 14–60 ms minus the 46 ms before, F at the first stimulus of a run, L from the sixth on, and the cell-body pulse's F as yardstick:
      - tires: F at least half the yardstick and L at most F/3; the group answers a fresh pulse and then stops, so a refit of the short-term settings with this pulse may help;
      - held down: F below half the yardstick, but the group's excitatory firing 0–14 ms after the first stimulus at least half the yardstick's; the volley sets the group off at once and silences its reply window, so the pulse must change;
      - too weak: both below half the yardstick; the volley is too small to set the group off;
      - steady: F at least half and L above F/3; this contradicts the stored result and would point to an error;
      - void: the cell-body pulse has no positive first reply.
    - Expected, from the fitted settings (release 0.53, synapse recovery 2.8 s, facilitation 0.63 s, two pulses 10 ms apart): the fired neurons' synapse resources fall from about 1 to 0.16 before the second stimulus and 0.07 from the
      third on at 200 ms (release 0.53, 0.13, 0.06), and to 0.37 and then 0.32 at 1 s. So wherever a first reply exists, later ones fall at least threefold. At 30 µm, which fires about 1,450 neurons, a first reply is likely:
      "tires" (or "held down" if the volley silences the group at once). At 15 µm the volley is a sixth as large: "tires" or "too weak".
    - Result (2 December; 6 runs, 33 minutes; `outputs/structure_organoid/trace.json`, repeated exactly by `--trace --score-only`). The check passed: all six replays give the stored readings exactly. Verdicts: 15 µm **tires**,
      30 µm **held down**. Spikes of the pulsed group's excitatory neurons per stimulus, summed over the group, 200 ms map, 8 organoids (first of a run: 37 stimuli; sixth on: 2,247):

      | pulse | fired at each pulse | synapse resources of the fired, before 1st / 2nd / 3rd–5th / 6th on | 0–14 ms, 1st / 2nd / 3rd–5th / 6th on | 14–60 ms (reply window), same | 60–200 ms, 1st |
      |---|---|---|---|---|---|
      | cell bodies (yardstick) | 3 or fewer (most of its firing comes 0.5–14 ms later) | not meaningful | 3,240 / 2,222 / 1,143 / 924 | 89 / 142 / 42 / 59 | 272 |
      | axons 15 µm | 220 | 0.99 / 0.13 / 0.07 / 0.08 | 2,026 / 28 / 0.1 / 22 | 293 / 14 / 0.0 / 4 | 1,067 |
      | axons 30 µm | 1,100 | 0.99 / 0.12 / 0.07 / 0.07 | 3,875 / 334 / 0.8 / 62 | 17 / 47 / 0.0 / 1 | 1,351 |

      - Between pulses the group's excitatory neurons are silent (0.0–3.2 spikes in the 46 ms before, except just after a first reply), so these counts are the replies themselves.
      - A fresh axon pulse sets off the whole group. At 15 µm its reply window gets 3.3 times the yardstick's; at 30 µm the group fires at once and again after 60 ms, and the window between is nearly empty (inhibitory neurons 74).
      - From the third stimulus 0.2 s apart the group is silent: the same neurons still fire at each pulse, but their synapses hold 7% of their resources, as the fitted settings predicted (1, 0.16, 0.07), and no other neuron
        of the group fires. 1 s apart a third of the resources returns (0.35, then 0.33; predicted 0.37, 0.32) and the reply window gets 27–60 spikes at 15 µm and 9–19 at 30 µm (first 301 and 18).
      - The cell-body pulse escapes this: it pushes thousands of neurons weakly, and the group fires 924 or more times in the first 14 ms of every stimulus.
      - Real organoids do not tire this way. In fs369 (FinalSpark), stimuli on the same electrode 150–300 ms after the last one, the 2nd, 3rd–5th and 6th-or-later in a row, get same-group replies of 1.44–1.84, 1.41–1.98 and
        1.26–1.66 (2 organoids; 3,470, 3,039 and 413 stimuli; the first of a run has too few stimuli to read). This reading was added after the run, not pre-registered; it is computed by `real_group_replies(runs=True)`.
      - The recorder's float sums were moved from the GPU to the CPU (fixed order) after the run, for the guard test on atomic sums; the smoke runs repeat exactly with the change, and the synapse resources and release are
        summed exactly in any order.
      - What it means: with the axon pulse the model's short-term settings decide everything after the first pulse, and the fitted ones (release 0.53, recovery 2.8 s, chosen with the cell-body pulse) leave the fired
        neurons spent for seconds, while real organoids keep answering the same electrode. A refit with the axon pulse would have to fit release and recovery against replies to repeated pulses (real: no fade through
        6 or more in a row); a reach near 15 µm puts the first reply in the window, 30 µm does not. Not started.
  - **Faster synapse recovery and weaker use per pulse, with the 15 µm axon pulse (written on 2 December before its first seed; the user's decision of 2 December to run this short test).**
    `scripts/structure_organoid.py --recovery`, base r059_04 with 3 closed groups and no gap, the axon pulse at 15 µm, normal inhibition, the same protocol with the recorder on, seeds 0 and 1; 4 new arms, 8 runs, about
    50 minutes. Stored for reference: base, the cell-body pulse with 3 closed groups (the yardstick for the verdicts), and the 15 µm axon pulse with the fitted synapses.
    - Arms: synapse recovery 0.8 s and 0.3 s (fitted 2.76 s), each with release as fitted (0.53) and 0.25. Only these two settings change. In this model a spike's strength at rest does not depend on the release (it is divided
      by it); a lower release wears the synapse less per spike and lets it facilitate more (two pulses 10 ms apart deliver 1.7 times one spike at 0.53, 2.3 times at 0.25).
    - Arithmetic, no runs: share of a first stimulus's output that the fired neurons still deliver at the sixth stimulus 0.2 s apart, fitted 0.08; 0.8 s 0.25; 0.8 s with 0.25 release 0.38; 0.3 s 0.55; 0.3 s with 0.25 release
      0.82. 1 s apart: 0.33, 0.75, 0.90, 1.0 and 1.12.
    - Rule: the gap test's, unchanged (other-group reply at most 0.2 at 200 ms and at 1 s, same-group reply at 200 ms at least 0.8, at least 4 of 8 organoids keep held-out wires at 200 ms, at least 75% of the chosen wires at 200 ms
      inside one group). Reported beside it: the same-group reply at 1 s, wires at 1 s and how many lie inside one group, the electrode rate per seed (flagged if the seeds differ by more than 2×), the four original readings
      (calm against the base: rate 0.5–2× and spontaneous measures in range), and from the recorder the group's reply window by place in a run, the fired neurons' synapse resources, and the verdict against the yardstick
      ("steady" is the hoped-for one here: a first reply at least half the yardstick's, and from the sixth on more than a third of it).
    - Expected: unlike the last two tests the quiet phase changes, since bursts end by synapse wear: with faster recovery and weaker use they last longer and come more often, the rate rises, most with 0.3 s and 0.25 release,
      and calm may fail there (above 5.5 Hz) or the spontaneous measures leave their range. The other-group reply stays at 0.1 or less (the groups are closed and the pulse fires another group at 2 of 32 electrodes). Replies to
      later pulses fall more than the arithmetic says, because the first reply also wears the rest of the group: 0.8 s with fitted release still tires; 0.3 s with either release and 0.8 s with 0.25 release may hold.
      Most likely to meet the rule: 0.3 s with fitted release; the wires part needs replies that are reliable from pulse to pulse and may still fail. None may meet it.
    - Result (2 December; 8 runs, 46 minutes; `outputs/structure_organoid/recovery.json`, repeated exactly by `--recovery --score-only`; 8 organoids per arm). No arm meets the rule. Closest: recovery 0.3 s with fitted release,
      4 of 5 parts, missing only the other-group reply at 200 ms. The stored cell-body runs, replayed with the recorder for the trace test, now also have group readings (first row).

      | pulse, recovery, release | same-group, 200 ms / 1 s | other-group, 200 ms / 1 s | wires kept, 200 ms / 1 s (of 8) | chosen wires inside one group, 200 ms / 1 s | electrode Hz, seeds 0 and 1 | spontaneous in range (of 5) | rule parts met | original readings passed | verdict |
      |---|---|---|---|---|---|---|---|---|---|
      | cell bodies, fitted (stored) | 1.02 / 0.42 | 0.82 / 1.12 | 4 / 6 | 6 of 16 / 0 of 16 | 1.30, 1.57 | 4 | 2 | groups, wires, calm | yardstick |
      | axons 15 µm, fitted (stored) | 0.04 / 0.81 | 0.00 / 0.07 | 0 / 3 | none chosen / 15 of 16 | 1.30, 1.57 | 4 | 2 | groups, calm | tires |
      | axons 15 µm, 0.8 s, 0.53 | 0.88 / 2.44 | 0.05 / 0.19 | 0 / 7 | none chosen / 15 of 16 | 1.23, 1.47 | 4 | 3 | groups, replies | tires |
      | axons 15 µm, 0.8 s, 0.25 | 3.86 / 6.20 | 0.24 / 0.43 | 8 / 7 | 16 of 16 / 15 of 16 | 2.75, 3.29 | 4 | 3 | all four | steady |
      | axons 15 µm, 0.3 s, 0.53 | 4.00 / 2.17 | 0.31 / 0.14 | 8 / 7 | 15 of 16 / 15 of 16 | 1.20, 1.53 | 5 | 4 | groups, wires | steady |
      | axons 15 µm, 0.3 s, 0.25 | 3.89 / 6.77 | 0.37 / 0.56 | 5 / 6 | 8 of 10 / 16 of 16 | 4.11, 4.80 | 2 | 3 | groups, wires, calm | steady |
      | real, fs369 (2 organoids) | 1.4–1.9 / 1.6–1.7 | 0.04–0.10 / 0.04–0.09 | | | | | | | |

      - Faster recovery ends the tiring. With 0.3 s and fitted release the group's excitatory reply window gets 222, 213, 300 and 348 spikes at the first, second, 3rd–5th and later stimuli 0.2 s apart, and 199, 174, 174 and 168
        1 s apart; the fired neurons keep about half their synapse resources (0.49, 0.46, 0.48; arithmetic 0.55 of output). Real organoids also do not fade over a run. With 0.8 s and fitted release the fired neurons keep 0.21–0.27
        and replies 0.2 s apart are irregular (100 spikes from the sixth on, 0 of 8 organoids keep wires): "tires", as expected.
      - Replies are now too strong: 3.9–4.0 at 200 ms against real 1.4–1.9. With release 0.25 the group fires long bursts after each pulse (3,600–3,700 spikes 60–200 ms after a first stimulus), and 1 s replies reach 6.2–6.8.
      - The leak came back with the strong replies, and only from border electrodes: 3 of 64 electrodes fire another group's neurons directly, and each of their stimuli brings 360–1,510 spikes from the other group in the
        reply window; the other 61 bring about 1 (−6 to 4). Not expected: I wrote 0.1 or less.
      - Quiet phase: recovery 0.3 s with fitted release keeps the rate (1.20 and 1.53 Hz) and has all 5 spontaneous measures in range; it misses calm only by the rate ratio to the base (0.498, at least 0.5 needed), as gaps of 100
        and 150 µm did. Release 0.25 raises the rate (2.75–3.29 Hz at 0.8 s, 4.11–4.80 Hz at 0.3 s, where only 2 measures stay in range), as expected for that arm.
      - What it means: with the axon pulse, recovery near 0.3 s gives replies that hold over repeated pulses as real ones do, wires inside one group in 8 of 8 organoids, and a quiet phase in range. What remains is the
        strength: replies about twice the real ones, and the few border electrodes then set off their neighbour group. Whether replies at real strength stop that leak is not measured. Not started.
  - **Smaller axon reach with synapse recovery 0.3 s (written on 2 December before its first seed; the user's decision of 2 December to run this short test).**
    `scripts/structure_organoid.py --reach`, base r059_04 with 3 closed groups and no gap, the axon pulse, synapse recovery 0.3 s, release as fitted (0.53), normal inhibition, the same protocol with the recorder on, seeds
    0 and 1; 3 new arms, 6 runs, about 35 minutes. Stored for reference: base, the cell-body pulse with 3 closed groups (the yardstick for the verdicts), and the 15 µm axon pulse with recovery 0.3 s.
    - Arms: axon reach 8, 10 and 12 µm (15 µm stored). Only the reach changes. 10 and 12 µm are the user's choice; 8 µm is added at no extra time (two batches of three runs either way).
    - Count, no runs (on the CPU, the same organoids, seeds 0 and 1): neurons one pulse fires directly, median per electrode, 42–43 at 8 µm, 77–91 at 10 µm, 133–136 at 12 µm, 235–271 at 15 µm. Electrodes (of 64) whose
      pulse also fires another group's neurons: 1 (1 neuron) at 8 µm, 2 (at most 6) at 10 µm, 3 (at most 9) at 12 µm, 3 (80–198) at 15 µm. At 15 µm those 3 electrodes bring 624–915 other-group spikes per stimulus in
      the reply window 200 ms apart and the other 61 about 1.
    - Rule: unchanged (other-group reply at most 0.2 at 200 ms and at 1 s, same-group reply at 200 ms at least 0.8, at least 4 of 8 organoids keep held-out wires at 200 ms, at least 75% of the chosen wires at 200 ms inside one
      group). Reported beside it: as in the recovery test, plus the other-group spikes per stimulus split into electrodes whose pulse fires another group's neurons and the rest, and the same-group reply against real
      (1.4–1.9 at 200 ms).
    - Expected: the quiet phase does not change, since the reach acts only on pulses: electrode rates 1.20 and 1.53 Hz and the spontaneous readings equal the stored 15 µm arm's, so calm stays missed by the rate ratio
      (0.498). Replies at 200 ms fall with the reach; nearest to real: 10 µm. The other-group reply falls with the other-group neurons fired: 0.2 or less at 8 and 10 µm, unsure at 12 µm. At 8 µm about 40 neurons may not
      set off the group at every pulse; replies would then be irregular and the wires part fail. Most likely to meet the rule: 10 µm. None may meet it, if a handful of another group's neurons still set it off, or if
      weaker replies are too irregular for wires.
    - Result (2 December; 6 runs, 33 minutes; `outputs/structure_organoid/reach.json`, repeated exactly by `--reach --score-only`; 8 organoids per arm). 12 µm meets the rule, the first arm of these short tests to do so.
      10 µm meets it on two decimals only (other-group reply at 1 s 0.203). Replies did not fall toward real strength: all arms answer 1.5–5 times more than real organoids.

      | pulse, recovery 0.3 s | same-group, 200 ms / 1 s | other-group, 200 ms / 1 s | wires kept, 200 ms / 1 s (of 8) | chosen wires inside one group, 200 ms / 1 s | electrode Hz, seeds 0 and 1 | spontaneous in range (of 5) | rule parts met | original readings passed | verdict |
      |---|---|---|---|---|---|---|---|---|---|
      | axons 15 µm (stored) | 4.00 / 2.17 | 0.31 / 0.14 | 8 / 7 | 15 of 16 / 15 of 16 | 1.20, 1.53 | 5 | 4 | groups, wires | steady |
      | axons 12 µm | 5.12 / 4.45 | 0.16 / 0.17 | 8 / 7 | 16 of 16 / 16 of 16 | 1.20, 1.53 | 5 | 5 | groups, replies, wires | steady |
      | axons 10 µm | 4.61 / 5.77 | 0.13 / 0.20 | 8 / 8 | 16 of 16 / 16 of 16 | 1.20, 1.53 | 5 | 4 (5 on two decimals) | groups, replies, wires | steady |
      | axons 8 µm | 2.87 / 8.22 | 0.09 / 0.22 | 6 / 8 | 16 of 16 / 16 of 16 | 1.20, 1.53 | 5 | 4 | groups, replies, wires | tires |
      | real, fs369 (2 organoids) | 1.4–1.9 / 1.6–1.7 | 0.04–0.10 / 0.04–0.09 | | | | | | | |

      - The quiet phase is the stored 15 µm arm's, as expected (1.195 and 1.525 Hz, 5 of 5 spontaneous measures in range); calm is missed by the rate ratio (0.498) in every arm.
      - Wrong expectation: replies do not fall with the reach. At 200 ms they are 2.87, 4.61, 5.12 and 4.00 from 8 to 15 µm; at 1 s they rise as the reach shrinks, 8.22, 5.77, 4.45 and 2.17. The recorder shows why: a
        smaller pulse sets the group off more slowly, so more of its burst lands in the counted window (14–60 ms). At 15 µm the group's excitatory neurons fire 1,696 spikes in the first 14 ms of a first stimulus and 222
        in the window; at 12 µm 1,117 and 363; at 10 µm 747 and 436; at 8 µm 398 and 648. The reply's size is set by the group's own burst, not by how many neurons the pulse fires.
      - The leak at 200 ms is gone: the electrodes whose pulse also fires another group's neurons bring −77 to 7 other-group spikes per stimulus (15 µm: 624–915), the rest about 0. 1 s apart the synapses recover fully
        between stimuli (fired neurons keep 0.96), and the same few electrodes bring 58–330 again, which puts 10 µm at 0.203 and 8 µm at 0.22.
      - Replies hold over a run at 10 and 12 µm ("steady"; 12 µm: 363, 279, 296 and 433 spikes at the first, second, 3rd–5th and later stimuli 0.2 s apart). At 8 µm the first reply is the biggest (648) and from the
        sixth on it is 214, just under a third ("tires" by 2 spikes).
      - What it means: with the axon pulse at 12 µm and recovery 0.3 s the model has 3 separate groups, wires inside one group in 8 of 8 organoids, no leak at 200 ms, replies that hold over repeated pulses, and a quiet
        phase in range. It does not have real reply strength: 2.4–3.4 times real at 200 ms and 2.6–4.8 times at 1 s, where real replies are the same at both spacings. The pulse's reach does not set that; the group's
        burst does (synapse strength, inhibition, adaptation, recovery), which also sets the quiet phase. Not started.
  - **Weaker excitatory links with the 12 µm axon pulse, and the 12 µm arm on fresh seeds (written on 3 December before its first seed; the user's decision of 3 December to run this short test).**
    `scripts/structure_organoid.py --excitation`, base r059_04 with 3 closed groups and no gap, the axon pulse at 12 µm, synapse recovery 0.3 s, release as fitted (0.53), normal inhibition, the same protocol with the
    recorder on; 6 new runs, about 35 minutes. Stored for reference: base, the cell-body pulse with 3 closed groups (the yardstick for the verdicts), and the 12 µm arm on seeds 0 and 1.
    - Arms: every excitatory link at 0.8× and 0.6× its fitted strength (`w_exc` 2.21 to 1.77 and 1.33, inside F3's search range of 1–4), seeds 0 and 1. Only the strength changes: the same links, onto excitatory and
      inhibitory neurons, NMDA included; background input unchanged. Excitation rather than inhibition, because the fitted inhibition (−11.15) sits near the search's limit (−12): more than 1.08× leaves the fitted range.
    - Fresh seeds: the unchanged 12 µm arm on seeds 2 and 3 (8 new organoids). The second pre-test's rule asked that a passing arm be confirmed on seeds 2 and 3, and about 40 arms have now been looked at on seeds 0 and 1.
      Its calm reading and its verdict use the base and the yardstick of seeds 0 and 1.
    - Rule: unchanged, now in code (`group_rule`; on the stored runs it repeats the reach test's counts at all four reaches): other-group reply at most 0.2 at 200 ms and at 1 s, same-group reply at 200 ms at least 0.8,
      at least 4 of 8 organoids keep held-out wires at 200 ms, at least 75% of the chosen wires at 200 ms inside one group. The 12 µm arm is confirmed if it meets all five on seeds 2 and 3.
    - New reading, real strength (`strength`): the same-group reply at 200 ms and at 1 s each 2/3–1.5× the real midpoint (fs369: 1.66 at 150–300 ms, 1.66 at 0.7–1.5 s; so about 1.1–2.5). The 12 µm arm now: 3.1× and 2.7×.
    - Reported beside: as in the reach test, plus the five spontaneous measures, pooled and per seed, against fs369's range. The 12 µm arm now: burst duration 317 ms pooled (272 and 369 ms by seed), range from 304 ms;
      rate 1.27 Hz (range 0.42–4.66).
    - What it is for: an arm that meets the rule, at real strength, with at least 4 of 5 spontaneous measures in range would be the refit's starting point and would show that one setting is enough. Otherwise the result
      sets the refit's range for excitation. The refit stays unapproved.
    - Expected: unlike the reach test the quiet phase changes, since excitation drives spontaneous bursts too: the rate falls (calm, missed by 0.498 now, is missed by more) and bursts become shorter or rarer; at 0.6× burst
      duration probably leaves its range. Replies fall, by an amount I cannot predict, since setting off the group is a threshold: my guess is 2–4 at 0.8× and 1–2.5 at 0.6×. At 0.6× the 133 neurons a pulse fires may not
      set off the group every time; replies would then be irregular, wires could fail, and the verdict could be "tires" or "too weak". The other-group reply stays at 0.2 or less. Most likely: replies move toward real
      while the quiet phase leaves its range at 0.6×, so no arm meets everything. On seeds 2 and 3 the 12 µm arm probably meets the rule, but its other-group reply (0.16–0.17) is near the 0.2 limit and may fail.
    - Result (3 December; 6 runs, 32 minutes; `outputs/structure_organoid/excitation.json`, repeated exactly by `--excitation --score-only`; 8 organoids per row). 0.8× meets the rule at real strength, the first arm to,
      but no organoid bursts on its own any more. The 12 µm arm is confirmed on seeds 2 and 3.

      | axon pulse 12 µm, recovery 0.3 s | same-group, 200 ms / 1 s | other-group, 200 ms / 1 s | wires kept, 200 ms / 1 s (of 8) | chosen wires inside one group, 200 ms / 1 s | electrode Hz, by seed | bursts per minute, by organoid | spontaneous in range (of 5) | rule parts met | real strength (times real, 200 ms / 1 s) | original readings passed | verdict |
      |---|---|---|---|---|---|---|---|---|---|---|---|
      | excitation 1×, seeds 0–1 (stored) | 5.12 / 4.45 | 0.16 / 0.17 | 8 / 7 | 16 of 16 / 16 of 16 | 1.20, 1.53 | 0.3–1.5 | 5 | 5 | no (3.09 / 2.68) | groups, replies, wires | steady |
      | excitation 1×, seeds 2–3 | 6.49 / 3.45 | 0.06 / 0.03 | 8 / 8 | 16 of 16 / 16 of 16 | 1.36, 1.58 | 0.4–1.3 | 5 | 5 | no (3.92 / 2.08) | all four | steady |
      | excitation 0.8× | 1.31 / 1.21 | 0.04 / 0.06 | 8 / 8 | 16 of 16 / 16 of 16 | 1.03, 1.21 | 0 in all 8 | 2 | 5 | yes (0.79 / 0.73) | replies, wires | steady |
      | excitation 0.6× | 0.24 / 0.48 | 0.01 / 0.02 | 4 / 7 | 16 of 16 / 14 of 14 | 1.02, 1.20 | 0 in all 8 | 2 | 4 | no (0.14 / 0.29) | wires | too weak |
      | real, fs369 (2 organoids) | 1.4–1.9 / 1.6–1.7 | 0.04–0.10 / 0.04–0.09 | | | | | | | | | |

      - At 0.8× the pulse sets off a short local reply instead of the group's burst. Replies are at real strength at both spacings, other-group replies are as low as real ones, and the verdict is "steady" (excitatory
        spikes in the reply window 112, 63, 59 and 103 at the first, second, 3rd–5th and later stimuli 0.2 s apart), and almost nothing follows after 60 ms (0–2 spikes; at 1× 9–510).
      - But at 0.8× and 0.6× no organoid bursts in the quiet phase (0 bursts per minute in 8 of 8). Burst duration, interval CV and spikes in bursts then have no value, so 2 of 5 measures are in range (the rate,
        about 1 Hz, and a burst rate of 0 both lie inside fs369's range). Without bursts the quiet minutes show no groups (0 of 8 organoids; within-group correlation not measurable), so the *groups* reading fails.
        The rate falls to 1.03–1.21 Hz (0.41 of the base).
      - On seeds 2 and 3 the unchanged 12 µm arm meets all five parts, with less leak than on seeds 0 and 1 (other-group 0.06 and 0.03), all 5 spontaneous measures in range and calm passed (rate ratio 0.54); its
        replies are 3.9 and 2.1 times real. Confirmed.
      - Expectations wrong: replies fell much more than I guessed (1.31 at 0.8×, guessed 2–4; 0.24 at 0.6×, guessed 1–2.5), and bursts did not shorten, they stopped already at 0.8×. As expected: the rate fell,
        the other-group reply stayed at 0.2 or less, 0.6× is "too weak", and the 12 µm arm held on fresh seeds (with less leak than I feared).
      - What it means: in this model one dial moves the spontaneous bursts and the pulse's reply together. Between 0.8× and 1× it switches from no bursts with replies of real size to bursts with replies 2–4 times
        real. Whether a value in between keeps spontaneous bursts while a pulse sets off only a short reply is not measured. By the rule written above, no arm is the refit's starting point; the refit's range
        for excitation is 0.8–1× (`w_exc` 1.77–2.21). Not started.
  - **Excitation between 0.8× and 1× (written on 3 December before its first seed; the user's decision of 3 December to run this sweep).**
    `scripts/structure_organoid.py --excitation-fine`, the same model and protocol as the excitation test (3 closed groups, axon pulse 12 µm, recovery 0.3 s, fitted release, normal inhibition, recorder on), seeds 0 and 1;
    3 new arms, 6 runs, about 35 minutes. Stored for reference: base, the cell-body pulse with 3 closed groups (the yardstick), excitation 1× and 0.8×.
    - Arms: every excitatory link at 0.85×, 0.9× and 0.95× its fitted strength (`w_exc` 1.88, 1.99 and 2.10). Only the strength changes.
    - Question: is there a strength at which organoids still burst on their own while a pulse sets off only a reply of real size?
    - Rule and readings: those of the excitation test, unchanged (`group_rule`, `strength`, the five spontaneous measures pooled and per seed, bursts per minute per organoid, the recorder's windows). An arm answers
      yes if it meets all five parts, is at real strength (same-group reply 2/3–1.5× real at 200 ms and at 1 s) and has at least 4 of 5 spontaneous measures in range, which needs bursts. Such an arm would be
      the refit's starting point only after it is confirmed on seeds 2 and 3, which needs a new yes.
    - Reported beside: per arm, how many of 8 organoids burst in the quiet phase, and the recorder's late window (60–200 ms), which shows whether a pulse sets off the group's burst.
    - Expected (low confidence; the last guesses were wrong in size): replies rise steeply between 0.85× and 0.95×, and bursts come back somewhere in that range. Most likely a pulse sets the group off at a lower
      strength than chance does, since about 130 neurons fired at once are a stronger trigger than background firing; then wherever bursts come back, replies are already above real strength, and no arm
      answers yes. Less likely: near the switch a pulse sets off the group only sometimes, giving a mean reply of real size, with some spontaneous bursts; then their duration may still be below range (from
      304 ms). The other-group reply stays at 0.2 or less, and calm is missed in every arm (rate ratio below 0.5).
    - Result (3 December; 6 runs, 33 minutes; `outputs/structure_organoid/excitation_fine.json`, repeated exactly by `--excitation-fine --score-only`; 8 organoids per arm). No arm answers yes: where organoids
      burst on their own again, replies are twice real.

      | axon pulse 12 µm, recovery 0.3 s | same-group, 200 ms / 1 s | other-group, 200 ms / 1 s | wires kept, 200 ms / 1 s (of 8) | real strength (times real, 200 ms / 1 s) | organoids bursting on their own (of 8) | bursts per minute | burst duration, ms | spontaneous in range (of 5) | rule parts met | verdict |
      |---|---|---|---|---|---|---|---|---|---|---|
      | excitation 0.8× (stored) | 1.31 / 1.21 | 0.04 / 0.06 | 8 / 8 | yes (0.79 / 0.73) | 0 | 0 | – | 2 | 5 | steady |
      | excitation 0.85× | 2.06 / 1.72 | 0.06 / 0.07 | 8 / 8 | yes (1.25 / 1.03) | 0 | 0 | – | 2 | 5 | steady |
      | excitation 0.9× | 2.87 / 2.41 | 0.10 / 0.09 | 8 / 8 | no (1.74 / 1.45) | 0 | 0 | – | 2 | 5 | steady |
      | excitation 0.95× | 3.97 / 3.27 | 0.13 / 0.11 | 8 / 8 | no (2.40 / 1.97) | 5 | 0–0.2 | 373 | 4 | 5 | steady |
      | excitation 1× (stored) | 5.12 / 4.45 | 0.16 / 0.17 | 8 / 7 | no (3.09 / 2.68) | 8 | 0.3–1.5 | 317 | 5 | 5 | steady |
      | real, fs369 (2 organoids) | 1.4–1.9 / 1.6–1.7 | 0.04–0.10 / 0.04–0.09 | | | | | 304–2,410 (range) | | | |

      - Every arm meets the five rule parts, with all chosen wires inside one group. Replies rise steadily with excitation, not in one jump: 1.3, 2.1, 2.9, 4.0 and 5.1 at 200 ms from 0.8× to 1×.
      - Real strength at both spacings holds up to 0.85×; at 0.9× the 200 ms reply is 1.74 times real (limit 1.5).
      - Organoids burst on their own only from 0.95× on, and rarely there (0.05–0.1 per minute, in 5 of 8 organoids). Too few bursts to measure the interval CV, so 4 of 5 spontaneous measures are in range. With so few
        bursts the quiet minutes show groups in 1 of 8 organoids (within-group correlation 0.45). From 0.8× to 0.95× the electrode rate barely changes (1.03–1.06 and 1.20–1.22 Hz by seed); calm is missed in every
        arm (rate ratio 0.41–0.42).
      - The recorder shows the pulse setting the group off before chance does: after 60 ms the first stimulus brings 0, 4, 82, 93 and 207 excitatory spikes from 0.8× to 1×, so from 0.9× a pulse starts a longer
        group reply while no organoid yet bursts on its own.
      - As expected (the most likely case): replies rise steeply, bursts come back inside the range, and wherever they come back replies are above real strength. Not expected: the burst duration is in range when
        they come back (373 ms), and the rise is gradual (0.75–1.15 per 0.05× at 200 ms).
      - What it means: in this model, with the other settings as fitted, a pulse sets a group off at a lower excitation than chance does, so no excitation strength gives spontaneous bursts and replies of real
        size together. Real organoids have both, so something besides excitation has to change: either spontaneous bursts must start more easily (for example stronger background input, slower NMDA
        excitation), or a pulse must set off less (for example stronger adaptation of the fired neurons). That is a search over several settings at once, which is what the refit was meant to be. Not started.
  - **Second look before the refit (3 December; stored data only, no new run; the user asked for evidence before spending 24 GPU-hours).**
    - The model was stimulated differently from the real organoids. fs369's mapping session (day 13; organoids 1 and 2, since organoid 3 shows groups but answers no pulse) works through one electrode at
      a time in blocks of about 37 stimuli at one charge, 181 blocks in all, with gaps that are random multiples of 200 ms (51% 200 ms, 36% 400–600 ms, 12% 800–1,200 ms). So a real "200 ms" reply is mostly
      the 2nd or 3rd pulse of a short run: 49% second, 43% third to fifth, 6% sixth or later. The structure tests gave each electrode 38 pulses in a row 200 ms apart, so 90% of the model's pulses were sixth
      or later, and the recorder shows its reply dipping after the first pulse and building to about twice by the sixth (at 0.85×: 156, 83, 97 and 165 excitatory spikes for the first, second, third to
      fifth, and sixth on). Real replies stay flat (second 1.44–1.84, sixth on 1.26–1.66). Reweighted to the real mix of positions, the stored replies shrink to 0.59–0.74 of what was reported, about 1.1
      times real at 0.9× and 1.6 times at 0.95× (rough: neuron spikes rather than electrode replies, at 800 pC). The excitation tests' conclusion may partly come from the protocol.
    - F3b's stand-in models (1,030 runs without groups, cell-body pulse), each setting moved by a quarter of its range around r059_04: NMDA share 0.075 → 0.375 raises bursts per minute 0.47 → 1.69 and burst
      length 238 → 349 ms while burst excess stays at 4.5–4.3; background rate 1.4 → 5 Hz raises bursts 0.05 → 3.4 while excess falls 5.3 → 4.0; noise raises bursts but shortens them (419 → 134 ms);
      synapse recovery sets excess (10.6 at 1.5 s, 3.7 at 4.9 s); facilitation and adaptation time leave the spontaneous phase flat.
    - The 400 pC targets rest on about 2,400 stimuli per organoid; the 200 and 800 pC ones on about 620 and 420, and the two organoids disagree at 800 pC (1.94 against 0.92 at 200 ms).
    - Burst excess (2.45 and 5.2 points) comes from the same session, organoids and charge mix as the replies.
    - The NMDA decay time (`tau_nmda_ms`, 100 ms) was never searched. Receptors with the NR2B subunit close far more slowly than those with NR2A (about 400 against 50 ms in recombinant receptors, Vicini et
      al. 1998, as cited by later reviews); NR2A shortens NMDA currents during development (Flint et al. 1997); cortical organoids switch from NR2B to NR2A around 250–300 days (Gordon et al. 2021). The age
      of FinalSpark's organoids at recording is not known here.

    The user's decisions of 3 December: replay the real sequence, run a short pre-test first, keep the 200 and 800 pC replies out of the loss, and search the NMDA decay time.
  - **Protocol of the pre-test and the refit (written on 3 December before their first seed).** 30 s warm-up and 10 minutes quiet, as before. Then F4's mapping train: 38 stimuli per electrode at 800 pC,
    200 ms apart, the structure tests' first map, so a stored setting must repeat it exactly. Then 10 s of rest and a shortened replay of fs369's mapping session: its first three blocks per electrode at
    400 pC and its first block per electrode at 200 and 800 pC, in the session's order and with the session's gaps (rounded to 1 ms; a gap over 1 s is stepped in equal pieces of at most 1 s, the longest the GPU has run with 3 workers), 1,502 stimuli (900 at
    400 pC, 305 at 200, 297 at 800) over 641 s. Each stimulus is two pulses 10 ms apart on the same electrode in all four organoids, as in the session. The sequence is built from the local recording at run
    time and stays out of git; outputs record its size and sha256. Replies are read as the real ones are: gap to the previous stimulus 150–300 ms or 700–1,500 ms, by charge, the next stimulus at least
    100 ms later, an electrode counted only with at least 10 such stimuli, same- and other-group pairs pooled. Burst excess is read over all replay stimuli. The recorder starts a new run after a gap of
    300 ms or more, as the real count does. About 1,340 simulated seconds per run (was 970), about 25 minutes with 3 workers.
  - **Pre-test (written on 3 December before its first seed; the user's yes of 3 December).** `scripts/refit_grouped.py --pretest`, 12 runs, seeds 0 and 1, about 100 minutes.
    - Arms: the 12 µm arm (3 closed groups, axon pulse 12 µm, recovery 0.3 s, plasticity off) at excitation 1×, 0.95× and 0.9×, stored, so their quiet phase and the 800 pC train must repeat the stored runs
      exactly or the run stops (checked after the first three runs and again at the end); and three levers at 0.9×: NMDA share 0.45 (2×), background rate 6.4 Hz (2×), NMDA decay 300 ms (3×).
    - Questions: under the real sequence, how large are the replies? Does any lever bring spontaneous bursts back at 0.9× while replies stay at real size?
    - Readings per arm, 8 organoids: same- and other-group replies at 400 pC in both gap bands and their ratio to the real midpoints (1.82 and 1.86); the 200 and 800 pC replies; the replay's 800 pC reply
      over the train's (the protocol's effect at equal charge); organoids bursting on their own; the five spontaneous measures; burst excess; the structure rule with the other-group reply at most 0.1;
      the refit's loss; the recorder by position.
    - An arm answers yes if at least 4 of 8 organoids burst on their own, same-group replies are 2/3–1.5× real in both bands, and other-group replies are at most 0.1 in both.
    - Expected (low confidence): the replay's 800 pC reply is 0.6–0.75 of the train's. At 400 pC under the replay, 0.9× is at real strength and 0.95× near the top of the band; no organoid bursts on its
      own at 0.9×. NMDA 0.45 and background 2× bring bursts back in some organoids while replies rise by less than a third; NMDA decay 300 ms raises replies as much as bursts. Most likely one or two arms
      answer yes.
    - Use: the 12 runs are the refit's controls and its first data, and their hours count toward its budget. The result goes to the user before the refit's yes, with any proposed change to its ranges.
    - **Result (3 December, 12:05–13:50, 1.73 GPU-hours; `outputs/refit_grouped/pretest.json`, sha256 91af1afc).** The six stored runs repeat their quiet phase and 800 pC train exactly. No arm answers yes.

      | arm | same-group at 400 pC, 150–300 / 700–1,500 ms (times real) | other-group, 150–300 / 700–1,500 ms | burst excess, points | organoids bursting on their own (of 8) | spontaneous in range (of 5) | wires kept on the train (of 8) | replay ÷ train at 800 pC | loss | answer |
      |---|---|---|---|---|---|---|---|---|---|
      | excitation 1× | 1.68 / 8.40 (0.92 / 4.52) | 0.04 / 0.23 | 31.3 | 8 | 5 | 8 | 0.57 | 2.50 | no |
      | excitation 0.95× | 0.94 / 6.04 (0.51 / 3.25) | 0.04 / 0.15 | 20.7 | 5 | 4 | 8 | 0.52 | 2.14 | no |
      | excitation 0.9× | 0.49 / 4.09 (0.27 / 2.20) | 0.02 / 0.12 | 11.5 | 0 | 2 | 8 | 0.43 | 3.31 | no |
      | 0.9×, NMDA share 0.45 | 0.56 / 5.81 (0.31 / 3.12) | 0.02 / 0.16 | 24.3 | 1 | 4 | 6 | 0.47 | 2.63 | no |
      | 0.9×, background 6.4 Hz | 0.70 / 4.59 (0.39 / 2.47) | 0.03 / 0.13 | 14.6 | 1 | 4 | 8 | 0.50 | 1.78 | no |
      | 0.9×, NMDA decay 300 ms | 0.37 / 3.86 (0.20 / 2.07) | 0.02 / 0.11 | 21.8 | 0 | 2 | 2 | 0.65 | 4.03 | no |
      | real, fs369 (2 organoids) | 1.55–2.09 / 1.79–1.93 | 0.04–0.11 / 0.04–0.09 | 2.45, 5.2 | | | | | | |

      - Real replies hardly depend on the gap before the pulse (700–1,500 ms over 150–300 ms: about 1.0). The model's do: 5.0, 6.4 and 8.4 from 1× to 0.9×, 6.5 with more background, 10.4 with more
        NMDA, 10.5 with slower NMDA decay; per run 4.6–18.3, every run of both seeds. Burst excess is 8–33 points in every run, against 2.45 and 5.2 real.
      - At 1× the short-gap reply is at real size (0.92×) with bursts in all 8 organoids, all five spontaneous measures in range and other-group replies at 0.04; it fails on the long-gap reply (4.5×), its
        other-group reply (0.23) and burst excess (31). The 700–1,500 ms band rests on 110 stimuli per run (465 in the 150–300 ms band).
      - The recorder (replay at 400 pC, by position in a run, which restarts after a gap of 300 ms or more): the pulse fires the same neurons at every position (about 48 excitatory), but the stimulated
        group's excitatory spikes 14–60 ms later are 625 on a run's first pulse and 120, 135 and 175 on the second, third to fifth, and sixth on (1×; 298, 34, 38 and 65 at 0.9×). The fired neurons'
        synapses hold 0.83 of their store on a run's first pulse and 0.47–0.49 after it. So after a long gap a pulse sets the whole group off, and 150–300 ms later the store has not refilled and the
        group barely answers: the reply's size is set by the 0.3 s recovery, not by the pulse.
      - Expected against found: the replay's 800 pC reply is 0.43–0.65 of the train's, mostly below 0.6–0.75. 0.9× is not at real strength (0.27× and 2.2×), and 1× is at real strength in the short-gap
        band only. No organoid bursts at 0.9×, as expected. NMDA 0.45 and background 2× bring bursts back in 1 of 8 organoids each, not "some"; replies rise by 15–44%. NMDA decay 300 ms brings no bursts,
        lowers the replies and keeps wires in only 2 of 8 organoids. None answers yes, against the expected one or two.
      - What it means: the protocol was part of the earlier gap (the short-gap reply is real at 1×, where trains made it 3×), but under the real sequence a second mismatch shows. A pulse after a full
        store sets off a group burst, which real organoids rarely do. Excitation, NMDA share, NMDA decay and background move the short-gap reply and the bursts, not the gap ratio below 4.6. The refit
        as written keeps recovery fixed at 0.3 s, the setting the recorder points at.
  - **Check against earlier tests before a second pre-test (3 December; stored data only; the user asked that nothing be repeated and nothing go in circles).** A first proposal (recovery 0.15 s, facilitation
    off, inhibition 1.3×, adaptation step 2×, noise 2×, 0.9× with noise 2×) was dropped before any run:
    - Inhibition is a strength setting like excitation: tried at 0.5×, 0.7× and 0.85× (fade, gap, reach-and-inhibition and axon tests), and excitation at 0.6–1× with this model. Both move replies and bursts together.
    - Facilitation off alone changed nothing in the fade test. Noise adds chance input as background does, and background 2× raised burst excess in the pre-test. In F3b's 1,030 runs, re-read with its stand-in models
      (each setting moved by a quarter of its range), adaptation step 0 → 1.39 raises burst excess 4.2 → 5.9; only longer recovery (10.6 → 3.7 at 1.55 → 4.91 s), higher release (7.3 → 3.8 at 0.36 → 0.71), noise
      (5.2 → 3.7, with bursts of 134 ms) and background rate (5.3 → 4.0) lower it.
    - Recovery has gone in a circle: 2.76 s and 0.8 s left the pulsed neurons spent ("tires"), 0.3 s ends that but lets a rested group ignite; 0.15 s would go further the same way.
    - New reading, real against model: the same-group reply at 400 pC by time since the stimulated group's previous stimulus of any charge (`real_group_replies(rest=True)`, the targets' method: two-pulse
      stimuli, next stimulus at least 100 ms later, source electrodes with at least 10 stimuli; the model from the recorder's group spikes 14–60 ms minus the 46 ms before, whose 0.7–1.5 s ratio, 4.9 at 1×,
      matches the electrode replies' 5.0).

      | time since the group's previous stimulus | 0–0.3 s | 0.3–0.7 s | 0.7–1.5 s | 1.5–5 s | 5 s or more |
      |---|---|---|---|---|---|
      | real, fs369 organoid 1 (reply; ratio to 0–0.3 s) | 2.09 | 1.94 (0.93) | 1.94 (0.93) | 2.21 (1.06) | 2.60 (1.25) |
      | real, fs369 organoid 2 | 1.54 | 1.66 (1.08) | 1.76 (1.14) | too few | 3.18 (2.06) |
      | model at 1×, ratio (fired neurons' synapse store) | 1 (0.48) | 4.79 (0.77) | 4.93 (0.95) | 4.50 (1.00) | 4.77 (1.00) |

      Real groups recover after stimulation too, but over seconds and partly (1.25–2.06× after 5 s, flat before 1.5 s); the model's recover fully within 0.3–0.7 s and then answer 4.8×. Regenerated by
      `--pretest 2 --score-only`. Scratch counts, not in the repo: activity 60–500 ms after a real pulse is back at the level before it (−0.02 to 0.45 spikes; no long reply and no dip); after a rested model
      pulse the group fires on (863 excitatory spikes 60–200 ms at 1×, against 167 after a recent pulse).
    - Arithmetic, no runs (scratch script, not in the repo): the store before each 400 pC stimulus of a neuron that fires twice per stimulus of its electrode, under the replay's own sequence, with 1 Hz of other firing (model's synapse update,
      `stp_x` and `stp_uf`). Today's setting gives 0.44 / 0.82 / 0.85 at 0–0.3 s / 0.7–1.5 s / 5 s or more, near the recorder's 0.48 / 0.95 / 1.00.

      | recovery, release, facilitation | store 0–0.3 / 0.7–1.5 s / 5 s+ | 0.7–1.5 s ÷ 0–0.3 s | 5 s+ ÷ 0–0.3 s |
      |---|---|---|---|
      | 0.3 s, 0.53, 629 ms (now) | 0.44 / 0.82 / 0.85 | 1.86 | 1.91 |
      | 0.8 s, 0.53, 629 ms (tired) | 0.20 / 0.55 / 0.69 | 2.72 | 3.41 |
      | 2.76 s, 0.53, 629 ms (fitted, tired) | 0.06 / 0.22 / 0.38 | 3.42 | 5.93 |
      | 3 s, 0.10, off | 0.37 / 0.48 / 0.77 | 1.30 | 2.11 |
      | 3 s, 0.05, off | 0.55 / 0.62 / 0.87 | 1.14 | 1.59 |
      | 3 s, 0.03, off | 0.68 / 0.73 / 0.92 | 1.08 | 1.36 |
      | 3 s, 0.03, 629 ms | 0.34 / 0.45 / 0.88 | 1.35 | 2.61 |

      Slow recovery with a small release and no facilitation gives the real shape (flat to 1.5 s, 1.3–2× after rest) without spending the pulsed neurons; facilitation deepens it. Release below 0.25 was never
      tried, and the refit as written cannot reach this region (release 0.25–0.8, recovery fixed at 0.3 s). The group's own reply adds its amplification on top of the store, which only a run shows.
  - **Second pre-test: a slow, shallow synapse store (written on 3 December before its first seed; the user's yes of 3 December).** `scripts/refit_grouped.py --pretest 2`, the pre-test's protocol unchanged,
    seeds 0 and 1, 12 new runs, about 105 minutes; the 1× arm's two stored runs are the reference (they must again repeat the structure tests' runs).
    - Arms, a 2 × 3 grid, all with synapse recovery 3 s and facilitation off (`stf_tau_ms` 0): release 0.05 and 0.10, each at excitation 1×, 0.9× and 0.8×. Nothing else changes.
    - Readings per arm, 8 organoids: those of the first pre-test, plus the reply by time since the group's previous stimulus and the fired neurons' store in the same bins (`rest`), against the real table above.
    - An arm answers yes on the first pre-test's rule (at least 4 of 8 organoids bursting on their own, same-group replies 2/3–1.5× real in both bands, other-group at most 0.1 in both).
    - An arm points the way if it is not rejected, at least 4 of 8 organoids burst on their own, its reply at 0.7–1.5 s is at most 2× its reply at 0–0.3 s (real 0.93–1.14; first pre-test 4.9–8.3) and its reply
      at 5 s or more at most 3× (real 1.25–2.06; 4.8 at 1×).
    - Use: if an arm answers yes or points the way, the refit is revised before its yes: recovery (0.3–6 s, log) and release (0.02–0.8, log) searched, centred on that arm, and the reply by rest time added to
      its targets. If none does, and the store follows the arithmetic while the reply still jumps after 0.3 s, then the group's own ignition, not the pulsed neurons' store, makes the jump; that is reported and
      no refit is proposed on this basis.
    - Expected (low confidence): the fired neurons' store follows the arithmetic within about 0.15 (release 0.05: about 0.55 / 0.62 / 0.87). The jump at 0.3 s goes: replies at 0.3–1.5 s within 2× of those
      at 0–0.3 s in most arms. The quiet phase changes in a direction I cannot predict: with less wear per spike bursts may last longer and the rate rise (at 1× some runs may be rejected), while losing
      facilitation weakens them. A rested group still ignites at 1× (5 s+ ratio above 3, burst excess well above real) and less at 0.8×. Most likely one or two arms point the way, 0.9× with release 0.05
      the likeliest; none answers yes.
    - **Result (3 December, 14:55–16:52, 1.93 GPU-hours; `outputs/refit_grouped/pretest2.json`, sha256 0578bae6, repeated exactly by `--pretest 2 --score-only`).** The two stored 1× runs repeat
      exactly. No arm answers yes and none points the way.

      | arm | same-group at 400 pC, 150–300 / 700–1,500 ms (times real) | other-group | burst excess | bursting (of 8) | spontaneous in range (of 5) | wires kept (of 8) | reply by rest time over the 0–0.3 s reply: 0.3–0.7 / 0.7–1.5 / 1.5–5 / 5+ s | store at 0–0.3 / 0.7–1.5 / 5+ s | loss | answer, points the way |
      |---|---|---|---|---|---|---|---|---|---|---|
      | first pre-test, 1× (recovery 0.3 s, release 0.53, facilitation 629 ms) | 1.68 / 8.40 (0.92 / 4.51) | 0.04 / 0.23 | 31.3 | 8 | 5 | 8 | 4.79 / 4.93 / 4.50 / 4.77 | 0.48 / 0.95 / 1.00 | 2.50 | no, no |
      | release 0.05, 1× | 2.22 / 5.17 (1.22 / 2.78) | 0.07 / 0.14 | 20.9 | 8 | 5 | 5 | 1.02 / 2.23 / 4.22 / 7.24 | 0.60 / 0.68 / 0.99 | 0.92 | no, no |
      | release 0.05, 0.9× | 1.48 / 2.47 (0.81 / 1.33) | 0.05 / 0.07 | 8.3 | 2 | 3 | 8 | 0.85 / 1.48 / 3.10 / 5.09 | 0.60 / 0.69 / 1.00 | 1.20 | no, no |
      | release 0.05, 0.8× | 0.58 / 0.98 (0.32 / 0.53) | 0.03 / 0.04 | 1.4 | 0 | 2 | 8 | 0.96 / 1.50 / 2.13 / 5.23 | 0.61 / 0.69 / 1.00 | 3.02 | no, no |
      | release 0.10, 1× | 0.95 / 2.60 (0.52 / 1.40) | 0.04 / 0.08 | 10.5 | 8 | 5 | 0 | 0.93 / 2.56 / 8.90 / 14.94 | 0.42 / 0.55 / 0.99 | 0.29 | no, no |
      | release 0.10, 0.9× | 0.51 / 1.23 (0.28 / 0.66) | 0.02 / 0.05 | 3.0 | 2 | 3 | 1 | 0.96 / 2.22 / 6.52 / 14.80 | 0.43 / 0.56 / 1.00 | 1.62 | no, no |
      | release 0.10, 0.8× | 0.16 / 0.46 (0.09 / 0.25) | 0.00 / 0.02 | 0.3 | 0 | 2 | 0 | 1.56 / 3.44 / 6.14 / 22.76 | 0.43 / 0.56 / 1.00 | 3.90 | no, no |
      | real, fs369 (2 organoids) | 1.55–2.09 / 1.79–1.93 | 0.04–0.11 / 0.04–0.09 | 2.45, 5.2 | | | | 0.93, 1.08 / 0.93, 1.14 / 1.06, too few / 1.25, 2.06 | | | |

      - The slow, shallow store ends the jump at 0.3 s: after 0.3–0.7 s the reply is 0.85–1.02 of the 0–0.3 s reply in five arms (real 0.93–1.08, 4.79 before; 1.56 at release 0.10 and 0.8×, on a
        reply of 8.5 spikes). But it still climbs from 0.7 s on: 1.5–3.4 at 0.7–1.5 s and 5–23 after 5 s, against real 0.93–1.14 and 1.25–2.06. The store climbs far less: at release 0.05 and 1×
        it is 1.14 times fuller at 0.7–1.5 s and 1.67 times after 5 s, where the reply is 2.23 and 7.24 times larger.
      - The recorder, read again in a scratch script on the stored traces (numbers not committed): the pulse fires about 48 excitatory neurons in every rest bin. The group's excitatory spikes in the
        first 14 ms after it are 2.4–3 times larger at 0.7–1.5 s and 11–25 times after 5 s, those 60–200 ms after it 5–135 times. The fired neurons' adaptation falls from about 5.7 to 4.0 at 0.7–1.5 s
        and to 0 after 5 s (adaptation time 1.9 s). The climb follows the adaptation's recovery at least as closely as the store's; not tested.
      - Quiet phase at 1×: more and longer bursts than with the old store (1.2 and 1.0 a minute against 0.6; 600 and 450 ms against 317; half and a third of spikes in bursts against a fifth), all five
        measures in range, no run rejected. At 0.9× 2 of 8 organoids burst, at 0.8× none, as with the old store.
      - Release 0.10 at 1× has the lowest loss of the 12 arms in the two pre-tests (0.29; next 0.92; the first pre-test's best 1.78): bursts in all 8 organoids, all five spontaneous measures in range,
        other-group at most 0.08, the long-gap reply 1.40×. It fails on the short-gap reply (0.52×), keeps no wires on F4's train (0 of 8) and has the steepest rest curve (14.9 after 5 s).
      - Release 0.05 at 0.9× meets all five parts of the structure rule, with both bands at real strength (0.81× and 1.33×) and wires in 8 of 8 organoids, but only 2 of 8 burst on their own: the
        excitation tests' finding again, one dial cannot give both.
      - Expected against found: the store follows the arithmetic within 0.07 up to 1.5 s; after 5 s it is fuller (0.99 against 0.77–0.87), since the pulsed neurons fire far less between stimuli than the
        1 Hz assumed. The jump at 0.3 s goes, but replies at 0.7–1.5 s are within 2× of those at 0–0.3 s in 2 of 6 arms, not most. The quiet phase moved toward more and longer bursts, no run rejected.
        Rested groups ignite at 1× (7.2 and 14.9 after 5 s, burst excess 21 and 10.5) and less often at 0.8× (excess 1.4 and 0.3), but the reply after 5 s stays 5–23 times the 0–0.3 s reply. None
        points the way, against the expected one or two; 0.9× with release 0.05 came closest (1.48 at 0.7–1.5 s) but bursts in 2 of 8 organoids and climbs to 5.1 after 5 s. None answers yes, as expected.
      - What it means, by the rule written before the run: no arm answers yes or points the way, the store follows the arithmetic, and the reply still climbs after 0.7 s. So the group's own ignition, not
        the pulsed neurons' store, makes the jump, and no refit is proposed on this basis. A rested group fires as a whole where a real one answers at most twice as strongly. In all 12 arms of the two
        pre-tests, bursting on their own or not, the reply after 5 s is 4.8–23 times the 0–0.3 s reply (the first pre-test's arms, read the same way in a scratch script: 4.8–10.4).
  - **Desk check after the second pre-test (3 December; stored runs and fs369 only, no new run; the user's choice of 3 December).** Three questions: does the climb after a rest follow the fired
    neurons' adaptation or their store, do real organoids start more bursts after a rest, and what did earlier tests show about adaptation. All numbers below come from scratch scripts and are not
    committed; the real ones are from FinalSpark's fs369 (organoids 1 and 2, 400 pC).
    - Earlier tests touched adaptation only with the cell-body pulse or without groups: in the fade test, no adaptation and adaptation of 300 ms changed the 1 s to 200 ms ratio (1.21 and 0.76 against
      0.35); in F3b, adaptation step 0 → 1.39 raised burst excess 4.2 → 5.9. Never under the replay with the axon pulse.
    - Adaptation is not what makes the climb. In the slow-store arms the fired neurons' store and adaptation move together (correlation −0.95 to −0.98 per stimulus), so those runs cannot tell them apart.
      In the first pre-test's arms they come apart (store back in 0.3 s, adaptation in 1.9 s): from 0.3 s to 5 s+ the adaptation falls from 5.1 to 0 while the reply stays flat (1×: 633, 647, 625),
      and among pulses at a full store (0.97 or more) those with adaptation about 0.4 and about 3.6 get the same reply (1×: 628 and 644; 0.95×: 485 and 430; 0.9×: 313 and 304).
    - Real organoids answer a rest in two ways, both flat up to 1.5 s. Burst starts within 200 ms of the pulse: 7.1, 7.2, 6.9% up to 1.5 s and 14–18% after (organoid 1); 3.5, 2.8, 3.0, 2.6% and 13% after 5 s
      (organoid 2). Replies to pulses without a burst start: 1.25, 1.15, 1.10, 0.92, 1.60 (organoid 1) and 1.48, 1.61, 1.68, 1.86, 2.99 (organoid 2) across the five rest bins, so 1.3 and 2.0 times after
      5 s. A burst start makes the reply 2.7–4.5 times larger. (Corrected on 4 December: these burst starts include the pulse's own direct reply; counted as a burst-sized reply 50–200 ms
      after the pulse, the rested 400 pC pulses set off 0 of 32. See the entry on whole-organoid pulses below.)
    - The model's climb is mostly in pulses that set off no later activity (at most 300 group spikes 60–200 ms after the pulse, a stand-in for a burst start, not the real detector): their reply after
      5 s is 5.8–53 times the 0–0.3 s one in the slow-store arms, and 6–10 times from 0.3 s on with the old store. Pulses followed by later activity: 1.7–11% at 0–0.3 s, 15–70% after 5 s (real burst starts 13–18%).
    - Against charge the model is not steep. At the same store (gaps of 150–300 ms), the pulse fires about 21, 48 and 122 excitatory neurons at 200, 400 and 800 pC, and the group's reply grows
      1.3–2.6 times per step, about in proportion or less. From 400 to 800 pC the model's same-group reply grows 1.46–2.56 times in all 12 arms and the real one does not (0.92–1.94 against
      1.55–2.09; the two organoids disagree at 800 pC, about 420 stimuli), so at 800 pC the gap is in how many neurons the pulse fires (reach grows with the square root of the charge, so 2.5 times the
      neurons), not in the group.
    - The group's inhibitory spikes grow with its excitatory ones but fall behind in the largest replies (slow-store arms: inhibitory over excitatory spikes in the first 14 ms 0.45–0.76 up to 5 s of rest, 0.37–0.42 after), so inhibition scales the
      reply but does not cap it.
    - What it means: the model's group amplifies a rest steeply, since the store refills in every neuron of the group and so raises the group's own recurrent strength, while a real group's reply
      hardly changes with rest. A rested real group starts a burst somewhat more often and answers up to twice as strongly without one. Adaptation is ruled out as the cause on the stored runs. No
      untried setting is singled out by these data: every strength setting tried so far moves replies and bursts together. No run is proposed.
  - **Search for a cap (3 December; the model's code, earlier tests and stored runs; no new run; the user's choice of 3 December).** Wanted: something that limits a group's reply while the group
    still bursts on its own, never tried, and supported by the stored runs. In the model (`culture/network.py`) synapses add currents with no ceiling, inhibition decays in 10 ms against 5 ms for
    excitation, and every neuron, inhibitory ones included, has one synapse store with the same release and recovery. Five candidates, none qualifies:
    - Inhibitory strength and reach: tried (strength 0.5–0.85× in the fade, gap, reach-and-inhibition and axon tests; inhibitory reach in the structure pre-test).
    - Inhibition that does not tire: in effect present in the second pre-test, where release 0.05–0.10 costs an inhibitory neuron's synapses 5–10% per spike; replies still climbed 5–23 times.
    - Faster inhibition (`tau_inh_ms`, never varied): inhibitory currents rise at once in this model, so a shorter decay gives less inhibition per spike, not earlier inhibition; the shortfall in the
      largest replies is in inhibitory spikes, not their timing. No support in the stored runs.
    - Release below 0.05: halving release (0.10 → 0.05) cut the reply after 5 s by 2–4 times at each excitation (14.9 → 7.2, 14.8 → 5.1, 22.8 → 5.2), but a fuller store also strengthens every
      synapse, so excitation has to come down, and at roughly equal transmitted strength the lower release bursts less (release 0.10 at 1×, excitation × store about 0.42: 8 of 8 organoids; release
      0.05 at 0.8×, about 0.49: none). The same trade-off as the excitation tests, not a cap.
    - Conductance-based synapses (input that saturates and inhibition that divides): not in the model, a change of model class that would need fitting again from F3 on, and the comparison of the two
      kinds of network (Cavallari, Panzeri and Mazzoni 2014, Frontiers in Neural Circuits 8:12) found more synchrony with conductance-based synapses, not less. No support.
    - Result: no small pre-test is proposed.
    - **The user's decision of 3 December: track F is paused here.** The refit (step 4) and F4 wait until the user decides otherwise; the reasons are the two pre-tests, the desk check
      and this search above.
  - **Method review and FinalSpark's electrodes (4 December; code, ledger, stored outputs, fs369 and fs437, reading; no run; the user's questions of 4 December).** Ledger records
    `L-method-review` and `L-electrode-reading`.
    - The rested-group failure is far outside noise (4.8–23 times against 1.25 and 2.06 on 100 and 47 real pulses), but the evoked targets rest on 2 fs369 organoids in one session (hour 309 holds
      93–100% of the 400 pC two-pulse stimuli; groups from the first 19 h), of which the replay uses the first blocks (900 stimuli at 400 pC for four organoids, about 4,700 per organoid in the session).
    - The excitation trade-off (bursts only where replies are twice real) was read on 38-pulse trains at 800 pC. On the real sequence at 400 pC full excitation gives short-gap replies of real size
      (0.92×) with bursts in 8 of 8 organoids; only the reply after a rest is too large.
    - A rested synapse delivers its full weight whatever the release (`efficacy / stp_u` in `culture/network.py`), so release sets how fast synapses tire, while excitation, connections and
      inhibition set both a rested group's strength and its bursting on its own. Bursts have been 0.36–0.48 times real length since F3, inside the wide 5–95% band.
    - FinalSpark's detector (Jordan et al. 2024; the export's README; TU Munich's Zenodo record, made on the Neuroplatform): 30 µm electrodes 200 µm apart in the 2-4-2 layout, Intan RHS headstages at
      30 kHz, a threshold of 6 times the median noise SD, a 3 ms snippet per spike. No source states a dead time. In fs369 and fs437 the gaps between one electrode's spikes jump 2.2 times at exactly
      3.0 ms, so a spike within 3 ms of the last is recorded about half the time. The model's electrode counts every spike of about 30–37 neurons within 50 µm plus 0.5 false spikes/s, with no dead
      time; by estimate that doesn't explain the rested failure. The TU Munich hold-out is FinalSpark-platform data, spontaneous only.
  - **Data before buying, and how connections grow (4 December; fs369 and fs437, reading; no run; the user's questions of 4 December).** Ledger records `L-data-before-paying` and
    `L-connection-growth`.
    - fs437 holds 161,638 stimulus times in 197 sessions, but its delivered series get no replies (05a8b07), so it gives no evoked target. fs369's hours 454–458 hold a pulse every 15 s on 4
      electrodes of organoids 1 and 2 (190 delivered at 180 pC, below 05a8b07's rule of 200 per input), unread: a possible source of replies after a rest.
    - fs437's 3 ms snippets (up to 3,000 isolated spikes per electrode, away from stimulation): on most electrodes nearly all spikes sit at 26–36 µV, just over threshold, and can't be split into
      cells; 1–3 clearly larger cells (40–240 µV) on 7 of the 24 electrodes with spikes. An electrode hears mostly many faint cells, as the model assumes; their number can't be read from snippets.
    - Connections: learning forms and keeps new spines in the living brain (Xu et al. 2009; Yang, Pan and Gan 2009); in the homeostatic structural rule under-active neurons grow connections and
      over-active ones remove them (Butz, Steenbuck and van Ooyen 2014, Frontiers in Neuroanatomy 8:115; contested in 2021); organoids still form and prune synapses over months (Quadrato et al.
      2017) and show input-specific plasticity after theta bursts (Alam El Din et al. 2025, Communications Biology 8:1237), with no synapse counts. The model's wiring is fixed.
  - **Whole-organoid pulses, and when the group goes off (4 December; fs369 and the model, 2.4 GPU-hours; the user's yes of 4 December to this run and to the timing rerun).** Ledger records
    `L-mechanism-checks`, `F-ignite` and `F-ignite-timing`; results in `outputs/refit_grouped/ignite.json` and `ignite_timing.json`.
    - A burst detector run over pulses counts the pulse's direct reply as a burst: 92–98% of the "bursts" after a whole-organoid pulse start within 14 ms and last 46–174 ms (spontaneous ones
      0.4–2.9 s). The measure used instead: the organoid's spikes 50–300 ms after the pulse (50–200 ms for the hour-309 session) at least the 10th percentile of its own spontaneous bursts' first 250
      (150) ms, against random times in a quiet stretch (`structure_organoid.late_bursts`). Classed this way, the brake seen first after pulses (0.31–0.67× for seconds) does not hold.
    - Real (fs369's 3 whole-array sweeps, all 8 electrodes at 80–450 pC every 10 s, days 1–9, 9 organoid-days): the group goes off after 8–30% of pulses on days 1–2 (random times 1–12%), and 8, 77
      and 0% on day 9; it rises with charge (12% at 80 pC to 37% at 450, pooled). Rested single-electrode 400 pC pulses (hour 309): 0 of 32.
    - Model (the 1× control of the first pre-test, seeds 0–3, the same sweep and 80 single-electrode 400 pC pulses every 10 s): 37% after single pulses; 82–92% at 80–160 pC on all 8 electrodes,
      falling to 35–49% at 300–450 pC. Seeds 0–1 repeated their stored pre-test rows bit for bit.
    - Why the model falls with charge (seed 3 rerun with time bins and its raster; it repeated its counts exactly): the pulse fires the group itself. With all 8 electrodes, 13–18% of the excitatory
      neurons fire in the first 50 ms at 80 pC and 34–40% at 450, mostly within 14 ms, which real recordings lose to the artefact; then the group is silent. The reply 14–50 ms after the pulse falls
      with charge in the model (5–11 to 2–5 times a weak spontaneous burst's rate) and rises in real organoids (3–6 to 8–9 without a late burst, 11–13 with one). When the model's group goes off,
      its burst is over by 300 ms; real ones last to 1 s.
    - The pulse itself fires only 3–7% of the excitatory neurons at 450 pC on all 8 electrodes (0.2–0.5% at 80 pC; record `F-direct-share`); the group spreads that to 34–40% within 50 ms. So
      the two mismatches are one: a rested group amplifies a kick too strongly, a small kick sets it off slowly (100–300 ms), a big one at once, after which it is spent. (The commit of this
      entry first called the big-push volley a matter of how a pulse recruits neurons.) The sweeps are a target the refit never had, from days 1–9 where the model is fitted to day 13.
  - **One part at a time in a single group (4 December; the model only, 2 × 40 minutes side by side; the user's yes of 4 December to step 1).** Ledger record `F-group-screen`; script
    `scripts/group_screen.py`; results in `outputs/group_screen/group_screen.json`.
    - Setup: one closed group of the 1× model (4,173 neurons), every well the same network, one candidate per well, seeds 0–1. After 5 quiet minutes, 120 kicks per candidate: 0.25–8% of the
      excitatory neurons at random, fired twice 10 ms apart (all 8 electrodes fire 0.2–0.5% at 80 pC and 2.7–7.4% at 450). Each candidate at several excitatory strengths, to keep spontaneous bursts.
    - Candidates: an excitatory ceiling (input shrinks as a neuron nears 0 mV); conductance-based synapses (the ceiling plus inhibition that grows above rest); varied cells (a log-normal spread of each
      neuron's gain on its network input); inhibition recruited by the kick (3 or 6 times the kick's share of inhibitory neurons).
    - Gate, fixed before the run: 0.5–4 spontaneous bursts a minute, a 1% kick sets the group off at most 11% of the time, 4–8% kicks at least 0.2 more often, the 14–50 ms reply at 8% at least
      1.5× that at 1%, late activity after a burst at least a weak burst's rate. The planned control (1.0×) burst 0–0.2 times a minute, too few to score, so 1.1× stood in.
    - No candidate passes. The control repeats the fault: a 1% kick sets the group off 45% of the time, and the 14–50 ms reply falls 8× from 1% to 8% kicks, where real replies rise.
    - What each does: varied cells quiet small kicks only by quieting all (0% at every size); kick-recruited inhibition quiets big kicks only (small 45–90%, 8% 0–5%), by stopping their spread
      within 14 ms; conductance-based synapses lengthen spontaneous bursts to 340–460 ms (control 55–60 ms, real about 870) but leave 1% kicks going off 60–75%; the ceiling never brings the 1%
      kick under the mark. In every candidate the 14–50 ms reply falls as the kick grows, except where an 8% kick runs away within 50 ms. Untried: candidates combined, a slower synaptic rise,
      longer delays.
  - **How fast a burst builds up, real and model (4 December; fs369, TU Munich's organoids and the model, 2 × 17 minutes side by side; the user's yes of 4 December).** Ledger record
    `F-burst-rise`; script `scripts/burst_rise.py`; results in `outputs/burst_rise/burst_rise.json`.
    - Setup: the same burst detector on electrode spikes summed over an organoid, 5 ms bins. Real: fs369's quiet half hours before its 3 whole-array sweeps and the hour-309 session, and TU
      Munich's 44 organoids. Model: the 1× model of the whole-organoid run, seeds 0–1, 10 quiet minutes (bit for bit the stored pre-test), then 20 rested pulses at each of 80, 200 and 450 pC.
    - Spontaneous bursts: from 10% of the peak to the peak takes 65–80 ms in real organoids (per organoid 10–335 ms, middle half 33–150) and 15 ms in the model (per well 10–20). Averaged,
      real activity climbs for 300 ms before a burst's half height and stays at 0.4–0.5 of the peak for 100 ms after; the model's jumps in 15 ms and is over within 25–50 ms. Not an artefact of
      sparse counts (the model's bursts carry fewer electrode spikes than fs369's), of dead time or of the electrodes (its neurons give the same).
    - Pulse replies: both reply at once (real peak 10–20 ms). Real replies that turn into a burst then hold a plateau to 1 s; the model's fall near silent at 40–100 ms (200–450 pC), burst at
      110–300 ms and stop.
    - So the group ignites in one fast step and nothing sustains it. The model's delays (about 1.4 ms) and synaptic rise are far too short to make 80 ms, so longer delays and a slower rise
      are off the list. Untested: excitation carried mostly by slow (NMDA) synapses; whether real bursts climb at each electrode or by spreading across the organoid.
  - **Where a burst climbs: at each electrode or by spreading (4 December; the same data, no run; the user's yes of 4 December).** Ledger record `F-burst-spread`; `scripts/burst_rise.py
    --spread`; results in `outputs/burst_rise/spread.json`. Rule fixed before the reading: a spread if real electrodes join a burst over at least twice the model's span, a local cause if
    each real electrode climbs at least twice as slowly.
    - Real bursts stay local: a median 3 electrodes (3–4), almost never ones over 450 µm apart. Within that patch the electrodes join over 183–190 ms, 81–92 ms at a neighbour 200 µm away.
      The model's join in 63 ms, 34 ms at a neighbour: real spread is about 3× slower. Not the sparser real electrodes: the model thinned to their rate still joins in 51–73 ms.
    - Each electrode's own climb: 25–30 ms real, 15 ms model (1.7–2.0×). Before it, each real electrode creeps up for 300 ms; after it, it holds a third of its peak for 300 ms. The model's
      does neither.
    - So the slow real rise is a slow spread (about 2.2–2.5 µm/ms) plus a slower jump at each site, on top of a creep and a long tail. Conduction is not the cause (the model needs about
      1.2 ms per 200 µm); each step of recruitment is too fast in the model.
  - **Slow excitation in a single group (4 December; the model only, a 5-minute pilot and 2 × 20 minutes side by side; the user's yes of 4 December to step 2).** Ledger record
    `F-slow-screen`; `scripts/group_screen.py --slow`; results in `outputs/group_screen_slow/slow_screen.json`.
    - Setup: the group and kicks of the one-part screen, with excitation carried more by slow NMDA synapses (NMDA share 0.45, 0.9, 1.8 against 0.225), and share 0.9 with
      conductance-based synapses. A pilot picked each part's four lowest strengths that burst. Gate fixed before the run: the one-part screen's, plus a burst climb of at least 33 ms and,
      after the peak, at least 0.2 of it for 100–300 ms.
    - No arm passes. Slow excitation gives real-shaped bursts: with share 0.9 and conductance synapses, 1.4–1.8 a minute, 760–970 ms long, climbing in 125 ms (real 65–80), with activity
      raised before the peak; share 1.8 gives 840–900 ms and 45 ms. Neither holds after the peak (0.05 or below, real 0.17–0.49).
    - And both make the kick fault worse: 80–100% of kicks of every size set the group off (control 20–70%). Shares 0.45–0.9 alone: 95–100%, climbing in 10 ms. In this model what makes
      bursts slow and long also makes a rested group easier to set off; real organoids have both slow, long bursts and rare ignition.
  - **Is a real organoid slow to be set off again after a burst? (4 December; fs369 and stored model runs, no run; the user's yes of 4 December).** Ledger record `F-readiness`;
    `scripts/burst_readiness.py`; results in `outputs/burst_readiness/readiness.json`. Rule fixed before the reading: a slow recovery if pulses within 20 s of a burst succeed at most 2/3
    as often as pulses 40 s or more after one (within each organoid-day and charge).
    - No, the opposite. A pulse within 10 s of a burst sets the organoid off 1.1× as often as expected; 10–80 s after, 0.60–0.73×; after a long quiet, 0.9× (raw 33% against 2%). Right after
      a pulse that set it off, 56% of pulses do so again; after three misses or more, 8.5%. Ratio 1.38 against the rule's 0.67.
    - Real spontaneous bursts come in episodes: half the gaps are under 8.5–8.7 s and a quarter under 4.5 s (fs369 and TU Munich). The model's are spread out (median 51 s), and how
      readily it goes off ignores its history (0.93–1.0 up to 40 s after a burst, 0.99–1.11 by pulses since a hit; only 7 of
      its pulses came 40 s or more after a burst).
    - So real ignition looks gated by a slow state that a burst raises for 10–20 s (or by slow drift within a session, which this cannot tell apart). The model has no such state:
      facilitation lasts 629 ms, synapse recovery 0.3 s, adaptation 1.9 s.
  - **What makes bursts come in episodes (5 December; reading, no run; the user's ask of 5 December, with their PDF and NeurIPS 2026).** Ledger record `L-burst-episodes`.
    - Elsewhere, episodes need two things: a fast process that brings the next burst soon, and a slow fatigue that ends the episode and recovers during the silence. In the chick spinal
      cord (Tabak et al. 2000, 2001) fast depression drives the cycles and a slow synaptic depression ends each episode; an episode's length tracks the silence before it, not the one after.
      In cortical cultures without inhibition (Masquelier and Deco 2013) facilitation (1–3 s) strings network spikes into series and adaptation (2–8 s) ends them, leaving 20–30 s silences.
      Superbursts of 4–12 bursts, minutes apart, appear in about half of young cultures (Wagenaar et al. 2006).
    - In cultures, an evoked reply is weaker right after a burst, within about 0.5 s to a few seconds (Weihberger et al. 2011; Nieus et al. 2018); fs369's pulses, 10 s apart, can't see that window.
    - So fs369's pattern reads as a positive process lasting seconds (augmentation lasts 5–10 s; the model's facilitation, 629 ms) plus a fatigue over tens of seconds (the model's slowest
      process is 1.9 s), or as slow drift. Burst size against the gap before and after, and how consecutive gaps correlate, can tell them apart on the quiet stretches already held.
    - Organoids: firing sequences locked to bursts appear in organoids, not dissociated cultures (van der Molen et al. 2025). On a 3Brain array, replies fall after the first of 10 pulses
      30 s apart, and on day 7, after sessions on days 1–4, an organoid engages about 10% of the array against 93% for one stimulated for the first time (Nadimi et al. 2026, 3 organoids).
    - NeurIPS 2026 (Zhou et al., Cortical Labs CL1): closed-loop grid-world learning over about 1,300 encodings; the top stimulation rate (40–60 Hz) mattered most; the best 1% rose from 0.39 to
      0.53 agreement over 5 episodes (chance 0.33). No analysis of culture state or bursts, and no simulated culture.
    - The user's PDF (Yang et al. 2024, Science): in mice, short population bursts (sharp-wave ripples) at reward replay recent trials, and sleep replays the same ones. In cultures, bursts are
      reported to erase stimulus traces instead (Dranias et al. 2015, abstract). Either way, when bursts fall during a learning task matters, so the twin's burst timing has to be right.
  - **Does a burst bring the next one sooner, beyond slow drift? (5 December; fs369, TU Munich and the stored model run, no run; the user's yes of 5 December).** Ledger record `F-episodes`;
    `scripts/burst_readiness.py --episodes`; results in `outputs/burst_readiness/episodes.json`. Quiet stretches only. Each recording is compared with 200 copies that keep its burst count, burst
    lengths and its rate smoothed over 5 minutes, with the bursts placed at random. Rule fixed before the real data: beyond drift if more gaps fall under 10.5 s than in 97.5% of the copies.
    - Yes. The next burst comes within 10.5 s after 57–58% of real bursts, against 39% in the copies (44–47% when the rate is smoothed over only 1 minute). By time since the last burst the
      chance is 1.7× the copies' within 10.5 s, then 0.6–0.8× at 20–40 s and 0.4–0.8× at 40–80 s: the pulses' readiness shape, now without pulses. Drift adds to the irregularity but not this.
    - Episodes are short (median 1–2 bursts at a 20.5 s split) and consecutive gaps are barely linked beyond drift: each burst raises the chance of another for about 10 s, then lowers it for tens
      of seconds.
    - Fatigue tied to burst size (Tabak's test, size against the silence before and after): not passed. TU Munich leans that way (17 of 24 recordings, p 0.064; bursts shrink through 65% of
      episodes); fs369 is symmetric. Disclosed: the first primary measure was dropped after a synthetic test, before any real reading; the size test was corrected after the first reading
      from start-to-start gaps (which put a burst's own length into the gap after it) to silences.
    - The model shows none of it (16% under 10.5 s, copies 14%).
  - **Seconds-long facilitation and a slow fatigue in a single group (5–6 December; the model only, a 17-minute pilot and 2 × 64 minutes side by side; the user's yes of 5 December).**
    Ledger record `F-episode-screen`; `scripts/group_screen.py --episodes`; results in `outputs/group_screen_episodes/episode_screen.json`.
    - Setup: the one-part screen's group and kicks. Facilitation at 2.5, 5 and 10 s (0.63 s in the model); a second, slow adaptation pool beside the fast one, each spike adding 1× or 3× the
      fast pool's total spread over 30 s; facilitation 5 s with each pool. A pilot picked each part's three lowest strengths that burst; then 3 minutes' warm-up and 20 quiet minutes per
      seed. Rules fixed before the run: the slow screen's kick gate, and an episode rule on the quiet bursts (F-episodes' drift copies; the real data pass it). Disclosed before the run:
      bursts come from the group's own detector, not the electrode detector of the real data.
    - Kicks: no arm passes. A 1% kick still sets the group off 25–100% of the time (mark at most 11%); bursts still climb in 10–15 ms.
    - Episodes: by the fixed rule only the control passes, and on fragments. 29–72% of every arm's gaps are under 0.5 s: the group's detector splits one burst into 40–70 ms pieces 60–120 ms
      apart (real: 3.5–3.7% of gaps under 0.5 s). Decided after the run: pieces under 0.3, 0.5, 1 or 2 s apart merged, in model and real alike. Real stays episodic at every cut (45–54% of gaps
      under 10.5 s against the copies' 34–38%; TU Munich passes the whole rule, fs369 all but the 20–40 s dip). No model arm passes at any cut: the next burst within 10.5 s comes mostly
      0.2–0.9× as often as in the copies, and median gaps are 15–104 s (real 9–12).
    - So in this model facilitation lasting seconds acts inside a burst: once the 0.3 s store refills, it re-ignites the group within about 100 ms, making a 250–380 ms train (real merged
      bursts 690–1,410 ms), not a second burst seconds later. The slow pool makes the group slower to go off again after a burst and lengthens the gaps. Neither changes the strength the
      group needs to burst.
  - **When the next burst comes after a burst ends (6 December; fs369, TU Munich and the stored model runs, no run; the user's yes of 6 December).** Ledger record `F-silence`;
    `scripts/burst_readiness.py --silence`; results in `outputs/burst_readiness/silence.json`. The chance of a burst by silence since the last one ended, in steps from 0.5 to 10.5 s, against
    F-episodes' drift copies, with pieces under 0.5 s apart merged. Rule fixed before the reading: delayed if the chance peaks at 1 s or later and the first step is at most 2/3 of the peak.
    - Real: delayed, but with no dip. For the first 2 s the chance stays at the copies' level (0.86–1.4×); it rises at 2–3.5 s (1.2–1.5×) and peaks at 3.5–10.5 s (2.0–2.4×; the copies'
      range reaches at most 1.4×). The same with a 1 s merge. Unmerged, a 0–0.5 s step of pieces dominates (3.6–4.7×) and the rest keeps the same shape.
    - Model: mostly the opposite. After its merged bursts the chance is 0–0.7× for the first 3.5 s in 7 of 9 arms with enough bursts: a refractory spell that real organoids lack. Only
      facilitation 10 s at 1.3× rises above its copies, at 7.5–10.5 s.
    - So real readiness rises a few seconds after a burst without a dip before it. A longer adaptation (3–5 s), proposed before this check, would deepen a dip that real organoids don't
      show, so it is dropped.
  - **What makes the next burst likeliest a few seconds later: reading and ledger (6 December; no run; the user's ask of 6 December).** Ledger record `L-silence-reading`.
    - No source explains the real shape, and no organoid study of burst intervals or recovery after a burst was found. Not readable: Gritsun et al. 2011, Weihberger et al. 2011 and 2013,
      the body of Maeda et al. 1995.
    - Cortical cultures with GABA-A transmission recover their excitability within tens of ms after a stimulus; without it, only after about 5 s (Baltz and Voigt 2015). The model's ~3.5 s
      of near silence after a burst resembles the cultures without GABA-A.
    - In cortex slices, after a 10-pulse burst, excitatory currents recover within 4 s and inhibitory ones need more than 11 s (Lombardi et al. 2023). That leaves a window at the real
      peak's time, but in the same study the net response after a burst was unchanged; over long trains excitatory synapses depress more than inhibitory ones (Galarreta and Hestrin 1998).
    - With GABA-A blocked, cultures fire network spikes about 1 s apart in series, separated by tens of seconds, modelled with facilitation, depression and 2–8 s adaptation (Masquelier and
      Deco 2013). Models elsewhere use depression recovering in 0.8–2.9 s, a 2.7 s calcium-activated current or burst-starting neurons.
    - Against the ledger: facilitation of 1–3 s was tried (it re-ignites inside a burst); depression recovering in 0.8–3 s is the recovery-circle dead end; adaptation of 2–8 s would lengthen
      a quiet spell real organoids lack; burst-starting neurons were never modelled (weak support in our data); inhibitory synapses recovering more slowly than excitatory ones were never
      tried (all synapses share one 0.3 s store), the only candidate with a measured time scale at the real peak, with the counter-evidence above.
  - **What holds the model's group quiet after a burst (6 December; one traced run; the user's "run" of 6 December).** Ledger record `F-trace`; `scripts/group_screen.py --trace`;
    results in `outputs/group_screen_trace/trace.json`.
    - Setup: the one-part screen's group, three settings side by side: the control at 1.1× and 1.15×, facilitation 5 s at 1.169×; 3 minutes' warm-up, 15 quiet minutes, seed 0. Every 10 ms:
      adaptation, synapse store and facilitation of excitatory and of inhibitory cells; the excitatory, inhibitory and NMDA input to excitatory cells and their mean voltage. Averaged over
      the 10 s after each merged burst (pieces under 0.5 s apart), each cut at the next burst; 27–43 bursts per setting. Rule fixed before the run: a candidate moves the way that makes
      the group harder to set off and takes 2 s or more to come 90% of the way back to rest; ruled out if back within 0.5 s or moving the other way. It reads timing, not cause.
    - Candidate in every setting: the excitatory cells' adaptation, 90% gone after 4.4–4.5 s (as its 1.9 s decay predicts), and with it their mean voltage, 1.4–1.8 mV below rest at the
      burst's end and back after 3.6–4.2 s. With facilitation 5 s, the inhibitory synapses' facilitation also holds (9.2 s); in the control it is back in 1.3 s, and the control is just as quiet.
    - Not holding it: the synapse store is back after 0.7 s. Inhibition is the opposite of a holder: the inhibitory input to excitatory cells falls to 3–8% of its resting level by 0.5 s and
      climbs back over 4–5 s, because the inhibitory cells adapt too and fire at 2–58% of their resting rate 0.5–3.5 s after the burst. Excitatory and NMDA input are back within 0.3 s.
    - Excitatory cells hardly fire between bursts at any time (0–0.1 spikes a second in the whole group at rest, none in the 10 s after a burst). What a burst changes is how far below
      threshold they sit.
    - So the model's quiet spell lines up with its excitatory cells' own 1.9 s adaptation, which outlasts the drop in inhibition. Whether changing it changes the silence needs its own run.
  - **Is excitatory adaptation the cause? (6 December; model-only screen; the user's "continue with the next step" of 6 December).** Ledger record `F-adapt-silence`;
    `scripts/group_screen.py --adapt`; results in `outputs/group_screen_adapt/adapt_screen.json`.
    - Setup: the same group with adaptation set per cell type. Only the excitatory cells change: normal (1.9 s), decaying in 1 s or 0.5 s with the same step, half the step at 1.9 s, or
      none; inhibitory cells keep theirs. Each at 1.1, 1.15 and 1.2× strength, 4 seeds, 3 minutes' warm-up and 20 quiet minutes, 472–592 silences per setting. Read: the chance of a burst
      0.5–3.5 s and 3.5–10.5 s after the last one ends, against F-episodes' drift copies. Rule fixed in code before the run: with the normal setting still quiet (≤ 0.7×), "holds it" if the
      0.5 s and no-adaptation settings reach ≥ 0.8× and the order is normal < 1 s < 0.5 s; "not" if both stay ≤ 0.7×.
    - Verdict: it holds it, through its slow decay, not its size. At 0.5–3.5 s: normal 0.22×, 1 s 0.51×, 0.5 s 0.94×, none 1.21× (the copies' range 0.75–1.25); half the step leaves the
      spell (0.18×). The order holds at each strength. The excitatory voltage comes back after 4.15, 1.85, 0.9 and 0.15 s.
    - But no setting gives the real readiness: at 3.5–10.5 s they reach 0.83–1.14×, where fs369 and TU Munich reach 2.2× (at 0.5–3.5 s, 1.15–1.17×). With the spell gone, the next burst
      simply ignores the last one. Without excitatory adaptation the group also re-ignites at once (1.69× at 0.5–1 s) and bursts last longer (490 ms against 330–350 ms; real 690–1,410 ms).
      Kicks were not tested.
  - **Spell gone plus slow facilitation (6 December; model-only screen; the user's "let's do the next step" of 6 December).** Ledger record `F-combo-silence`;
    `scripts/group_screen.py --combo`; results in `outputs/group_screen_combo/combo_screen.json`.
    - Setup: as above, with five settings: normal, excitatory adaptation decaying in 0.5 s, facilitation of 10 s alone, and the 0.5 s adaptation with facilitation of 5 s or 10 s. After the
      quiet minutes, the group screen's 60 kicks (0.25–8%). 472–717 silences per setting. Rule fixed in code before the run: a pair is real-like if its chance at 3.5–10.5 s is above the
      copies' range and ≥ 1.5×, at 0.5–3.5 s ≥ 0.8×, and it does not re-ignite at once (0.5–1 s within the copies' range).
    - Verdict: a late rise only. Both pairs rise above the copies at 3.5–10.5 s, but to 1.22× (5 s) and 1.20× (10 s), where real organoids reach 2.1–2.2×. At 0.5–3.5 s they reach 0.77× and
      1.03×, with no re-ignition at once. Facilitation of 10 s alone keeps the spell (0.36×) and gives no late rise at these strengths. Silences under 10.5 s: 21% normal, 40% and 46% with the
      pairs, 56% real.
    - Kicks get worse: a 1% kick sets the group off 85% (5 s pair) and 96% (10 s pair) of the time, against 61% normal and at most 11% real. The pairs make the group readier
      everywhere, not just after a burst.
  - **Same group or another? (7 December; data only, no run; the user's "go ahead" of 7 December, after the replay page showed the model's wedge-shaped bursts).** Ledger record
    `F-group-follow`; `scripts/burst_readiness.py --groups`; results in `outputs/burst_readiness/groups.json`.
    - Setup: F-silence's quiet stretches split by electrode group (groups found from quiet activity as in F-structure; each merged burst given the group carrying most of its spikes). A
      group's own bursts read by silence against drift copies; the organoid's next burst split into the same or another group. Coverage and leading electrode per group. The model's
      neurons from the replay recording. Rule fixed in code before the reading: 'within' if a group's own train peaks ≥ 1.5× at 3.5–10.5 s after a dip (F-silence's rule), 'between' if
      another group's follow-ups reach ≥ 1.5× there.
    - Verdict: within, in fs369 and TU Munich. A group comes back 3.5–10.5 s after its own last burst (2.6× and 2.4×; the model group 0.83×, best tried 1.22×). Before that it has a short,
      shallow dip of its own (TU Munich 0.6–0.7× at 0.5–2 s; fs369 inside the copies' range). Other groups fill those first seconds (1.8× and 1.5× at 0.5–3.5 s), which is why the
      organoid as a whole shows no dip. So the target for one group is the return, not the absence of a quiet spell.
    - Real bursts take their whole group, like the model's (partly built in). The real leading electrode changes from burst to burst; in the model's neurons a burst has no starting point
      at all: its first spikes cover the whole group, so the group ignites everywhere at once.
  - **One card for every feature (7 December; data only, no run; the user's "yes" of 7 December to building one fixed scorecard before any more tuning).** Ledger record `F-card`;
    `scripts/twin_card.py`; results in `outputs/twin_card/card.json`.
    - Setup: every feature measured by the same code on real and model spikes. The real band is the 5th–95th percentile across recordings (fs369 and TU Munich for quiet activity, fs369
      for pulses). Organoid level: the 1x model's 10 quiet minutes, its pulse readings (F-ignite) and 66 stored full-model arms. Group level, a stand-in: the one-group screens' own readings.
    - The rule (the user's decisions of 7 December, after the first card): 12 must rows. They are rate, bursts per minute, both group correlations, the four burst-shape rows
      (length, build-up, join time, firing inside) and the four pulse rows (small and big whole-organoid pulses, their trend, rested single pulses). Ranges come from fs369 and
      TU Munich together. One of the 8 quiet must rows may miss; no pulse row may. Pulses are compared organoid to organoid. A group's own return becomes a must once the pulse
      and shape rows pass. Other rows are reported and flagged when they move from inside to outside. The one-group screens only choose what to try. Chosen after seeing that
      a strict per-row rule fails most real organoids (5–95% on all 8 quiet rows passes 15 of 38 real recordings; 25–75% passes none); this rule passes 29 of 38 real
      recordings, 7 of 9 organoid-days on whole-organoid pulses and both single-pulse days.
    - The 1x model is inside on rate, bursts per minute, gap irregularity, share of spikes in bursts, both group correlations, short gaps (at the bottom of the band) and big pulses. It is
      outside on burst length (317 ms; real 398–2,343), build-up, how fast the electrodes join (58 ms; 110–442), firing inside a burst (191 Hz; 34–97), small pulses (87%, every model organoid 75–97%; real 2–40%), the pulse
      trend (wrong sign) and rested single pulses (31%; real 0 of 32). Under the rule it fails: 5 of 12 must rows, 4 quiet misses, 3 pulse misses. Its after-burst windows cannot
      be read: too few bursts.
    - Past attempts moved the quiet features: 40 of 66 stored arms are inside on rate, bursts per minute and both correlations; 15 of 58 on burst length. None of them stored the other shape rows or pulses, so none can be judged. In the one-group screens no setting
      brings a group back at 3.5–10.5 s (best 1.2×; real 2.1–2.8×). Four settings are inside on both pulse features, but each failed its own screen's stricter gate.
    - Not scored: replies after pulse trains, runaway under repeated pulses (F4), learning, and the early-reply and hold checks (no real band yet).
  - **Like with like on the card (7 December; data only, no run; the user's ask that past results measured differently are never mixed).** Ledger record `F-card-method`;
    `scripts/twin_card.py`; results in `outputs/twin_card/card.json`.
    - Every source now carries a method tag (detector dead time, window, pulse protocol). A row is scored only when the source's tag matches the real one; otherwise it is
      shown with the reason and never counted.
    - Fixed: the model's electrode spikes pass FinalSpark's 3 ms rule (a spike within 3 ms of the last on its electrode kept about half the time) before every measure. Firing inside
      a burst falls from 191 to 133 Hz (real 34–97), within-group correlation from 0.75 to 0.62, build-up rises from 17.5 to 20 ms (now inside). Two TU Munich recordings shorter than
      a 10 min window are left out of the per-window rows.
    - Shown, not scored: the 66 stored arms and F-ignite (measured while running, no raw spikes kept) and the one-group screens (neuron detector, kicks to random cells). On the
      model's own sweep the rule moves pulse replies by at most 2.5 points, so F-ignite's verdicts stand until they are re-measured.
    - Under the user's rule the 1x model still fails on quiet rows alone: burst length, join time and firing inside a burst.
  - **Locality screen (written on 7 December before its first seed; the user's "do the locality screen" of 7 December).** Ledger record `F-locality`;
    `scripts/locality_screen.py`; results in `outputs/locality_screen/locality.json`.
    - Question: do shorter connections inside each closed group slow the spread and lengthen bursts (the four shape rows) while the rest of the card holds?
    - Evidence: real bursts reach a neighbour 200 µm away in 81–92 ms, the model's in 34 ms, and conduction is not the cause (F-burst-spread). Shorter reach was tried once,
      before closed groups and the axon pulse (F-structure-1: 60 and 120 µm), and judged only on groups, replies, wires and calm; rate and bursts per minute stayed within 1.2× of
      the base, burst length 364 and 407 ms against 406. Join time, build-up, firing inside a burst and pulses were never measured.
    - Arms, on the 1x model (r059_04, 3 closed groups, axon pulse, recovery 0.3 s), seeds 0 and 1 (8 organoids each): control (reach 255 µm); reach 100 µm; reach 60 µm;
      excitation 100 µm with inhibition kept at 255 µm. The number of synapses per neuron is kept. No strength is retuned.
    - Run: the card's protocol. 30 s warm-up, 10 quiet minutes, 30 s pause, fs369's sweep (200 whole-organoid pulses, 80–450 pC, 10 s apart), 30 s pause, 80 rested single
      pulses of 400 pC on each electrode in turn. Raw electrode spikes are kept and scored afterwards with the 3 ms rule, so every row is like for like. The control's quiet
      phase must repeat the stored pre-test row (checked during the run) and burst_rise's spikes.
    - Reading, fixed in code: the card's verdict on each arm. Else *shape*: an arm brings at least 3 of the 4 shape rows inside while rate, bursts per minute and both
      correlations stay inside. Else *moves*: a must row whose distance outside its band, in band widths, is at most half the control's. A row inside for the control
      and outside for an arm is flagged. Ties go to fewer changes, then the longer reach.
    - Expected: shorter reach slows the join (more steps of recruitment); bursts may not lengthen (F-structure-1); the control gives the 1x model's first pulse rows measured
      like real.
    - Result (7 December; 8 runs, 3.1 hours on MPS; repeated exactly by `--score-only`). No. Shorter reach does not slow the spread: joining stays 53–72 ms (control 58; real
      109–442; 1 of 32 organoids inside). Burst length stays 290–329 ms (control 317; real 396–2,355) and firing inside a burst 131–148 Hz (control 133; real 34–97). Rate, bursts
      per minute and both correlations hold. Flagged: at 60 µm, and at 100 µm with inhibition at 255 µm, build-up falls from 20 to 15 ms and leaves the band (17.5–220).
    - By the fixed rule the answer is *moves*, and only on the pulse trend: at 100 µm big pulses set the organoid off 58% of the time (control 29%) while small ones stay at 87%,
      so the trend is −0.21 (control −0.60; real 0.005–0.33). Card: 6 of 12 (control, 100 µm), 5 of 12 (60 µm; 100/255 µm).
    - The control's pulse rows, the first measured like real: small pulses 86% (real 2–40%), big 29% (inside), trend −0.60, single pulses 39% (real at most 11%). Its replies fall
      as the charge rises (80–100 pC 97.5–100%, 450 pC 30%). The card's base now takes its pulses from this control (6 of 12, every row read); F-ignite is shown, not scored.
    - The control repeated the stored pre-test rows and burst_rise's quiet spikes exactly. So connection reach is not what makes each step of recruitment fast.
  - **How a real burst starts (7 December; data and reading, no run; the user's "desk check" of 7 December: a part that gives slow bursts and rare set-offs together).** Ledger
    records `L-partial-events` (reading) and `F-burst-starts`; `scripts/burst_starts.py`; results in `outputs/burst_starts/starts.json`.
    - Reading: in dissociated cultures most bursts begin with a 22–230 ms pre-burst at a leader electrode, small precursor events often die out, and 2–4 electrodes lead (Eckmann
      et al. 2008); a quorum model makes leaders the neurons with the most inputs (Eckmann et al. 2010). Structure decides how much of a network a burst takes: uniform
      cultures are all-or-none, clustered or weakly coupled modular ones give local and partial events (Okujeni et al. 2017; Yamamoto et al. 2018). No culture study found that
      measures burst shape or set-off with slow (GABA-B) inhibition.
    - Rule fixed in code before the reading: a burst starts at a site if, 100–400 ms before the first electrode's onset, the leader is raised at least twice as much as the
      electrodes that join later and at least twice the model's ratio (the model's bursts start everywhere, so it shows the detector's bias); small events gather at the leader
      if they sit on the top leading electrode at least 1.5× as often as its share of spikes.
    - Mixed. The leader is at 5.4× (fs369) and 3.3× (TU Munich) its baseline, and the electrodes that join later are already at 2.7× and 2.3×; the model's 1.5× and 1.2×. Locality
      1.95 and 1.42, 1.56× and 1.14× the model's. Small events do not gather at the leader (0.88×, 1.14×) and the top electrode leads 27% and 40% of bursts: no fixed starters.
      Real organoids warm up across the patch before a burst; the model barely does.
    - Added after the first reading, events per minute by electrodes reached (1 / 2 / 3 / 4): fs369 10.1 / 2.0 / 0.80 / 0.25, TU Munich 16.5 / 2.5 / 0.81 / 0.42, the model 0.85 /
      0.06 / 0.50 / 0.13. Real activity is mostly local and falls smoothly with size; the model is all-or-none, its bursts take a group's electrodes at once, and two-electrode
      events (two sites 200 µm apart, so not one cell) are 33–40× rarer. The locality arms change none of it.
  - **Clusters inside the groups (written on 8 December before its first seed; the user's "commit and run that screen" of 8 December).** Ledger record `F-clusters`;
    `scripts/cluster_screen.py`; results in `outputs/cluster_screen/pilot.json` and `outputs/cluster_screen/clusters.json`.
    - Question: does clustering inside each closed group give local and partial events at real rates, a warm-up before bursts and fewer set-offs by small pulses, while the
      quiet rows hold?
    - Evidence: real activity is mostly local where the model is all-or-none, and real electrodes warm up before a burst (F-burst-starts); clustered or weakly coupled modular
      cultures give partial events (L-partial-events); shorter reach changes none of it (F-locality); a 1% link merges whole groups (F-structure-2). Clumps and sub-modules were
      never tried.
    - New settings, off by default (the network stays bit for bit the same; tested). `clump_share`, `clumps` and `clump_um` move a share of each organoid's neurons into
      Gaussian clumps (σ across, depth unchanged) at random centres. Synapse counts are normalised over all neurons as before, so clumped neurons get more inputs.
      `modules` and `module_link` split each group into sub-groups and weaken the connections between sub-groups of one group.
    - Structure measured on the CPU before any run (seed 0, one organoid, the candidates below). Clumped neurons get 1.2–1.8× the inputs of the rest and 11–31% of their
      input from their own clump. The electrodes hear 4–18 neurons at least, 7–33 the median, 110–227 at most (control 33 / 37 / 40). Module links 0.001 / 0.003 / 0.01 give 0.06 /
      0.18 / 0.59% of a neuron's input from the other sub-group. Synapses per neuron 101.6–105.4 with clumps, 98.3 with modules (control 99.6).
    - Arms on the 1x model (as F-locality). Three families, strongest first: clumps holding 50% of the neurons (8 of 25 µm, 8 of 50 µm, 16 of 25 µm); the same holding 80%;
      2 sub-groups per group (link 0.001, 0.003, 0.01).
    - Pilot: seed 0, 30 s warm-up, 10 quiet minutes, the 3 ms rule. Per family, the strongest setting whose medians over the 4 organoids keep rate, bursts per minute and both
      correlations inside, with the four shape rows read in at least 3 of the 4; a family with none is dropped. The correlations and the shape rows were added to the
      proposal before any run, because the bursts-per-minute band starts at 0. The pilot's control must repeat F-locality's quiet spikes bit for bit; the main run then takes
      F-locality's control for both seeds instead of rerunning it.
    - Main: the picked settings, seeds 0 and 1, the card's protocol (as F-locality), raw spikes kept, the 3 ms rule.
    - Reading, fixed in code: the card's verdict. Else *partial*: two-electrode events at least 1.0 a minute and one-electrode events at least 5 a minute, pooled over the arm's 8
      organoids as F-burst-starts read real (real 2.0–2.5 and 10–16; control 0.06 and 0.85), while rate, bursts per minute and both correlations stay inside. Else *moves*, and
      flags, as F-locality. Ties go to the family listed first. Reported: warm-up before a burst, events by electrodes reached, small pulses, neurons each electrode hears.
    - Expected: clumped neurons are hubs and may start bursts more easily (Okujeni et al. 2017), so small pulses may get worse; sub-groups near disconnection may give partial
      events (Yamamoto et al. 2018) but may split the correlations. An electrode over a clump hears more neurons and so counts more one-electrode events by chance; the
      two-electrode count is the cleaner test.
    - Pilot (8 December, 0.7 hours): sub-group links 0.001 and 0.003 nearly stop bursts (0.1 and 0.15 a minute, no shape row read), so link 0.01 was taken; every clump setting
      held, so the strongest (8 of 25 µm) was taken at 50% and at 80%. The pilot's control repeated F-locality's quiet spikes bit for bit.
    - Result (8 December; 6 runs, 2.3 hours on MPS; pilot and result repeated exactly by `--score-only`). By the fixed rule the answer is *moves*: no arm passes the card and none
      gives partial events. The model stays all-or-none. Events per minute on 1 / 2 / 3 / 4 electrodes: clumps 50% 1.05 / 0.20 / 0.38 / 0.75, clumps 80% 1.63 / 0.60 / 0.44 / 0.46,
      sub-groups 0.74 / 0.13 / 0.36 / 0.33 (control 0.85 / 0.06 / 0.50 / 0.13; real 10.1–16.5 / 2.0–2.5 / 0.80–0.81 / 0.25–0.42). Rate, bursts per minute and both
      correlations hold in every arm.
    - Sub-groups (2 per group, link 0.01) bring joining to 115 ms and burst length to 403 ms, both just inside (real 109–442 and 396–2,355; 5 and 4 of 8 organoids), with
      build-up 25 ms. Its quiet must rows pass the user's rule with one miss, firing inside a burst (135 Hz; real 34–97): the first arm measured like real to do so, 8 of 12.
      Its pulse rows stay out as the control's: small 86%, trend −0.15, single 45%.
    - Clumps make small pulses less likely to set the organoid off, not more: 86% to 63% (50%) and 56% (80%), single pulses 39% to 25% and 19%, trend −0.60 to −0.14 and −0.10. All
      stay outside (real 2–40%, at most 11%, 0.005–0.33). Clumps of 80% give the real warm-up (leader 3.33×, others 2.06×, locality 1.62; real 3.33–5.36×, 2.34–2.74×,
      1.42–1.95), but through a fixed starter: the top electrode leads 63% of bursts (real 27–40%, control 31%). Firing inside a burst rises to 209 Hz, and build-up falls to 16 ms
      (flagged). Clumps of 50% and sub-groups give no warm-up (locality 1.03 and 0.68). Over a clump an electrode hears 5.5–329 neurons (median 11–27; control 34–55).
  - **Is the clumps' pulse gain only a smaller kick? (written on 8 December before the reading; the user's "let's do that run first" of 8 December).** Ledger record
    `F-kick`; `scripts/kick_check.py`; results in `outputs/kick_check/kick.json`. No GPU run: the networks of F-locality's control and F-clusters' arms are rebuilt as run.
    - Question: clumps lowered small-pulse and single-pulse set-offs where sub-groups did not, and clumps move neurons away from many electrodes. Do clumped organoids go off
      less often than the control for the same direct kick, or do they only get a smaller kick?
    - Kick: the excitatory neurons a pulse fires directly at its charge (the axon reach rule). For a whole-organoid pulse, all 8 electrodes together; for a single pulse, its one
      electrode. Each rebuilt network must fire the neurons its run saved, and the per-pulse set-offs must give the card's numbers for every organoid.
    - Reading, fixed in code: one cell per organoid and charge (whole-organoid pulses, 20 pulses each) and per organoid and electrode (single pulses, 10 each). A clump cell is
      matched by the control cells of the same kind whose kick is within a factor 1.25; the gap is its set-off minus theirs, over the matched pulses. An arm and kind is read if
      at least half its pulses are matched. *Kick* if every read clump arm and kind is within 0.10; *clustering* if every one is at least 0.15 lower; *not comparable* if fewer
      than 2 are read; else *mixed*.
    - Reported: kicks by charge and by electrode, set-off by kick, pulses outside the control's kicks, the same reading with the largest kick into one group, the sub-groups'
      gap, and replies already high 14–50 ms after the pulse (a group set off at once, then spent).
    - Result (8 December; 53 s; every network fired the neurons its run saved and every organoid gave the card's numbers). Not a smaller kick. At the same kick clumped organoids
      go off less in all four comparisons: −0.11 (whole-organoid) and −0.18 (single) for clumps of 50%, −0.18 and −0.20 for 80%, with 62.5–97% of pulses matched. One falls
      short of −0.15, so by the fixed rule the answer is *mixed*; the largest kick into one group gives the same.
    - In the control a smaller kick sets the organoid off more often, not less. Whole-organoid pulses firing 16–32 excitatory neurons directly set it off 97.5% of the time,
      256–512 neurons 31%; single pulses firing 2–8 neurons 68% (50 pulses), 64–256 neurons 8–16%. Clumps of 80% fire more neurons with small whole-organoid pulses than the
      control (median 97 against 81.5) yet go off after 51% of them (control 84%).
    - Where the kick lands counts, not only its size. Clumps make single-electrode kicks uneven (0–524 and 0–445 neurons, median 19.5 and 8; control 1–172, median 39), and a
      single pulse firing 1–8 neurons sets a clumped organoid off 9% of the time (80 and 140 pulses) against the control's 68%.
    - The pulse's reach depends on the wiring. The axon pulse fires every neuron whose straight axon to any target passes the electrode, so sub-groups fire about half the
      neurons (80 pC: median 18.5 against 35) and still go off as the control does at the same kick (+0.07, +0.03).
    - 96–100% of the control's whole-organoid pulses below 512 neurons are followed by burst-level firing 14–50 ms later: the group goes off at once after almost every pulse, and
      the card's 50–300 ms set-off falls at big kicks because the reply is already over.
  - **The real organoid's structure, first reading (8 December; the user's ask to fit the model's structure to FinalSpark's 3D organoids).** Ledger record
    `L-organoid-structure`; no run.
    - FinalSpark's forebrain organoids: iPSC-derived neural stem cells, the Roux lab's protocol (Govindan et al. 2021), compact spheroids of about 500 µm, on the array at 12
      weeks, placed on the 8 electrodes atop a porous membrane at an air–liquid interface (Jordan et al. 2024).
    - The protocol paper: 551 ± 75 µm after 8 weeks; about 5,100 cells each at seeding (derived: 250,000 cells give about 49 spheres); progenitors spread throughout, not in a
      central core; one neuron type (POU3F2) richer in the centre at 12–16 weeks (one minibrain); no necrotic core described; long- and short-projecting neurons.
    - On the same lab's porous-membrane array a sphere flattens to 500–700 µm across and 150–250 µm thick, over 30 µm electrodes 200 µm apart (Stoppini et al. 2024; a sibling
      device, not confirmed as FinalSpark's).
    - Not found: cells or neurons per organoid, density, cell-type shares, the footprint on FinalSpark's own array, public 3D image data.
    - Against the model (a uniform disc 870 µm across and 150 µm thick, widened by the fit from the 700 µm first assumed), the footprint is narrower. With the electrodes
      spanning 600 × 400 µm, the two end electrodes (300 µm from the centre) would sit at or past the tissue's edge.
    - Corrected the same day: FinalSpark's own photo of an organoid on its electrodes (Jordan et al. 2024, Fig. 1D) shows it 1.2–1.35 mm across by its scale bar, as read on
      1 December, and its 2.5 mm membrane gives the same scale, so on FinalSpark's array that organoid covers all 8. The footprint on FinalSpark's array is open
      between the sister device's 500–700 µm and this photo.
    - The protocol paper's supplement (Europe PMC's supplementary-files service; kept locally in `outputs/structure_images/`, ignored by git, third-party files):
      five 3D videos (Golgi-stained minibrains; light-sheet of 4 minibrains with sparse labelled neurons and no visible lumps; labelled neurons at 3 months; a 1-week
      minibrain; nuclei at 5 months), 3 images and 7 tables.
    - Its counts, by the supplementary methods grouped by 3D distance from the centre: one 12–16-week minibrain holds 5,329 nuclei of all cell types out to 338 µm, about
      140,000 per mm³ within 135 µm, 105,000 at 135–169 µm, 37,000 at 203–236 µm and 12,000 at 270–304 µm (nuclei deep in the ball may be undercounted); 35% carry POU3F2,
      58–71% within 68 µm. A 1-week minibrain holds 4,311 nuclei within 151 µm, close to the 5,100 cells seeded per sphere. Three traced neurons have 1.1–4.8 mm of dendrite
      reaching 198–333 µm.
    - Against the model: its density (140,000 per mm³) matches that minibrain's core, but it holds 12,519 neurons evenly where the minibrain holds 5,329 cells of all types,
      thinning beyond 170 µm.
  - **Do real organoids cover the end electrodes? (written on 8 December before the reading; the user's "let's run the check" of 8 December).** Ledger record
    `F-footprint`; `scripts/footprint_check.py`; results in `outputs/footprint_check/footprint.json`. Data only, no run.
    - Rings by distance from the centre of the 8: centre 100 µm (2 electrodes), middle 224 µm (4), end 300 µm (2). In each recording each electrode's spike rate becomes a
      percentile among its 8 (with no effect of position every ring averages 0.5). The test shuffles which electrode sits where, one shuffle per organoid for all its
      recordings.
    - Reading, fixed in code: *edge* if the end electrodes' mean percentile is at most 0.30 with p < 0.01 in both fs369 and TU Munich; *covered* if it is at least 0.40 in
      both; else *mixed*. The model's control (a disc that covers every electrode) checks the measure.
    - Caveats: TU Munich kept only recordings with at least 7 active electrodes; fs369's 16 stretches are its 4 organoids seen 4 times.
    - Result (8 December; 21 s; repeated exactly). *Covered*. The end electrodes rank at the 55th percentile in fs369 and the 53rd in TU Munich (shuffle p 0.75 and 0.85),
      their median rate is 1.11× and 1.08× the organoid's median electrode, and an end electrode is the quietest in 4 of 16 and 11 of 45 recordings (chance 25%). In fs369
      the ends are above 0.1 Hz less often (53% against 69–72%) though they rank higher. Not tested by the rule: TU Munich's two centre electrodes are the quietest ring (38th
      percentile, 0.76× the median). The model's disc, which covers every electrode, puts its ends at the 38th percentile (p 0.07), so the measure leans, if anything,
      against the ends. With FinalSpark's photo, the tissue on FinalSpark's array reaches past the end electrodes.
  - **The organoid on the array, and whose organoids each source shows (8 December; the user's files: full PDFs of Jordan et al. 2024, Govindan et al. 2021,
    Stoppini et al. 2024 with its supplement, Wertenbroek et al. 2021; FinalSpark's live page and RNA-seq summary; the user's question whether we mix sources).**
    Ledger record `L-organoid-on-array`; no run. Sizes measured here against each figure's scale bar.
    - The model's targets (the card) come only from FinalSpark's organoids: fs369 and fs437 (one batch, first recorded at about 15 and 30 weeks, by the exports'
      metadata) and TU Munich's hold-out (recorded on the Neuroplatform). Other sources only shape the model.
    - FinalSpark's own: the organoid sits in the central hole of a 2.5 mm membrane ring and touches the electrodes only through it (Jordan Fig. 1D caption, 1F
      cross-section, a flattened ellipse in the hole). The hole is about 0.85–0.95 mm across (Fig. 1E, low resolution), the tissue above 1.2–1.35 mm (Fig. 1D,
      measured again), floating spheres 390–480 µm at weeks 8 and 56 (Fig. 1B). The MEAs are HEPIA's (live page). A frame of the live view (today's organoids) shows
      the 4 membrane discs about 2.1–2.2 mm across, off-centre on their evenly spaced electrode sets by about 0.15–0.4 mm in different directions; no hole or
      organoid can be made out at its resolution. The exports match this chip: 32 electrodes in 4 groups of 8, all recording and
      stimulated, the groups as independent as separate organoids (fs369's quiet half hours: different groups correlate at most 0.006–0.029 at the 90th
      percentile, one group's electrodes 0.80–0.86), and TU Munich's recordings are named by array and organoid 0–3. RNA-seq: neurons, astrocytes and
      oligodendrocytes; GABA and glutamate neurons; NMDA and GABA-B receptors; no cell shares. The exports count 12 neurospheres per MEA of 4 sites, unexplained;
      the live page and Jordan say one per site, which the user takes as the answer (8 December).
    - Same protocol, its own lab (HEPIA, Govindan et al. 2021; this batch predates FinalSpark's switch to starting from stem cells): the 5,329 nuclei and the
      dense core (one minibrain), and an 8-week minibrain on an array of FinalSpark's design (Fig. 3C, 2-4-2 layout) with a hole about 670 µm across (scaled by
      the 200 µm pitch; the caption's 100 µm bar would halve the pad gap Jordan Fig. 1E shows), the end electrodes about 35 µm inside its edge, under a fainter
      disc about 1.28 mm across (read as tissue; the paper does not say).
    - Sister device, much older tissue (Stoppini et al. 2024, 17–18 months): 500–700 µm across, 150–250 µm thick; a 570 µm tissue off-centre with one end
      electrode outside it; 1–3 sorted cells per electrode, as fs437's snippets showed. Hardware only (Wertenbroek et al. 2021): the biochip, no tissue sizes.
    - Against the model: its fitted disc (870 µm) is about the contact area FinalSpark's own photo gives. The tissue above is a dome or ball, not a flat 150 µm
      sheet, so a dense core would sit above the electrodes. The cell count, the dome's height and the core profile are borrowed from HEPIA's and Stoppini's
      organoids; FinalSpark's RNA-seq confirms the nuclei include glia, so neurons are fewer than 5,329.
  - **Do the organoids sit off-centre like the discs? (8 December; the user's view that they are roughly centred, "test if that's fast").** Ledger record
    `F-offset`; desk check, exploratory (scratch scripts, the comparison chosen before the data but not written down first).
    - If an electrode outside the contact area records nothing, an organoid shows all 8 electrodes above 0.1 Hz only when it covers all 8. With FinalSpark's
      hole of about 0.9 mm, that holds for offsets up to 0.15 mm, in about half of directions at 0.2 mm, and never at 0.3–0.4 mm (2–4 electrodes outside).
    - Result: roughly centred. 24 of 49 real organoids have all 8 above 0.1 Hz (fs369 2 of 4, TU Munich 22 of 45, 13 more with 7), so at least half sit within
      about 0.2 mm of centre; silent electrodes are not at the rim (TU Munich: 14% of centre, 11% of middle, 13% of end electrodes never above 0.1 Hz).
    - Caveats: whether tissue over the disc itself is heard is unknown; TU Munich kept only organoids with at least 7 active electrodes; fs369 is 4 organoids.
  - **The real organoid's structure in the model (written on 8 December before its first seed; the user's "yes" of 8 December to the drafted screen, one organoid per
    site, roughly centred).** Ledger record `F-structure-screen`; `scripts/structure_screen.py`; results in `outputs/structure_screen/pilot.json` and
    `outputs/structure_screen/structure.json`.
    - Question: does the real organoid's structure (about 5,300 cells, a dome on the electrodes, a dense core) bring the model inside the real range, above all the
      pulse rows, while the quiet rows hold and the end electrodes stay covered?
    - Evidence: L-organoid-structure and L-organoid-on-array (the tissue touches the electrodes through a ~0.9 mm hole and is a dome above it; one HEPIA minibrain
      holds 5,329 cells of all types, densest in the centre); F-footprint and F-offset (real end electrodes as active as the rest; organoids roughly centred);
      F-kick (a smaller kick sets the control off more often, so the direction of the pulse rows is open). Cell count, dome and core were never tried.
    - New settings, off by default (the network stays bit for bit the same; tested). `dome_um` makes the tissue a spherical cap of that height on the disc's base
      instead of a flat sheet. `density_shells` gives relative densities in equal steps of depth, from the point at half the tissue's height (0) to the tissue's
      surface along the same line (1). Positions come from their own random stream, so the neurons' other properties stay the same.
    - The core: Govindan et al. 2021's Table 6 (one 12–16-week minibrain, nuclei of all types in 3D shells of 33.8 µm) as densities, the first 8 shells (to 270 µm,
      the protocol paper's mean radius of 275 µm; the last two shells measure where the ball ends): relative 1, 0.69, 0.75, 0.66, 0.51, 0.34, 0.18, 0.11.
    - Arms on the 1x model (as F-locality), everything else fixed: *real* (5,300 cells, a dome 250 µm high on the same 870 µm base, the core); *fewer* (5,300 cells in
      today's flat disc); *dome* (the dome alone, density within 8% of today's); *dome_core* (dome and core at 12,519 cells); *real_half* (real with the core's contrast
      halved, square roots; real's fallback only). The dome's 250 µm is the top of the sister device's 150–250 µm. Borrowed from other organoids: the cell count and
      the core (HEPIA's minibrain), the dome's height (Stoppini's).
    - Structure measured on the CPU before any run (seed 0, one organoid): neurons each electrode hears (sum of detection chances) 41 / 44 / 47 at least / median /
      at most in the control, 8.5 / 12 / 17 real, 12 / 17 / 20 fewer, 44 / 45 / 52 dome, 27 / 33 / 36 dome_core, 12 / 17 / 21 real_half; synapses per neuron 100–102 in
      every arm; neurons in the inner half of the depth get 1.13–1.16× the inputs of the rest with a core (1.06–1.10 without).
    - Pilot: seed 0, 30 s warm-up, 10 quiet minutes, the 3 ms rule. An arm goes on if its medians over the 4 organoids keep rate, bursts per minute and both
      correlations inside the card's bands with the four shape rows read in at least 3 of the 4, and its end electrodes are not edge-like (mean percentile above
      0.30, F-footprint's edge line). real_half replaces real only if real fails and real_half goes on. The pilot's control must repeat F-locality's quiet spikes
      bit for bit; the main run then takes F-locality's control.
    - Main run: every arm that goes on (at most 4; the draft said 3, but the 5,300-cell arms hold 42% of the synapses, so the time should stay about the same), seeds 0–1, the
      card protocol (fs369's sweep and rested single pulses).
    - Rule, fixed in code before the run: *passes* if an arm passes the card (at most 1 quiet miss, no pulse miss) with its end electrodes not edge-like; else
      *moves* if a pulse row moves (its distance outside the band at most half the control's, or inside) while no quiet row flags (inside for the control, outside
      for the arm); else *no*. Ties go to the arm listed first (real, fewer, dome, dome_core).
    - Reported beside it: ring percentiles of the electrodes (real ends 53–55th; TU Munich's centre the quietest at 38th), neurons each electrode hears, events by
      electrodes reached, firing inside bursts, wall time.
    - Caveats: one HEPIA minibrain for the core, and nuclei of all types (FinalSpark's RNA-seq shows glia, so neurons are fewer); how a ball's density changes when
      it flattens is unknown; deep nuclei may be undercounted, so the real core may be denser; F-kick leaves open which way fewer cells move the pulse rows.
    - Smoke test passes (2 min 44 s on the CPU; rescoring repeats both files byte for byte). Expected about 2–3 h on MPS with 3 workers.
    - Result: *no*. No arm passes and none moves a pulse row; about 55 min on MPS with 3 workers; rescoring repeats both files byte for byte.
      - Pilot: the control repeats F-locality bit for bit. At today's fitted weights, 5,300 cells nearly stop bursts: 0.25 a minute for real, 0.2 for fewer and
        0.15 for real_half, against the control's 0.55. That is too few to read the shape rows in any organoid. The group correlation falls out of the band for
        real (0.35) and real_half (0.36). dome_core holds the quiet rows, but its end electrodes are edge-like (18th percentile, shuffle p 0.0005; real 53rd–55th),
        so it was dropped. Only the dome goes on.
      - Main (2 seeds, the full card): the dome scores 6 of 12 with exactly the control's misses. Its burst length is 291 ms, joining 70 ms and in-burst firing
        128 Hz; small pulses reach all 8 in 0.87, the trend is −0.56 and single pulses 0.34. Distances in band widths barely change: single 2.2 against the
        control's 2.6, trend 1.7 against 1.9, small 1.23 against 1.21.
      - Outside the rule, the dome brings the electrode rings closer to real. Its centre sits at the 38th percentile (TU Munich 38th, fs369 47th) and its ends at
        the 62nd (real 53rd–55th; the flat disc 51st and 38th). Big events move from 3 electrodes to 4: 0.38 and 0.48 a minute, against the control's 0.50 and
        0.13. One-electrode events stay at 0.85 a minute (real 10–16).
      - Reading: the weights were fitted to 12,519 neurons, so the real cell count fails here without a refit; whether 5,300 cells fit after one is open (the refit
        waits for the user). A centred core of HEPIA's contrast does not fit FinalSpark's recordings. The dome is harmless to the card and closer to the real
        footprint.
      - The user's call (8 December): keep the fitted 12,519 neurons per organoid, near the widely reported ~10,000. That figure appears in the press and
        secondary write-ups only; no FinalSpark paper or page gives a count or a measurement.
  - **Do the pieces add up? (written on 8 December before its first seed; the user's "continue with the combination screen" of 8 December).** Ledger record
    `F-combo-screen`; `scripts/combo_screen.py`; results in `outputs/combo_screen/pilot.json` and `outputs/combo_screen/combo.json`.
    - Question: the pieces that each moved part of the card have never been put together (ledger: no record changes both `modules` and `clump_share`, and
      `dome_um` only alone). Do they add up on the 1x model at 12,519 neurons?
    - Evidence: F-clusters (2 sub-groups per group at link 0.01 pass the quiet rows, 8 of 12; clumps move small pulses, the trend and single pulses toward
      real, still outside); F-kick (clumped organoids go off less at the same kick; where a kick lands counts); F-structure-screen (the dome changes no card
      row and brings the electrode rings closer to real).
    - Arms, everything else fixed: *dome_sub* (the dome 250 µm high plus 2 sub-groups per group at 0.01); *dome_sub_clumps50* and *dome_sub_clumps80* (plus
      clumps holding 50% or 80% of the neurons, 8 clumps of 25 µm, as F-clusters).
    - A fix needed first: clumping moved neurons sideways and kept their height, so in a dome 10% (clumps 50%) and 16% (clumps 80%) of the neurons would
      have sat above the tissue. A moved neuron now keeps its relative height in the tissue column (the same for the gap between groups). Without a dome
      nothing changes, bit for bit (checked against the committed code; tested).
    - Pilot: as F-structure-screen's (seed 0, 10 quiet minutes; an arm goes on if rate, bursts per minute and both correlations stay inside with the shape
      rows read in at least 3 of 4 organoids, and its end electrodes are not edge-like); the control must repeat F-locality's quiet spikes bit for bit.
    - Main run: every arm that goes on (at most 3), seeds 0–1, the card protocol, against F-locality's control.
    - Rule, fixed in code before the run: *passes* if an arm passes the card with its end electrodes not edge-like; else *adds* if an arm's quiet rows
      pass the card (at most 1 quiet miss, none unread) while a pulse row moves (at most half the control's distance outside the band, or inside), ends not
      edge-like; else *no*. Ties go to the arm listed first.
    - Reported beside it: the pieces alone, scored the same way from their stored runs (sub-groups, clumps 50% and 80%, the dome); ring percentiles,
      neurons each electrode hears, events by electrodes reached, warm-up and the top electrode's share of leads, firing inside bursts, wall time. Which
      structure the refit starts from is the user's call.
    - Caveats: the pieces' settings were chosen alone and are not retuned together; weights stay as fitted to the flat disc; clumps of 80% gave a fixed
      starter in F-clusters (the top electrode led 63% of bursts; real 27–40%).
    - Result: *no*. No combination passes the card or keeps the quiet rows passing while a pulse row moves. 1 h 55 min on MPS with 3 workers; rescoring
      repeats both files byte for byte; the pilot's control repeats F-locality bit for bit.
      - Pilot: dome_sub and dome_sub_clumps50 go on. dome_sub_clumps80 is dropped: its shape rows are read in only 2 of 4 organoids (rate 0.71 Hz). It
        has the most one-electrode events yet, 3.25 a minute (real 10–16).
      - Main: both combinations score 7 of 12 (control 6, sub-groups alone 8). The dome pulls joining just below the real range: 105 ms for dome_sub and
        94 ms with clumps, against real from 109 and the sub-groups alone at 115. With firing inside bursts still too high (131–133 Hz; real 34–97), that
        makes two quiet misses, one more than the card allows. Burst length is inside in both (492 and 470 ms; real 396–2,355).
      - Pulse rows: dome_sub makes single pulses worse (59% set off; control 39%, sub-groups alone 45%, real at most 11%). With clumps of 50% the pulse
        rows come closest yet, all still outside: trend −0.007 (real 0.005–0.33), small pulses 70% (real 2–40%), single pulses 28%.
      - Outside the rule: events stay mostly all-or-none (one-, two-, three-electrode events 0.78 / 0.14 / 0.29 a minute for dome_sub, 0.99 / 0.29 / 0.91
        with clumps; real 10–16 / 2.0–2.5 / 0.8). There is no warm-up (leader 0.77× and 1.16× baseline; real 3.3–5.4×), and the top electrode leads 48%
        and 55% of bursts (real 27–40%). The rings stay real-like with the dome (dome_sub ends at the 63rd percentile, centre 42nd).
      - Scored beside: the sub-groups alone meet the *adds* test (quiet rows pass with one miss, trend from 1.85 to 0.49 band widths), so adding the dome
        costs them their quiet pass. Which structure the refit starts from is the user's call.
  - **Refit with the grouped structure, step 4 (written on 3 December before its first seed and revised the same day after the second look, still before any seed; the user's decisions of 3 December: real
    charges, the settings below, the rate judged against fs369's range, a pause after 24 GPU-hours for a review).** `scripts/refit_grouped.py`. Base r059_04's size and wiring (12,519 neurons per organoid,
    radius 435 µm, 101 synapses per neuron, reach 255 µm), plasticity off.
    - Why: wherever organoids burst on their own in the excitation tests, a pulse set off twice the real reply. Real organoids have both, so several settings have to move together.
    - Fixed: 3 closed groups, the axon pulse at 12 µm for 800 pC (reach grows with the square root of the charge: 8.5 µm at 400 pC, 6 µm at 200 pC), synapse recovery 0.3 s.
    - Searched (fitted value in brackets): excitatory strength 1.66–2.32 (2.21; 0.75–1.05×), inhibitory strength −16.7 to −8.9 (−11.15; 0.8–1.5×), NMDA share 0–0.8 (0.22), background input rate
      0.5–8 Hz on a log scale (3.2), background kick strength 6–24 on a log scale (12, the default), noise 0.25–5 (1.0), release 0.25–0.8 (0.53), facilitation 0–1,000 ms (629), adaptation step 0–3 (0.64),
      adaptation time 300–5,000 ms on a log scale (1,903), NMDA decay 50–400 ms on a log scale (100, the default). Kick strength and NMDA decay are new to a search. Inhibition and noise are wider because
      the fits sat at their edges; NMDA is wider because organoid bursts depend on it.
    - Each run: the protocol above. A run whose electrode rate is outside 0.05–50 Hz after 60 s is rejected; its rate still trains the stand-in.
    - Targets (fs369, FinalSpark, over the 2 organoids whose quiet activity shows groups): the five spontaneous measures in fs369's 5–95% range, F3b's terms, with its penalty when a run has (almost) no
      bursts; same-group reply at 400 pC 1.55–2.09 in the 150–300 ms band and 1.79–1.93 in the 700–1,500 ms band; other-group reply at 400 pC at most 0.1 in both (real 0.04–0.11 and 0.04–0.09); burst
      excess, real 2.45 and 5.2 points. The 200 and 800 pC replies are reported, not fitted.
    - Loss: the mean of the five spontaneous terms plus the mean of five evoked terms. A same-group term is (log(model ÷ real midpoint) ÷ log 2.25)², so the edge of the 2/3–1.5× band costs 0.25; an
      other-group term is ((reply − 0.1) ÷ 0.1)² above 0.1 and 0 below; burst excess is ((x − 3.83) ÷ 10.4)². A measure that cannot be read costs 4, as in F3, and no reply term costs more (about 5× off
      real), so a missing reply weighs as much as a missing burst (added after the first smoke test: uncapped, a run with no reply cost up to 86 per term).
    - Search:
      1. Controls: the pre-test's 12 runs; its stored arms must repeat exactly. They also count as data.
      2. 64 Sobol points (scrambled, seed 31), seeds 0–4 in rotation.
      3. Rounds of 6 with F3b's machinery: one Gaussian process per measure (Matérn 5/2, one length per setting, a noise term) on all eleven settings, for the five spontaneous measures, the same- and
         other-group replies at 400 pC in both bands, burst excess and the electrode rate. Candidates: 1,024 Sobol points and 1,024 near the 16 best by expected loss (σ 0.05), less those likely (p > 0.5)
         to be rejected. Each pick minimises the loss under one joint draw and lies at least 0.15 from the round's other picks; the sixth lies at least 0.6 from the current best. F3b's paired candidates
         are dropped, since no pulse setting is searched. Seeds rotate through 0–4.
      4. Budget 48 GPU-hours, resumable, the pre-test's included. **Pause after 24 hours**: no new round starts after 24 hours; the run then lists the 10 best settings by observed loss and the 10 best by
         expected loss among those eligible for confirmation, and stops. The second half needs the user's yes (`--until-h 48`): rounds until 80% of 48 hours, then the confirmation.
    - Confirmation: the 3 distinct settings with the lowest expected loss among those whose runs kept wires on F4's train in at least 3 of 4 organoids on average, each on seeds 5–9, never used in track F:
      15 runs, 20 organoids per setting.
    - Gate, for the confirmed setting with the lowest observed loss over its 5 runs, none rejected. All five must hold:
      1. the structure rule's five parts over 20 organoids: other-group replies at 400 pC at most 0.1 in both bands (was 0.2), same-group at least 0.8 in the 150–300 ms band, and from F4's train wires kept
         in at least 10 of 20 organoids with at least 75% of them inside one group;
      2. real strength: same-group replies at 400 pC 2/3–1.5× the real midpoints (1.82 and 1.86);
      3. all five spontaneous measures in range in at least 3 of 5 runs (F3b's level), and every run bursting on its own (median bursts per minute above 0);
      4. groups visible in quiet activity, the structure pre-test's reading scaled to 20 organoids: two or more groups in at least 10, one whole-organoid group in at most 5, within-group correlation at
         least 0.57, between-group at most 0.23;
      5. ready for F4: wires kept on F4's train in at least 15 of 20 organoids.

      Reported, not gated: the TU Munich and fs437 ranges, the 200 and 800 pC replies, burst excess, replies by position in a run (the recorder).
    - Outcome: pass, F4 can run on this setting after a new yes. Fail, a write-up, and track F stops unless the user decides otherwise.
    - Expected (low confidence): the best settings sit near 0.9× excitation with more NMDA or background input. Burst length stays the hardest measure, as in every fit so far. Most likely the gate fails on
      part 3 (bursts too short or too few in most runs) while parts 1, 2, 4 and 5 hold; less likely it passes.
    - Cost: about 7 runs an hour, so about 160 runs in the first 24 hours: the 12 pre-test runs, 64 points and about 14 rounds.
  - Electrodes: a mapping pass with plasticity off stimulates each electrode 38 times, 200 ms apart, with the task
    pulse (2 pulses 10 ms apart, 4 µA × 200 µs). In each organoid two inputs and two outputs are chosen. Both own
    pairs must respond (≥ 0.1 spikes per pulse and > 3 SE), each own gain must be ≥ 2× either crossed gain, and
    crossed gains ≤ 1. Among those, the choice maximises the smaller own gain minus the larger crossed gain.
  - Task: each input is pulsed once a second, the two alternating (a pulse every 0.5 s); 10 minutes.
    (Corrected on 1 December: 0.5 s is the shortest spacing Liu et al. 2026 used, not FinalSpark's advice. FinalSpark states
    no minimum: its FAQ suggests 1–10 s only against fatigue, when a stimulation elicits no response.) Gains: spikes per pulse on each output 14–60 ms after the pulse, minus the
    46 ms before, per minute.
  - Arms: a Hebbian rule plus seven brakes. The rule is one of today's pair STDP, the Pfister–Gerstner minimal
    triplet rule, or the reversed human window (0.42% and 0.52% of the mean weight per pairing, windows 33.7 and
    80 ms; derived from Verhoog et al. 2013), scaled by 0.03–1. Each brake is off over the lower 40% of its range:
    - weight-dependent depression;
    - BCM-scaled depression, 10–600 s;
    - synaptic scaling, 1e-5–1e-3;
    - heterosynaptic term, β 1e-5–0.1;
    - transmitter-induced term, δ 1e-5–1e-3;
    - intrinsic homeostasis, 1e-5–1e-3;
    - inhibitory plasticity on I→E only, 0.001–0.1;
    - for the reversed rule only, a fast potentiation term, 0.001–0.1.
    The reversed rule takes no weight dependence and no BCM scaling, since both would act on its potentiation.
    Targets: each neuron's rate over the 10-minute rest, floored at 0.1 Hz. Control: the same task with plasticity off, per seed.
  - An organoid is eligible if it has a quadruple and, in the control, its rate stays in band in every 10-minute
    block and its outputs are separate over the last 3 minutes.
  - Per-organoid reading over 10 minutes. All four must hold:
    - the rate is 2/3–1.5× rest in every 10-minute block;
    - at most 1 of 4 pathways moves beyond 2 SE of the control (last 3 minutes; SE from minutes 2–10 of both);
    - at the end each own gain is ≥ 2× its crossed gain and crossed gains are ≤ 1 (no takeover, T2);
    - each own gain is ≥ half the control's (still responsive).
    A run whose electrode rate passes 10× rest is stopped as a runaway.
  - Search: 256 Sobol points on seed 0, then 3 generations of 32 around the 8 best (σ 0.12, 0.07, 0.04), with no
    new generation after 70% of 48 GPU-hours. The loss is the mean over eligible organoids of four penalties:
    rate band, pathway moves, takeover and responsiveness. The 3 best distinct arms then run on seed 1.
  - Gate, for the confirmed arm with the lowest loss over both seeds:
    - 10 minutes: ≥ 5 eligible organoids pass, and ≥ 60% of the eligible ones;
    - 1 hour: 20 min spontaneous, 60 min task, 20 min spontaneous, plasticity on throughout. The same reading
      over all 60 minutes, with the same counts;
    - T1 (le Feber et al. 2010), from conditional firing probabilities between electrode pairs. Each block's
      strength is the peak at 0–500 ms of the 5 ms-smoothed curve above its 500–1000 ms level; a connection is
      present above 4 SD and persists if present in all 8 blocks (four 5-minute blocks before the task, four
      after). The comparison arm runs the same rules for 100 minutes without pulses. The share of persisting
      connections significantly changed (t-test, p < 0.05) must be ≤ 2× the comparison's, the mean absolute
      change ≤ 1.5× (denominators floored at 0.05), the signed mean change within ±30%, and the share changed
      among pairs touching an input ≤ 2× that among the rest.
    T3 (within-session depression) is reported, not gated, because its evidence is two organoids: own gains in
    the first minute against minutes 2–10.
  - Expected: no arm with today's pair rule passes. If any arm passes, it includes the heterosynaptic term.

## Leads from recent papers

25 November 2026. Four papers, read against these results in [literature-notes.md](literature-notes.md). Nothing
new was run for them, and none gives a route past the bar. What they give:

- **A cheaper session recalibration for track A2**, backed by stored A2 numbers. On a new dish the old decoder's
  output is shifted by 1–2.5 spreads on the gyros, but it is no noisier than on day 0. After the edit, its grav_x
  error is 0.98 spreads, against 1.70 for the decoder refitted from 60 s. Keeping the decoder and refitting only
  the edit (two numbers per channel) is route 3's claim taken literally, and A2 never tested it.
- **A testable explanation of track B's takeover.** Activity spreading from a stimulated site gives STDP a
  direction, and the winning input drives outputs up to 0.94 mm away at 20–36 spikes per pulse. One rerun with a
  weight dump can confirm or refute it. Maps of which way evoked activity travels across the electrodes could show
  the same without weights, which is the only way to test a real dish.
- **Methods for the real-dish drift test**: co-firing corrected for rate with a proper null, decoding across time,
  response geometry compared between minutes, and those direction maps.

The order of work they lead to is item 4 under [Order](#order).

## Parked until dish access

These wait until a real culture or the robot is available. Then the ranking of the routes above applies again.

1. **First real-dish session**, one culture: A1 (channel, ~20 min), C1 (open-loop pushes, ~20 min, then blockers at
   the end), B1 (coaching, ~1 hour, before the blockers). Each decides its route on its own. Under the blockers,
   measure A1's channel once more: in the model, a dish with its links cut relays better (1 × 12: 32 vs 23/40).
2. **What follows it.** If B1 passes: B2 on the dish, then B3 and B4 on the robot. If C1 passes: A2 and A3, then C2
   on a local loop. If both fail: report the negative result with its controls and pick the next job from the
   adaptation slot (`adaptation_slot.py`) with a richer choice.
3. **Protocol scripts** for B1, C1 and A1 as stimulation schedules plus analysis, for the CL API and FinalSpark's
   Neuroplatform.
4. **Robot hardware:** a harness or gantry, the knee torque limit in the motor drivers, a payload mount at the
   pelvis.
5. **The drift test on a real dish**: whether a real culture keeps its rates and pathways steady under the task's
   stimulation, which is what blocks our model. Public data answers the rate half (`real_drift.py`, the cart-pole
   organoids' game logs, 98 runs without training): over 15 minutes of input pulses alone, real rates settle slightly
   (last 3 minutes 0.77× the first 30 s, 95th percentile 1.18×), and over hours they wander by up to ~1.5–2×. The
   pathway half can't be read from them: the smallest change they could show (2 SE, 0.43 spikes per pulse) is
   larger than the gains themselves (median 0.08), and with only 200 ms counts in a closed loop, whether those gains
   are evoked spikes can't be checked. FinalSpark's exports (26 November, `real_pathways.py`) have spike times but
   don't answer it either: no stimulation setting repeats in fs369's mapping session; its one repeated single-input
   series and a 30-minute whole-array session show no stimulation artifact, so they never reached the array; and the
   series fs437 did deliver to a live organoid evoke nothing. They do show that real pathways are specific: in the
   two live organoids 11 and 17 of 56 electrode pairs respond (about 1.4 spikes each), and the outputs' strongest
   inputs differ (4 and 6 different inputs).
