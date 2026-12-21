# PiEEG Headrest: results

**Scope.** This report covers what was built, every study with its theory
against its result, and what is still open. Each result carries a tag:

| Tag | Meaning |
|---|---|
| **[SIM]** | measured on the simulator (`headrest/sim/`): synthetic EEG, artefacts, road, BLE link and driver |
| **[REAL-PUBLIC]** | measured on public recordings (PiEEG's own Octopus dataset) |
| **[ANALYSIS]** | closed-form or numerical analysis of the design (no data) |
| **[BENCH]** | measured on real boards on a bench. **None yet**: see `BENCH_GUIDE.md` |

Nothing here was measured on a person in a car. The system is a research
prototype, **not a medical device and not safety-rated**. Every number comes
from `python -m headrest study <n>` and can be reproduced; the raw outputs are
in `results/*.json` and the figures in `results/figures/`.

**Inputs that did not arrive.** `headrest_monitor.zip` and the control-design
report were not in the session. The prototype was rebuilt from the brief:
filter chain, (θ+α)/β index, 30 s baseline, 2.5 s smoothing lag, alert levels,
the 1 s blink test and the reported numbers (43 %, 7.5 %). Where my
reconstruction may differ from your code, it is noted below. The CTO's
LinkedIn posts could not be read without signing in, which I did not do. The
items taken from them (chair prototype 3 × Octopus 16, the "Are you human?"
EOG test, octoWatch, the rPPG and affect widgets) are therefore taken from your
brief and are marked unverified in `RESEARCH_NOTE.md`.

## 1. Summary

| Requirement | Status | Evidence |
|---|---|---|
| 1–3 boards, 16–48 ch, time-synced | done | S3: 100 % of samples aligned within 1 sample, drift error ≤ 4.8 ppm [SIM] |
| Per-pin contact quality, automatic electrode selection | done | tests; contact ROC (S4) **not yet validated** |
| Fit-to-drive at start-up (baseline, liveness, identity, GO/CAUTION/NO-GO) | done | S10: rested 8/8 GO, unresponsive 8/8 NO-GO; sleep-deprived start only 4/8 flagged [SIM] |
| Drowsiness, microsleep, attention, fatigue trend with confidence | done | S14: microsleep 6/6, 0 false alarms in 1.2 h, 1.6 s delay [SIM]; drowsiness thresholds **provisional** (S5 not run) |
| Robust to vibration (problem 1, target < 10 % index error) | **partly** | S2: 43 % → 13 % on a typical road (NLMS: 33 %). Meets < 10 % only if ≤ 2 % of the artefact is invisible to the IMU [SIM] |
| Thresholds tuned on real driving EEG (problem 2) | **open** | no public driving dataset reachable from the build environment; S6 confirms the Octopus eyes-closed file shows no alpha rise [REAL-PUBLIC] |
| Human verification (problem 3, 7.5 % slow-responder failures) | **mostly** | S7: v1 reproduced at 6.9 %; v2 0.4 % typical, 1.25 % slow responders (target 1 %), works from the back of the head [ANALYSIS] |
| Alert controller: escalation, hysteresis, settling < 10 s, stable | done | S8: Routh-stable for every driver gain and delay tested, severity reached in 7.8–8.8 s, 1 level change in 10 min of noise [ANALYSIS] |
| CAN-style output | done | `docs/headrest.dbc`, CRC-8 SAE J1850 with data ID, tests |
| Sensor fusion (camera rPPG) and head-off fallback | done | S11: HR error 0.8–1.4 bpm [SIM]; camera RMSSD is biased high |
| Driver dashboard; engineer view with raw, spectra, contact map, logs, record/replay | done | `python -m headrest serve` |
| Everything local, no cloud | done | S12: 0 outbound connections in a 5 min trip with recording [SIM]; loopback-only bind; no network client code (test) |
| Real time at 250 Hz, decision latency < 1 s | done | S14: 2.5 ms per decision at 48 ch (p99), latency 0.70 s; S2: the whole stack runs at 0.036 × real time |
| Simulation, replay and live BLE modes | done | live mode tested against a fake device only: **not yet run on real boards** |

Tests: `python -m pytest tests -q`, 53 passed.

## 2. What changed from the prototype

| Area | Prototype (as described) | Now |
|---|---|---|
| Vibration | no correction; index −43 % on the road | multichannel **RLS** canceller on an accelerometer reference (shared inverse correlation, 6 taps × 3 axes, 20 s memory), with error clipping, divergence reset and windup guard; firmware patch puts an IMU sample into every EEG frame (0xA2) |
| Electrodes | fixed set | per-pin contact score (line pickup, flat, amplitude, rail, spikes, loss) with hysteresis selection, head-on gate, settling guard after re-contact |
| Boards | one | 1–3 boards with per-board clock model (offset + drift from a lower-envelope fit) and loss accounting |
| Index | (θ+α)/β vs a 30 s baseline | same index plus θ/α, relative alpha, IAF and the driver's own history; logistic drowsiness model; separate microsleep detector (CUSUM) |
| Human test | one blink within 1 s | randomised eyes-closed / jaw-clench cues (both visible from the back of the head), 3 s window, truncated SPRT over up to 6 trials |
| Alerts | thresholds | leaky PI demand + Schmitt thresholds, 2 s raise delay, 5 s dwell, microsleep override, CAN output |
| Start-up | baseline only | fit-to-drive state machine with self-test, contact, baseline, liveness and history comparison |

## 3. Studies

### S1 Filter stability and response [ANALYSIS]

**Theory.** The filters are designed as analog prototypes and mapped with a
pre-warped bilinear transform. That map sends the left half-plane into the unit
disc, so a Routh-stable prototype gives a stable digital filter.

| Check | Target | Result | |
|---|---|---|---|
| Routh first column, HP / notch / LP prototypes | 0 sign changes | 0 / 0 / 0 | PASS |
| Max digital pole radius HP / notch / LP | < 1 | 0.982 / 0.979 / 0.765 | PASS |
| Group delay of the chain at 6 / 10 / 20 Hz | < 100 ms | 20 / 16 / 19 ms | PASS |
| 2 % settling after a DC step (re-contact) | < 3 s | 0.79 s | PASS |

### S2 Road vibration vs the drowsiness index (problem 1) [SIM]

**Set-up.** Each run is compared with an identical run (same seed, so EEG, EMG
and noise are sample-identical) whose vibration is not coupled to the
electrodes. Three boards, 43 usable pins, a constant drowsiness level, 60 s
analysed after 40 s of settling, 3 seeds.

**Calibration (assumption).** The transfer from headrest acceleration to
electrode voltage has never been measured. I chose it so that the simulator
reproduces your reported symptom: a first-order electrode tilt at 15 Hz (a
roughly flat 2–20 Hz artefact) and a coupling σc = 9.7 µV per m/s². This gives
exactly a **43 % index drop** with no correction on the "typical" road (0.4 m/s²
RMS vertical). Without the tilt, the body resonances put the artefact in θ/α,
and the index could fall by about 40 % at most, and only with a 20 : 1
artefact. That would not match what you saw.

**Theory.** Neither filter can remove the part of the artefact that is not
linearly predictable from the IMU (the incoherent fraction ρu). If a fraction r
of the artefact power remains in every band, the index ratio is
(1 + r·aθα) / (1 + r·aβ). Here aθα = 0.43 and aβ = 1.25 are the artefact-to-EEG
power ratios measured in this set-up. NLMS has misadjustment μ/(2−μ) and a time
constant of N/μ samples, which is slow for a coloured reference. RLS has excess
error of about N(1−λ)/(1+λ), which is 0.2 % here.

| Check | Target | Result | |
|---|---|---|---|
| Index drop, no correction, typical road | 43 % (your report) | 43 % (49 % worst seed) | calibrated |
| Index error, NLMS (μ 0.05, 16 taps, prototype-style) | < 10 % | 33 % | FAIL |
| Index bias, NLMS, vibration present but **not** coupled | < 2 % | 25 % | FAIL |
| Index error, RLS, ρu = 5 % | < 10 % | 12–15 % (3 seeds) | FAIL |
| Index bias, RLS, vibration not coupled | < 2 % | 1.2 % | PASS |
| RLS on a smooth / typical / rough road | < 10 % | 3.3 % / 12.7 % / 29.8 % (uncorrected 14 / 43 / 62 %) | 1 of 3 |
| Largest ρu that meets < 10 % | measure on the bench | ρu ≤ 2 % | — |
| Whole stack wall time per simulated second, 48 ch | < 1 | 0.036 | PASS |

![S2](../results/figures/s2_vibration.png)

**Reading.**

- The canceller cuts the error by about 3.5× (43 % → 13 %), but it does not
  reach the 10 % target under my 5 % incoherence assumption. It does reach it if
  the IMU sees at least 98 % of the artefact.
- The NLMS result is a finding in its own right. With a memory short enough to
  track contact changes, NLMS fits away part of the narrow-band alpha using the
  narrow-band vibration reference, and its gradient noise lands in β. It biases
  the index by −25 % **even when no vibration reaches the electrodes**. That is
  why RLS is the default.
- The theory is optimistic: at ρu = 5 % it predicts 0.95 and we measure 0.87.
  The effective residual is about 3 × ρu, because the coupling gain also
  changes over time (±20 % over 10–40 s in the simulator) and per-pin medians
  are not band sums.
- I tried a motion-aware pin weighting, which favours pins that vibrate least.
  It helped (−15 % → −11 %), but it moved the index by up to ±10 % on its own,
  because pins carry different index values and the baseline was taken with
  other weights. It is in the code but off by default; it needs per-pin
  baselines first.
- **What decides this on a real car** is ρu: how much of the electrode
  artefact the headrest IMU sees. Measure it on the bench (`BENCH_GUIDE.md` §6).
  If it is above 2 %, the next steps are one IMU per board (each board's own
  reference), adding the gyroscope axes, and per-pin baselines with motion
  weighting.

### S3 Multi-board time sync [SIM]

**Set-up.** Three emulated BLE links with ±50 ppm clocks, connection-event
jitter and Gilbert–Elliott loss. Each board receives the same ramp on the
master timeline, so any misalignment shows up directly.

| Check | Target | Result | |
|---|---|---|---|
| Samples aligned within 1 sample (4 ms), drifts +40/−35/+10 ppm | > 99 % | 100 % | PASS |
| Same, drifts +50/−50/0 ppm | > 99 % | 100 % | PASS |
| Drift estimate error | < 15 ppm | 4.8 / 3.5 ppm | PASS |
| Packet loss handled (marked invalid, not shifted) | — | 0.7 % loss | PASS (tests) |

The IMU cross-correlation refinement (`Synchronizer.refine_with_reference`) is
implemented but **not yet validated**.

### S4 Contact detection ROC [SIM]: **not yet validated**

The contact score and selection are covered by unit tests (dead pin, floating
pin, good pin, hysteresis) and work end to end in every simulated drive (43 of
48 pins selected, re-contact recovery in 2–4 s). The ROC study was not run.

### S5 Threshold tuning on real driving EEG (problem 2): **not run**

Neither SEED-VIG nor Cui et al. 2021 (figshare 14273687) could be downloaded:
the build environment only reaches package registries. **The drowsiness model
weights in `config.py` are provisional**, set by hand for the simulator. This
is the most important open item. The plan in `PLAN.md` stands: posterior
channels only, leave-one-subject-out logistic model, model JSON loaded through
`StateConfig.model_path`.

### S6 Octopus public eyes-closed recording [REAL-PUBLIC]

| Check | Expected | Result | |
|---|---|---|---|
| α power eyes-closed / eyes-open, median of 16 ch | > 1.5 (Berger effect) | 0.64 | FAIL |
| relative α closed / open | > 1.2 | 0.79 | FAIL |

This confirms your problem 2: the published "closed eyes" file has *less*
alpha than the "open eyes" file. Possible causes are swapped labels, eyes not
actually closed, or poor contact. There are only 10 s per condition, which is
too little to tune anything on. **Do not tune thresholds on this file.** The
replay path reads it correctly (`python -m headrest replay closed_eys_Pz.xlsx`).

### S7 Human verification v1 vs v2 (problem 3) [ANALYSIS]

**Theory.** Reaction times follow an ex-Gaussian distribution. v1's false
reject is P(RT > 1 s). v2 caps each trial's log-likelihood ratio at ±2.5 (the
SPRT bounds are ±4.6), so no single trial decides. With a per-trial miss rate
q, the walk is a gambler's ruin and P(reject) = q² / (q² + (1−q)²). After 6
trials the sign of the evidence decides.

| Check | Target | Result | |
|---|---|---|---|
| v1 false reject (μ .45, σ .08, τ .2 s; 1 s window) | reproduce 7.5 % | 6.9 % | PASS |
| v1 false reject, slow responder (τ .5 s) | — | 46 % | — |
| v2 false reject, clench, typical / slow responder | < 1 % | 0.11 % / 0.70 % | PASS |
| v2 false reject, eyes closed, typical / slow | < 1 % | 1.03 % / 2.55 % | FAIL |
| **v2 as deployed (random clench / eyes closed), typical / slow** | < 1 % | **0.40 % / 1.25 %** | PASS / FAIL |
| v2 false accept (no response, or a replay off-cue), all modes | < 1 % | 0.00 % | PASS |

The eyes-closed statistic is weaker than the capped-step theory assumes, so
those trials are not always decisive. If slow responders matter most, use
clench-only (0.70 %). Both challenges work at the back of the head; blink is
kept for forehead boards. Two bugs found during this work are fixed:

- A single trial could decide, because the old per-trial cap of ±6 was above
  the bounds.
- The unequal-variance likelihood scored a strong alpha *decrease* as
  "human". The likelihood is now monotone, with a pooled sd.

The per-trial models are simulation-calibrated and must be re-calibrated on
the bench (§5 of the guide).

### S8 Alert controller [ANALYSIS]

**Model.** Linearised loop (e > 0, no clamp):

- C(s) = kp + ki/(s + 1/τleak)
- G(s) = 1/(τs·s + 1), τs = 2.5 s
- window delay: 1st-order Padé of T/2
- driver: −ka e^(−sd)/(τd·s + 1), τd = 60 s

Alerts reduce drowsiness, which is the negative feedback. Routh is applied to
1 + CGP = 0.

| Check | Target | Result | |
|---|---|---|---|
| Routh, ka 0.1–1, response delay 1–3 s | all stable | all stable; slowest pole −0.013 s⁻¹ | PASS |
| Gain / phase margin (ka 0.3, d 3 s) | > 6 dB, > 45° | 35.8 dB / no crossover | PASS |
| Steady-state error | type 0 by design | the leak makes the integrator lossy: persistent drowsiness keeps a non-zero error, so the level holds instead of creeping up forever | — |
| Time to severity level, step 0.2 → 0.75 / 0.2 → 0.95 | < 10 s | 8.8 s (level 2) / 7.8 s (level 3) | PASS |
| Persistence escalation, 0.2 → 0.75 | ~1 level/min by design | level 3 at 34 s | — |
| De-escalation 0.95 → 0.2 | slow by design | 57 s to level 1 (5 s dwell, 120 s leak) | — |
| Level changes in 10 min at p = 0.52 ± 0.05 (on the level-1 threshold) | ≤ 4 | 1 | PASS |

![S8](../results/figures/s8_step.png)

Two controller bugs found in simulation are fixed. Level 1 could never drop,
because its down-threshold was negative; it is now max(up − hyst, 0.5·up).
Single noisy windows caused chimes; a 2 s raise delay now rejects them, and
microsleep bypasses it.

### S9 Latency [SIM]: reported in S14 and S2

The processing budget is 2.5 ms per decision at 48 channels (p99), against a
200 ms hop. The decision latency is 0.70 s (hop 0.2 s + half the 1 s
microsleep window + processing). The whole stack runs at 0.036 × real time.

### S10 Fit-to-drive [SIM]

| Check | Target | Result | |
|---|---|---|---|
| Rested driver, no history | GO with "no history" note | 8/8 GO | PASS |
| Driver never answers a cue | NO-GO | 8/8 NO-GO | PASS |
| Sleep-deprived start, 2 rested starts as history | CAUTION or NO-GO | 4/8 CAUTION, 4/8 GO | FAIL |
| Duration | 30–60 s + liveness | 61 s | PASS |

Sleepiness *at start-up* is caught only half the time, because the person is
compared with their own history and day-to-day variation is large next to the
sleep-deprivation effect in the simulator. With no history the check says so,
and does not claim to have assessed sleepiness. The monitoring during the drive
is unaffected.

### S11 Camera rPPG [SIM]

| Check | Target | Result | |
|---|---|---|---|
| HR mean absolute error at camera noise 0.02 / 0.04 / 0.08 | < 5 bpm | 0.8 / 0.9 / 1.4 bpm | PASS |
| RMSSD from the camera vs true | report | 57 / 117 / 168 vs 34 ms | biased high |

Heart rate from the camera is usable. HRV from the camera is not, at these
noise levels: beat-timing jitter inflates RMSSD. The fusion layer therefore
caps rPPG confidence at 0.5 and weights it at 0.35, against 1.0 for EEG. When
the head leaves the headrest, the EEG evidence decays with τ = 10 s and the
fused state falls back to the camera and vehicle inputs (tested).

### S12 Privacy [SIM]

| Check | Target | Result | |
|---|---|---|---|
| Outbound connection attempts, 5 min trip with recording | 0 | 0 | PASS |
| Server bind | 127.0.0.1 unless `--allow-lan` | enforced, tested | PASS |
| Network clients or non-loopback URLs in the package | none | none (test) | PASS |

Profiles store derived features only (band-power baselines, IAF, a spectral
template), never raw EEG. Recordings stay in the local data folder, and
deleting a profile needs `--yes`.

### S13 Identity on real EEG [REAL-PUBLIC]: **not run**

This needs a multi-subject dataset (network). Identity is tested on simulated
drivers only. Treat "match / mismatch" as a convenience signal, not a security
feature.

### S14 Microsleep detection [SIM]

Four closed-loop drives with simulated microsleeps (1–8 s), 1.25 h in total:
sleep-deprived × 2, night drive, alert commute.

| Check | Target | Result | |
|---|---|---|---|
| Sensitivity | ≥ 0.75 | 1.00 (6/6) | PASS |
| False alarms | < 2 per hour | 0 in 1.25 h | PASS |
| Delay after onset (median) | < 3 s | 1.6 s | PASS |
| Processing per decision (p99, 48 ch) | < 200 ms | 2.5 ms | PASS |
| Decision latency | < 1 s | 0.70 s | PASS |

On a larger design set (4 seeds × 20 min of forced microsleeps, used to pick
k = 1, h = 8), the sensitivity was 0.79 at 0–1.5 false alarms per hour.
**Both sets are simulated, and the microsleep signature in the simulator (θ, δ
×3, α ×0.5) is an assumption.**

## 4. What is simulated, what is measured

- **Simulated:** the driver, the EEG, the vibration and its coupling, the BLE
  link and the camera. All [SIM] numbers depend on these models. The models are
  documented at the top of each `headrest/sim/*.py` file, and every assumption
  is marked there.
- **Measured on real data:** only S6 (PiEEG's public Octopus files). Protocol
  decoding follows the PiEEG firmware source.
- **Not measured at all:** anything with a real board, a real headrest or a
  real driver.

## 5. Open items, in priority order

1. **Real driving EEG for the drowsiness model (S5).** Allow network access to
   figshare / SEED-VIG, run S5, freeze the weights.
2. **Bench measurement of the vibration transfer and coherence (S2).** This
   decides whether problem 1 is solved (needs ρu ≤ 2 %), or whether per-board
   IMUs, gyroscope axes and per-pin baselines are needed.
3. **First light on real boards.** Gain read-back, self-test, live mode and
   the IMU firmware patch: `BENCH_GUIDE.md`.
4. **Re-calibrate the liveness models on people**, and decide between mixed
   and clench-only challenges for slow responders (S7).
5. **Fit-to-drive sleepiness at start-up (S10):** collect several rested starts
   per driver; consider a reaction-time task during the check.
6. **Contact ROC (S4), identity on real subjects (S13), IMU-based sync
   refinement (S3).**
7. **Per-pin baselines**, then switch on motion-aware pin weighting.
