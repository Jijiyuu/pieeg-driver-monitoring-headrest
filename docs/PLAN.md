# Build plan: PiEEG Headrest driver monitor

## Signal and control block diagram

```
 ┌───────────── Headrest (battery, BLE only) ─────────────┐        ┌──────────────── In-car computer (local only) ─────────────────────────────┐
 │ Octopus 16 ×1–3 (48 ch) ─ [IMU on XIAO I²C, frame 0xA2] │──BLE──▶│ Decoder ▶ Clock sync (per-board offset + drift, gap fill)                 │
 │ (IronBCI-16 Pro: plug-in decoder when published)        │        │   ▶ HPF 1 Hz ▶ Notch 50 Hz ▶ LPF 30 Hz   (EEG band)                       │
 └─────────────────────────────────────────────────────────┘        │   ▶ NLMS motion canceller (ref = IMU, FIR taps)                            │
                                                                    │   ▶ Per-pin quality ▶ electrode selection (hysteresis)                     │
 Camera (rPPG) ─▶ POS ▶ HR / HRV ─────────────────────────────────▶ │   ▶ Features (2 s Welch, 250 ms hop) ▶ baseline z-scores                   │
 Vehicle CAN (speed, steering) ───────────────────────────────────▶ │   ▶ Estimators: drowsiness, microsleep, attention, fatigue (+ confidence)  │
                                                                    │   ▶ Fusion ▶ Alert controller (leaky integrator + Schmitt + dwell)          │
                                                                    │   ▶ CAN frame (state, level, confidence, CRC) ▶ ADAS                        │
                                                                    │   ▶ Local WebSocket ▶ driver dashboard / engineer view, recorder           │
                                                                    └───────────────────────────────────────────────────────────────────────────┘
       Driver ◀── chime / seat vibration / "take a break" ◀── alert level          (closed loop through the driver)
```

## Modules (Python package `headrest/`)

| Module | Content | Fixes / requirement |
|---|---|---|
| `protocol` | Octopus `0xA0` (51 B), IMU frame `0xA2` (63 B), IronBCI 192 B; N frames per notification; gain-aware µV scale | §3 |
| `sync` | 8-bit counter unwrap, gap fill, per-board clock model by lower-envelope RLS on (index, arrival time), common 250 Hz timeline | 4.1 multi-board |
| `filters` | Streaming SOS filters with state; pole/zero, Routh and group-delay analysis | 5 rules |
| `motion` | Multi-reference NLMS, normalised step, leakage, freeze when contact is lost | **Problem 1** |
| `quality` | Per-pin score from line noise, drift, rails, flat line, kurtosis, EMG and motion residual; top-k selection with hysteresis | 4.1 |
| `features`, `state` | Band powers, (θ+α)/β, θ/α, relative α; per-driver z-scores; drowsiness probability (tuned logistic), microsleep detector, attention, fatigue trend; confidence | 4.3, **Problem 2** |
| `verification` | v1 (blink-on-cue, fixed window) for comparison; v2: SPRT over randomised cues, eyes-closed **alpha** challenge and **jaw-clench** challenge, both work from the back of the head | **Problem 3** |
| `identity` | Spectral template, cosine score, "soft" match only | 4.2 |
| `fit_to_drive` | Self-test → contact → baseline 30–60 s → liveness → identity → GO / CAUTION / NO-GO with reasons | 4.2 |
| `alerts` | 4 levels (none, chime, seat vibration, take a break), escalation, hysteresis, minimum dwell, confidence gating | 4.4 |
| `can_output` | 8-byte frame with counter + CRC-8 (E2E style) and a DBC file; SocketCAN if present, else log | 4.4 |
| `fusion` | POS rPPG, HRV (RMSSD, SDNN, LF/HF), log-odds fusion; EEG-absent fallback | 4.5 |
| `server` | FastAPI on 127.0.0.1 only; WebSocket; **driver view** and **engineer view** (raw, spectra, 48-pin contact map, logs, record/replay); no CDN or remote assets | 4.6–4.8 |
| `sim`, `io`, `live` | Closed-loop driver and vehicle simulator, BLE transport emulator (drift, jitter, loss); recorder and replay; bleak client for 1–3 boards | 4.9 |

## Validation studies (each: theory → measurement → pass/fail)

| # | Study | Pass criterion |
|---|---|---|
| S1 | Filter stability: poles, Routh on analog prototypes, responses, group delay | all poles inside the unit circle; specs met |
| S2 | Road vibration vs drowsiness index, with and without NLMS; convergence, misadjustment, μ bound | index error **< 10 %** |
| S3 | Multi-board sync under ±50 ppm drift, BLE jitter and loss | alignment error < 1 sample |
| S4 | Contact detection ROC; effect of electrode selection | AUC ≥ 0.95 (sim) |
| S5 | Threshold tuning on real driving EEG (posterior channels, leave-one-subject-out) | report AUC / balanced accuracy; thresholds frozen |
| S6 | Octopus public alpha check | documented (done: ratio 0.59) |
| S7 | Human verification v1 vs v2 (FRR on slow responders, FAR against replay or random input) | FRR < 1 %, FAR < 1 % |
| S8 | Alert controller: step response, settling, steady-state error, chattering, closed-loop Routh | settling **< 10 s**, no chattering |
| S9 | Real-time latency and throughput, 48 ch | decision latency **< 1 s**, real-time factor ≪ 1 |
| S10 | Fit-to-drive decisions on simulated rested vs sleep-deprived starts | confusion matrix |
| S11 | rPPG HR error vs noise and motion; continuity when the head leaves the headrest | MAE < 5 bpm (sim) |
| S12 | Privacy: no outbound connection during a full trip | zero non-loopback connects |
| S13 | Identity on real EEG subjects (if the dataset is reachable) | report EER, honestly |

**Labelling rule:** each result is tagged **[SIM]** (synthetic), **[REAL-PUBLIC]** (public data) or **[BENCH]** (your hardware, still to do).
