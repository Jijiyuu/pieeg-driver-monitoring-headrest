# PiEEG Headrest

EEG driver monitoring from dry electrodes in a car headrest, built on PiEEG
boards (1–3 × Octopus 16 or IronBCI-16, 16–48 channels at 250 Hz). It reads the
back of the head with no cap, no gel and no set-up, and tells the car:

- **fit to drive?** at start-up: GO / CAUTION / NO-GO after a 30–60 s baseline and a liveness check;
- **drowsiness, microsleep, attention and fatigue trend**, each with a confidence value;
- **who is driving** (local template match) and **is it a live person** (cue-response test);
- **when to warn**: chime → seat vibration → "take a break", with escalation and hysteresis;
- **an advisory driver-state signal** for driver-assistance systems, on CAN (`docs/headrest.dbc`).

Everything runs on the car's own computer. The dashboard binds to 127.0.0.1 only,
there are no network clients in the package, and no cloud. **Brain data never
leaves the vehicle.** Recordings and driver profiles stay in a local folder.

> **Status, honestly.** This is a research prototype. It is **not a medical
> device and not a safety-rated system**. The software is tested, but nearly all
> numbers in [`docs/RESULTS.md`](docs/RESULTS.md) come from a simulator, not from
> people in cars. The drowsiness model is fitted on public driving EEG (11
> drivers in a driving simulator, wet electrodes; AUC 0.77 on unseen drivers)
> but has not been validated on dry headrest electrodes. Each result is tagged [SIM], [REAL-PUBLIC],
> [BENCH] or [ANALYSIS]. The live BLE mode is implemented and tested against a
> fake device, but has not run on a real board yet.

## Quick start

```bash
cd pieeg-headrest
python -m pip install -e '.[all]'
```

```bash
python -m headrest serve
```

Then open http://127.0.0.1:8765 (driver view) and http://127.0.0.1:8765/engineer
(engineer view). The default is a simulated 48-channel night drive with a
simulated driver.

Every feature has one command:

| What | Command |
|---|---|
| Simulated drive in the terminal (no browser) | `python -m headrest sim --minutes 5 --scenario night_drive --road typical` |
| Dashboard on a simulated drive | `python -m headrest serve --scenario sleep_deprived --speed 5` |
| Start-up fit-to-drive check | `python -m headrest fit-check --driver alex --enroll` |
| Find boards over Bluetooth | `python -m headrest scan` |
| Live boards → dashboard | `python -m headrest live --addr 'center=AA:BB:CC:DD:EE:01,left=…,right=…'` |
| Live with CAN output and recording | `python -m headrest live --addr … --can vcan0 --record bench1` |
| Replay a recording or an Octopus xlsx/csv | `python -m headrest replay recordings/<stamp>` or `… replay closed_eys_Pz.xlsx` |
| Replay in the dashboard | `python -m headrest serve --mode replay --replay <path>` |
| Local driver profiles | `python -m headrest profiles list` · `… profiles delete alex --yes` |
| CAN database | `python -m headrest dbc > headrest.dbc` |
| Validation studies | `python -m headrest study all` (or `study 2`, `--quick`) |
| Tests | `python -m pytest tests -q` |

Global options: `--data-dir` (default `~/.pieeg-headrest`), `--mains 60` in the
Americas, `--no-motion` to switch the vibration canceller off.

## How it works

```
 BLE notifications (1-3 boards, 0xA0 / 0xA2 frames, IronBCI 192 B)
   │ decode + counters + loss                                  protocol.py, live/ble.py
   ▼
 Synchronizer: per-board clock model (offset + drift), 1-sample alignment     sync.py
   ▼
 FilterBank: HP 1 Hz → notch 50 Hz → LP 30 Hz; EMG 55-95 Hz side path     filters.py
   ▼
 Motion canceller: multichannel RLS on the accelerometer reference        motion.py
   ▼
 Quality: contact per pin, automatic electrode selection, head-on gate   quality.py
   ▼
 Features (2 s window, 0.2 s hop): θ α β δ, (θ+α)/β, θ/α, IAF             features.py
   ▼
 State: drowsiness (logistic), microsleep (CUSUM), attention, fatigue      state.py
   ▼                ▲ camera rPPG HR/HRV, eyelid, vehicle (fusion hooks)  fusion/
 Fusion: confidence-weighted log-opinion pool, holds when the head is off
   ▼
 Alert controller: leaky PI + level thresholds with hysteresis, dwell     alerts.py
   ▼
 Outputs: driver dashboard, engineer view, CAN 0x3A0 (CRC-8), recording   server/, can_output.py, io/
```

Start-up: `fit_to_drive.py` runs self-test → contact → baseline → liveness
(`verification.py`) → decision, compares with the driver's own history
(`identity.py`), and saves only derived features (no raw EEG) to the profile.

## Layout

```
headrest/            the package (see the diagram above)
  sim/               simulator: driver model, EEG + artefacts, road vibration, BLE link, camera
  server/            FastAPI app + static dashboard (no CDN, CSP 'self')
  live/              bleak BLE client with register bridge, self-test, reconnect
  io/                recorder (raw notifications + decisions) and replay
studies/             validation studies S1-S14 -> results/*.json, results/figures/
tests/               pytest suite (53 tests)
firmware/            Octopus 16 + IMU patch (untested on hardware)
docs/                RESEARCH_NOTE.md, PLAN.md, RESULTS.md, BENCH_GUIDE.md, headrest.dbc
```

## Safety while worn

Run boards on **battery only** while a person is connected: never on a USB
cable from a mains-powered computer, and never on a car's 12 V system without a
medical-grade isolated supply. See `docs/BENCH_GUIDE.md`.

## Documents

- [`docs/RESEARCH_NOTE.md`](docs/RESEARCH_NOTE.md): PiEEG hardware survey and recommendation
- [`docs/RESULTS.md`](docs/RESULTS.md): what changed, every study with theory vs result, what is still open
- [`docs/BENCH_GUIDE.md`](docs/BENCH_GUIDE.md): how to run it on your bench

## License

MIT, see [`LICENSE`](LICENSE). One exception: the context lines inside
`firmware/octopus16_imu_patch/octopus16_imu.patch` come from PiEEG's
Octopus_16 firmware, which is published without a license; they are not
covered by this project's license. Only the added lines are.
