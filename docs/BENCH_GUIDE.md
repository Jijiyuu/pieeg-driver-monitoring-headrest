# How to run it on your bench

This guide covers first light on real PiEEG boards, the checks to do before
putting anyone in a car seat, and the three measurements the simulator cannot
give you (listed in `RESULTS.md` §5). Allow about an hour for §1–4.

## 0. Safety first

- **Battery only while a person is connected.** Power each board from its own
  battery or power bank. Do not connect a board that touches a person to a
  mains-powered computer by USB (flash firmware with nobody connected), and
  never connect it to the car's 12 V system without a medical-grade isolated
  supply.
- The laptop talks to the boards over Bluetooth only, so it can stay on its
  charger.
- This is a research prototype. It is not a medical device and not
  safety-rated: do not use it to decide whether someone may drive.
- Recordings and profiles are personal data. They stay in `~/.pieeg-headrest`
  (or `--data-dir`). Delete them with `python -m headrest profiles delete <name> --yes`
  and by removing the recording folder.

## 1. Install

Linux with BlueZ, or macOS. Python 3.10 or newer.

```bash
git clone https://github.com/Jijiyuu/pieeg-driver-monitoring-headrest.git
```

```bash
cd pieeg-driver-monitoring-headrest && python -m pip install -e '.[all]'
```

```bash
python -m pytest tests -q
```

All tests should pass. Then try the simulator, which needs no hardware:

```bash
python -m headrest serve
```

Open http://127.0.0.1:8765 and http://127.0.0.1:8765/engineer.

## 2. Find the boards

Switch the boards on, then:

```bash
python -m headrest scan
```

It lists Octopus ("Octopus", "Octopos", "PiEEG", …) and IronBCI devices with
their addresses and signal strength. Note which board sits where in the
headrest: center, left, right.

## 3. First light: one board, no person

```bash
python -m headrest live --addr center=AA:BB:CC:DD:EE:01 --record firstlight
```

On connect, live mode does two things for each Octopus board. Read the results
in the engineer view (status panel) and the terminal.

1. **Gain read-back.** It writes the PGA gain (GAIN1/GAIN2 = 0x3333, gain 8)
   through the command characteristic and reads it back. `gain_verified: true`
   is required. If it is false, the µV scale is wrong: check the firmware
   version (the register bridge must be present) and retry.
2. **Self-test.** It sets every input to *shorted* (MUX 01) for 2 s, measures
   the noise and restores normal inputs. Pass means a median below 1.5 µV RMS
   with the inputs restored. Typical ADS131M08 noise at gain 8 is well under
   1 µV. A failing pin with high noise means a bad board or a power problem.

Then check in the engineer view:

- **Sync table:** loss below 1 %, `bad_bytes` 0, drift within ±100 ppm.
- **Raw traces:** with nothing connected, inputs float: large 50 Hz and the
  contact map shows them as *off*. That is correct.

Stop with Ctrl+C. Add the other boards with
`--addr 'center=…,left=…,right=…'`. With three boards, check the sync table
shows all three with similar loss.

## 4. Signal checks with a person (battery only)

Seat the person against the headrest electrodes, or use a cap with the same
positions for a first check.

| Check | Do | Expect (engineer view) |
|---|---|---|
| Contact | sit back, relax 30 s | most pins *good* on the contact map; line (50 Hz) column below 3 µV |
| Eyes closed | eyes closed 20 s, then open 20 s; press *marker* at each change | posterior alpha (8–13 Hz) clearly higher with eyes closed; the spectrum shows a peak at the IAF |
| Jaw clench | clench for 2 s | EMG column jumps on every pin; pins are not deselected for good (EMG lowers usability, not contact) |
| Head lift | lean forward 5 s, sit back | head-on gate goes *off* within 0.6 s, back on 2–4 s after re-contact; decisions show *uncertain* in between |
| Neck movement | turn the head slowly | spikes column rises on a few pins; selection drops them and takes them back (hysteresis) |

If eyes-closed alpha does **not** rise (as in the public Octopus file, S6),
fix contact first: hair, pressure, pin position. The drowsiness index depends
on this effect.

Then run the full start-up check with the person:

```bash
python -m headrest live --addr … --driver alex --record fit1
```

The driver view walks through contact → 30 s baseline → cues (close eyes at
the tone, clench at the tone) → GO / CAUTION / NO-GO.

## 5. Re-calibrate the liveness models

The per-trial models in `headrest/verification.py: DEFAULT_MODELS` were fitted
in simulation. Re-fit them on 5–10 people.

1. Run the start-up check about 3 times per person with `--record`.
2. In each recording's `events.jsonl`, the `fit_to_drive` event carries
   `liveness_trials`, a list of `{kind, s, llr}`. Those are responses (H1).
3. Collect no-response trials (H0): run the check while the person ignores the
   cues.
4. For each kind, set `(mu0, sd0, mu1, sd1)` to the mean and standard deviation
   of `s` under H0 and H1, then rerun `python -m headrest study 7`. Keep the
   challenge mix that gives a false reject below 1 % for your slowest
   responders. Clench-only is the robust choice.

## 6. Measure the vibration transfer (decides problem 1)

This is the one number the simulator cannot give: ρu, the fraction of the
electrode artefact that the headrest IMU cannot see. RESULTS.md S2 shows that
the index error stays below 10 % on a typical road only if ρu ≤ 2 %.

1. Flash one Octopus with the IMU patch (`firmware/octopus16_imu_patch/`) and
   mount the IMU rigidly on the electrode carrier. Check the 0xA2 frames arrive:
   the engineer view shows the accelerometer trace.
2. Record with a person seated: 60 s with the car parked and the engine off,
   then 60 s on a shaker or a rough road (`--record vib1`). Use a marker at
   the change.
3. Compute the coherence between each pin and the IMU during the vibration
   segment:

```python
from pathlib import Path

import numpy as np
from headrest.io.replay import StreamReplay
from headrest.config import FilterConfig
from headrest.filters import FilterBank
from headrest.motion import coherence_bound

rp = StreamReplay(Path.home() / ".pieeg-headrest/recordings/<stamp>")  # the folder of this recording
blocks = list(rp.blocks(0.1))
eeg = np.vstack([b.eeg for b in blocks]); acc = np.vstack([np.nanmean(b.imu[:, :, :3], axis=1) for b in blocks])
t = np.concatenate([b.t for b in blocks])
x = FilterBank(FilterConfig(), eeg.shape[1]).process(eeg)[0]
seg = t > t[0] + 70            # the vibration part, after the marker
rho = [coherence_bound(x[seg, i], acc[seg], 250.0) for i in range(x.shape[1])]
print("1 - coherence per pin (≈ ρu when the artefact is ≥ 10× the resting EEG):", np.round(rho, 3))
```

4. Then replay the drive and compare the index in the two segments (parked vs
   vibrating, same person, same minute). Run with and without the canceller:

```bash
python -m headrest replay ~/.pieeg-headrest/recordings/<stamp>
```

```bash
python -m headrest --no-motion replay ~/.pieeg-headrest/recordings/<stamp>
```

If the median ρu is above about 0.02, add one IMU per board and the gyroscope
axes as extra references before tuning anything else. `MotionCanceller` takes
any number of reference axes; wiring the gyroscope into the pipeline is not
done yet.

## 7. CAN output

On Linux, use a virtual CAN interface:

```bash
sudo modprobe vcan && sudo ip link add dev vcan0 type vcan && sudo ip link set up vcan0
```

```bash
python -m headrest live --addr … --can vcan0
```

```bash
candump vcan0
```

You should see ID 0x3A0 every 100 ms. Decode it with `docs/headrest.dbc`;
byte 7 is CRC-8 SAE J1850 over bytes 0–6 plus the data ID. The signal is
advisory and not safety-rated: never feed it to a function that acts on the
vehicle without your own safety case.

## 8. Recording and replay

- Recordings hold the raw BLE notifications with arrival times, plus decisions
  and events (`stream.bin`, `decisions.jsonl`, `events.jsonl`, `meta.json`).
  Replaying runs the same pipeline on the same bytes, so you can change a
  parameter and compare.
- `python -m headrest serve --mode replay --replay <dir>` shows a recording in
  the dashboard.
- Octopus GUI exports (`.xlsx` / `.csv`) replay too, as
  `python -m headrest replay file.xlsx`.

## 9. Troubleshooting

| Symptom | Likely cause |
|---|---|
| Board not found by `scan` | already connected to another app (Octopus GUI); Bluetooth off; board asleep |
| `gain_verified: false` | firmware without the command bridge; write did not reach ADC2 |
| Loss above 1 %, drift jumps | interference, distance; on ESP32-C3 widen the connection interval (see the comment in the firmware) |
| Every pin *off* with a person seated | no contact (hair), or the head-on gate needs more pins: check the line column |
| Alpha does not rise with eyes closed | contact or position; do not tune thresholds until it does |
| Dashboard empty | the browser is on another machine: the server binds to 127.0.0.1 by design; use `--allow-lan` only on a closed network |
