# Research note: PiEEG hardware for an EEG driver-monitoring headrest

*Date: 20 Dec 2026. Author: lead engineer (Claude). Status: input to the design; every claim is marked with where it came from.*

## 0. How this research was done, and its limits

| Source | Access | What I used it for |
|---|---|---|
| GitHub `pieeg-club/Octopus_16`, `PiEEG-server` (incl. `pieeg.js` 1.2.0), `ironbci_16`, `octoWatch` | **Cloned and read in full** (firmware, SDKs, datasets) | Protocols, ADC settings, pin geometry, data quality, software capabilities |
| Octopus 16 public datasets (`closed_eys_Pz`, `open_yeys_Pz`, `Blinking_Fp`) | **Re-analysed** (script: `studies/s06_octopus_alpha_check.py`) | Problem 2 (the alpha check) |
| docs.pieeg.com, pieeg.com, elecrow.com, Kickstarter, preprints.org | Web search summaries only: this session's network blocks those hosts, so I could not open the pages | Prices, availability, the newer products |
| LinkedIn (`yelabb` recent activity) | **Not reachable.** The activity feed needs a login, there is no browser in this session, and web search found only some posts | Items 2.7–2.12 below are partly **from your brief, unverified by me** |
| TI ADS131M08 datasheet (SBAS950B) | Search summary | Input impedance per gain |
| SEED-VIG (BCMI, SJTU) | Licence request to the lab needed; host blocked | See §4 |

Your attachments (`headrest_monitor.zip` and the control-design report) **did not arrive in this session**: the upload folders were empty. I rebuilt the prototype from the detailed description in your brief (protocol, filter chain, index, alert logic, contact gate, blink test, simulator). Where my reconstruction may differ from your code, the results document says so.

## 1. Product table

| Product | Front end | Ch / rate | Electrodes | Link | Motion sensor | Power / isolation | Price / availability | Fit for the headrest |
|---|---|---|---|---|---|---|---|---|
| **Octopus 16** | 2 × TI ADS131M08, 24-bit, gain 4, OSR 16384 | 16 @ 250 SPS | 18 dry spring-loaded pogo pins (16 + REF + GND) in one 26 mm cluster; pins on two rings, r ≈ 10.5 mm and 5.5 mm (from firmware `COORDS_16_X/Y`) | BLE 5 via XIAO ESP32-S3 (not included); 51-byte frame per sample, 8-bit counter | **None** | 5 V power bank only, **no isolation** | **$250** (Elecrow / PiEEG store; $225–250 in bulk); XIAO, power bank and enclosure ($38) extra. In stock | **Best electrode format available now.** Weak points: no IMU, low ADC input impedance at gain 4, no lead-off detection |
| **Octopus Headband** | 1–3 × Octopus 16 | 16 → 48 | as above | BLE | none | power bank | Listed in the store as "16 → 48 channels", no price found | Closest product to the chair-headrest prototype (3 boards, 48 ch) |
| **IronBCI-16** | 2 × TI ADS1299 (~1 µVpp noise, lead-off detection in silicon) | 16 @ 250 SPS | Wired dry or wet Ag/AgCl on 2.54 mm headers; **REF and BIAS on ear clips** | BLE 5 (STM32WB55); 192-byte notification = 2 samples, **no counter** | **LSM6DS3 accel + gyro on board** | 5 V power bank, isolated DC-DC on the input | Kickstarter reward | Very good front end, but needs a custom headrest electrode harness, and the **IMU is not in the public BLE packet** |
| **IronBCI-16 Pro** | 2 × ADS1299 | 16 @ 250 SPS | as IronBCI-16 | BLE 5 | Accel + gyro + **magnetometer** (marketed); "16-bit accel/gyro, ~40 mA" (founder post, via search) | Galvanic isolation (founder post) | Kickstarter (PiEEG XR campaign, ends 31 Dec 2026): **£250 super-early-bird**, ~£1,000 retail; ship date not published | **The right long-term board for the centre position**, once its IMU protocol is published and it ships (see §3) |
| **PiEEG-16** | 2 × ADS1299, Raspberry Pi 5 shield (SPI) | 16 @ 250+ | Wired | SPI → Pi | none | Pi must run from a battery while worn | $390 (PiEEG store), $450 (Elecrow) | Possible in-car hub plus extra channels, but the whole Pi must then be battery-powered. Not first choice |
| **IronBCI-32** | AD7771 | 32 @ 500 | Wired cap | **USB serial** (921600 Bd) | none | USB from a computer, so it would need an isolated USB link in a car | $480 | Not suitable: wired to the host |
| **PiEEG XR (XR-16)** | 2 × ADS1299 + STM32WB | 8 (+8 occipital strap on XR-16) @ 250 | 10 flat dry Ag/AgCl pads on a Quest 3/3S face gasket | BLE 5 | none known | battery | £499 early bird, £810 after the campaign; Kickstarter funded in 5 days | Wrong form factor. Its forehead pads are the natural home for EOG CAPTCHA tests |
| **octoWatch** | Garmin Connect IQ app for Octopus 16 | 16 @ 250 | n/a | BLE (51-byte frame or compact `0xA1` frame for 20-byte MTU) | n/a | n/a | Free (Connect IQ store) | Useful ideas: compact batched frame, per-channel SQI, drop counter. Its "readiness" score is `1.2·α% + 0.5·β% + SQI/5`, clamped to 40–99, so it **can never say "not ready"**: unsuitable for a go/no-go decision |

### Software

| Component | What it does | Use in the headrest |
|---|---|---|
| **pieeg.js 1.2.0** (MIT) | Web Bluetooth / Web Serial SDK; devices `ironbci-8`, `ironbci-16`, `octopus-16`, `ironbci-32`; DSP chain Hampel → Butterworth band-pass → IIR notch → FFT band powers | One board per page and no IMU decoding. **Our dashboard does not depend on it.** BLE runs in the local Python service, so the UI loads nothing from a CDN |
| **PiEEG-server** (MIT, PyPI `pieeg-server`) | WebSocket `ws://host:1616` JSON frames `{"t","n","channels"}`, dashboard on :1617, LSL, VRChat OSC (:9000), CSV recording, ADS1299 register control, mock EEG | **Has no Octopus 16 driver** (Octopus works only in the browser). We mirror its frame format so PiEEG tools can read our stream locally. Its cloud relay, AI chat and webhooks (IFTTT/Zapier) would break the no-cloud rule and are not used |
| **PiEEG Cloud / octoBridge / Local Bridge** | Browser apps. The Local Bridge forwards browser frames to local OSC (TouchDesigner preset :7000) | Local Bridge pairing needs **PiEEG's cloud signalling server** (6-character code, WebRTC handshake). Signal frames stay local, but the dependency is not acceptable in a car. **Not used** |
| **Octopus Python SDK** (`GUI/SDK_Data_Visual.py`) | bleak client, scan by service UUID, 51-byte parser, counter-gap count, 0.5 Hz HPF + notch | Our live driver is based on it, extended to 3 boards, synchronisation and IMU frames |
| **PiEEG Studio** (in PiEEG-server) | MNE-Python offline analysis, MOABB | Optional for offline work |

### Protocol facts used in the code

- **Octopus 16:** service `4fafc201-1fb5-459e-8fcc-c5c9c331914b`, data notify `beb5483e-…26a8`, command `c0de0001-…26a8`. A frame is `0xA0, counter, ADC1 ch1–8 (3 B BE), ADC2 ch9–16, 0xC0`, and one notification may hold N × 51 B. µV = raw × 1.2 / gain / 8388607 × 1e6, which is 0.0358 µV/count at gain 4. The firmware requests a 7.5 ms connection interval and MTU 256.
- **Octopus command characteristic** (a register bridge): write 1 byte to read a register (the answer comes back as a 3-byte notify), 3 bytes to write, 5 bytes to write with a mask. Each write goes to both ADCs. Two uses: the **self-test** (each `CHn_CFG` MUX set to 01, shorted input, to measure the noise floor), and **setting gain 8** (`GAIN1` and `GAIN2` = `0x3333`).
- **ADS131M08 input impedance is 330 kΩ at gains 1–4** and **≥ 1 MΩ at gain ≥ 8**, where an input precharge buffer switches on (TI SBAS950B). Dry pogo pins on hair sit roughly in the 100 kΩ – few MΩ range, so at the shipped gain 4 the electrode–ADC divider attenuates the signal by 20–80 %. Worse, any vibration that changes contact impedance also changes that gain. **Recommendation: run Octopus at gain 8** (±150 mV range; the largest DC offset in the public data is 28 mV). Verify on the bench first.
- The ADC's DC-block setting (`DCBLOCK = 0xF`, commented "> 1 Hz" in the firmware) is, as I read the datasheet, a first-order HPF with α = 2⁻¹⁵, so f_c ≈ 0.001 Hz at 250 SPS. The DC offsets in the datasets (several mV) are consistent with that reading, so **the software HPF is required**.
- **IronBCI-16:** service `0000fe40-cc7a-482a-984a-7f2ed5b3e58f`, notify `0000fe42-8e22-4541-9d4c-21edae82ed19`; 192 B = 2 samples × 16 ch × 3 B, BE two's complement, no counter and no IMU. Its published dataset ran at about 87 SPS effective because of BLE loss, so **a counter is essential**. There is also a **scale inconsistency**: the IronBCI README says 4.5/2²³ (0.536 µV/count), while pieeg.js and PiEEG-server use 4.5/(2²⁴−1) (0.268 µV/count), a factor of 2. Our driver uses the README value, follows the ADS1299 datasheet LSB formula (2·VREF/gain/2²⁴), and flags the discrepancy.

## 2. Items from the CTO's LinkedIn (per your brief) and what I could confirm

| Item | What I could confirm | Design consequence |
|---|---|---|
| **2.7 Chair-headrest prototype**: 3 × Octopus 16, 48 ch @ 250 Hz | Not found publicly. Consistent with the store's "Octopus Headband 16 → 48 channels" | Our baseline architecture: 3 independent BLE boards, synchronised in software |
| **2.8 "Are you human?" EOG CAPTCHA** | Not found (search shows only unrelated "Are you human" projects). The forehead (Fp) blink recordings exist in the Octopus data | Keep the forehead variant for PiEEG XR / Fp use. **The headrest needs an occipital variant** (§3.3) |
| **2.9 octoWatch** (Garmin, 16 ch, readiness) | Confirmed (repo read). The readiness formula is a clamped heuristic | Not used for go/no-go. Its SQI and drop-counter ideas are reused |
| **2.10 Affect / HRV widget** | Not found | Our fusion module has its own HRV (RMSSD, SDNN, LF/HF) widget |
| **2.11 Camera rPPG heart rate** | Not found. The literature says webcam rPPG tracks mean HR well but per-person HRV less reliably | rPPG (the POS algorithm) is a **fallback channel** with its own confidence, not a primary drowsiness signal |
| **2.12 IronBCI-16 Pro** (EEG + accel + gyro + mag in one protocol) | Product and specs confirmed via the Kickstarter and founder posts. **The combined protocol is not public**: neither pieeg.js 1.2.0, PiEEG-server, nor the IronBCI-16 SDK parses IMU data | See §3.1 |
| **2.13 Brain foundation-model paper** | Rakhmatulin & El Abbassi, *"Does a Brain Foundation Model Work on a Low-Cost 8-Channel Dry EEG Headset? A Pilot Study with PiEEG XR and Meta's Universal Brain Model"*, Preprints.org 202612.1850 (17 Dec 2026). **Riemannian features scored best; the foundation model was close to band power** | We use **band-power and Riemannian-ready features with small, auditable models**. No foundation model in the safety loop |

## 3. Hardware recommendation

### 3.1 Does IronBCI-16 Pro's motion sensor solve the vibration problem?

**In principle yes, today no.** An adaptive noise canceller needs a reference that is (a) correlated with the artifact and (b) time-aligned with the EEG to well under a sample period of the highest artifact frequency (20 Hz → < 5 ms). An IMU on the same board, sampled on the same clock and carried in the **same packet** as the EEG, meets both. That is exactly what "one protocol" promises. Three blockers remain:

1. The IMU packet format is **unpublished**. All public decoders ignore it.
2. The Pro is a **Kickstarter reward** (campaign ends 31 Dec 2026) with no ship date.
3. It uses **wired electrodes with ear-clip REF/BIAS**. A headrest needs a custom pogo-pin array plus REF/BIAS contacts on the headrest wings, which is a mechanical project of its own.

### 3.2 Recommendation

**Phase A (now, for the bench and first car tests): 3 × Octopus 16 (48 ch) plus a reference IMU, at gain 8.**

- Positions: left (O1/PO7), centre (Oz/POz), right (O2/PO8). This is the posterior strip SEED-VIG also uses, and the part of the head a headrest touches.
- Each board keeps its own REF/GND in its cluster, so no ear clips are needed. Each channel is a short (5–10 mm) local derivation. **Consequence:** broad posterior alpha is partly cancelled by the nearby reference. This, plus contact, is a likely reason for the weak alpha in the public data (§4.1). Feature thresholds must be tuned for this montage, not copied from cap EEG.
- **IMU reference, two options, both supported by the software:**
  1. **Recommended: an I²C IMU on the free XIAO pins** (D4 = SDA, D5 = SCL; the Octopus uses D0–D3, D6, D8–D10), sampled in the ADC DRDY task and appended to the same packet. This is a new frame type `0xA2`, 63 bytes, sample-synchronous. I've written the firmware patch (`firmware/octopus16_imu_patch/`); it is **untested on hardware**.
  2. A separate BLE IMU on the headrest frame, or the vehicle IMU via CAN. The software then estimates and removes the latency before the canceller (it adds about 1 sample of alignment error).
- Set **gain 8** over the command characteristic at connect time (automatic, with read-back), and run the **shorted-input self-test** at power-up.
- **Power:** one power bank per board, BLE as the only link. The person is then galvanically separated from the 12 V system. Charging **must** be interlocked away from the occupant: a dock that disconnects the pins, or charging only with the seat empty.
- Cost: 3 × $250 + 3 × XIAO ESP32-S3 + 3 power banks + 1–3 IMU breakouts (≈ $5–15 each). In-car compute: any Linux board with BLE (e.g. a Raspberry Pi 5) running this codebase.

**Phase B (productisation): evaluate IronBCI-16 Pro for the centre position**, ADS1299-class front end (high input impedance, lead-off detection, isolation, on-board IMU), keeping Octopus clusters on the sides or replacing them. Go/no-go criteria:
(a) the IMU protocol is published;
(b) units ship;
(c) a bench A/B against Octopus at gain 8 on the same subject shows better contact-robust SNR.
The software already models the board as a driver plugin, so adding the Pro protocol is one decoder.

**Not recommended for the headrest:** PiEEG-16 (the Pi must then be battery-powered), IronBCI-32 (USB-tethered), PiEEG XR (face gasket).

### 3.3 What can and cannot be measured at the back of the head

| Signal | Back of head (headrest) | Notes |
|---|---|---|
| Posterior alpha / theta (drowsiness, Berger effect) | **Yes, the primary signal** | Reduced in short local derivations; needs per-driver baselines |
| Blinks / EOG | **Mostly no** (µV-level at occipital sites) | The forehead blink CAPTCHA does not transfer. Replaced by an **eyes-closed alpha challenge** and a **jaw-clench EMG challenge** |
| Neck EMG | **Yes, a strong contaminant** of β (13–30 Hz) | Penalises the (θ+α)/β index. Handled by an EMG gate plus a confidence penalty |
| Pulse / ballistocardiogram | Sometimes | Optional liveness cue |
| SSVEP from a dashboard flicker | Yes, strong at Oz | Possible liveness challenge, but flicker carries a photosensitivity risk. Documented, off by default |
| Microsleep | Partially | Theta intrusion with alpha drop-out. EEG alone gives **low-to-medium confidence**; the fusion hook accepts camera eyelid data |

## 4. Data for tuning (problem 2)

### 4.1 The published Octopus eyes-closed recording

Re-analysed (10 s each, 16 ch, 0 lost packets, 250 SPS): the eyes-closed/eyes-open alpha-power ratio has a **median of 0.59 (range 0.33–1.02, 0 of 16 channels above 1.5)**. The "eyes-closed" file has **less** alpha than the "eyes-open" one. If the files were swapped, the ratio would be ≈ 1.7, a normal Berger effect. Either way, these files must not be used to set thresholds. Possible causes: swapped labels, poor contact, or the short local derivation (§3.2).

### 4.2 Public driving datasets

| Dataset | Content | Licence / access | Status in this session |
|---|---|---|---|
| **SEED-VIG** (Zheng & Lu 2017) | 23 subjects, ~2 h simulated driving, 17 EEG (temporal + **posterior**: CP1/2, P1/2, Pz, PO3/4, POz, O1/2, Oz) + forehead EOG, continuous **PERCLOS** labels | Request to the BCMI lab (licence agreement) | **Blocked**: needs your licence request; the host is blocked here |
| **Cao et al. 2019** (Sci. Data 6:19) | 27 subjects, 62 sessions, 32-ch EEG, 90-min lane-keeping with lane-departure events and **reaction times** | CC BY 4.0 (figshare) | Host blocked here (needs `figshare.com`) |
| **Cui et al. 2021** "EEG driver drowsiness dataset" (figshare 14273687) | 2022 × 3-s windows, 11 subjects, 30 ch @ 128 Hz from Cao et al., **alert/drowsy labels from RT** | figshare (CC BY) | Host blocked here. The tuning study (S5) is written to run on it |

**Plan:** the tuning pipeline (`studies/s05_tune_on_real_data.py`) runs on Cui/Cao with **posterior channels only** (the headrest-realistic subset), with leave-one-subject-out evaluation. SEED-VIG gets a loader for when you obtain the licence. I'll ask you to allow the dataset hosts. If that isn't possible, the results document reports the tuning as **not yet run on real data**, and every threshold is labelled provisional.

## 5. Sources

- [pieeg-club/Octopus_16](https://github.com/pieeg-club/Octopus_16), [pieeg-club/PiEEG-server](https://github.com/pieeg-club/PiEEG-server), [pieeg-club/ironbci_16](https://github.com/pieeg-club/ironbci_16), [pieeg-club/octoWatch](https://github.com/pieeg-club/octoWatch) (read locally)
- [Octopus 16 docs](https://docs.pieeg.com/hardware/devices/Octopus_16/), [Octopus 16 store](https://octopus.pieeg.com/), [Elecrow listing](https://www.elecrow.com/octopus-16-brain-computer-interface-with-16-eeg-channel.html), [bciintel review](https://bciintel.com/news/octopus-16-wireless-eeg-bci-pieeg/)
- [PiEEG store](https://www.pieeg.com/store), [PiEEG-16 store page](https://www.pieeg.com/store/pieeg-16), [IronBCI-32](https://www.pieeg.com/hardware/ironbci-32)
- [IronBCI-16 docs](https://docs.pieeg.com/hardware/devices/ironbci-16/), [PiEEG XR Kickstarter](https://www.kickstarter.com/projects/42415505/pieeg-xr-neural-face-interface-for-spatial-computing), [vr.org on PiEEG XR](https://vr.org/articles/pieeg-xr-quest-3-electrode-face-cushion-kickstarter-2026), [cfotech: funded in 5 days](https://cfotech.co.uk/story/pieeg-xr-kickstarter-hits-funding-target-in-five-days)
- [Local Bridge docs](https://docs.pieeg.com/cloud/local-bridge/), [PiEEG Cloud](https://docs.pieeg.com/cloud/), [JavaScript SDK](https://docs.pieeg.com/software/api/javascript-sdk/)
- [Foundation-model pilot study (Preprints.org 202612.1850)](https://www.preprints.org/manuscript/202612.1850)
- [TI ADS131M08 datasheet SBAS950B](https://www.ti.com/lit/gpn/ads131m08)
- [SEED-VIG](https://bcmi.sjtu.edu.cn/~seed/seed-vig.html), [Cao et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6472414), [Cui et al. dataset](https://figshare.com/articles/dataset/EEG_driver_drowsiness_dataset/14273687)
- [rPPG HRV limits (Springer 2026)](https://link.springer.com/article/10.3758/s13428-026-02953-x), [ISO 5982 seat-to-head ranges (Southampton eprint)](https://eprints.soton.ac.uk/72157/1/P2552.pdf)
