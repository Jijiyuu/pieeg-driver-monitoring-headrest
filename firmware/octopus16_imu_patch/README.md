# Octopus 16 + IMU firmware patch (UNTESTED ON HARDWARE)

**Status:** written and reviewed but not yet flashed on a board. It compiles
against nothing here, because there is no ESP32 toolchain in this
environment. Treat it as a starting point for the bench and check it with the
steps below before trusting it.

## Why

Road vibration (2–20 Hz) reaches the electrodes through the headrest. The NLMS
canceller in `headrest/motion.py` removes it if it has a *motion reference
that is sample-synchronous with the EEG*. The stock Octopus 16 has no motion
sensor. IronBCI-16 Pro does have one (accelerometer, gyroscope, magnetometer),
but its BLE stream format for motion data is not published (see
`docs/RESEARCH_NOTE.md`). This patch adds a €5 LSM6DS3 breakout to an Octopus
board and sends one IMU sample with every EEG sample.

## Hardware

| LSM6DS3 / LSM6DS3TR-C breakout | XIAO ESP32-C3 |
|---|---|
| VCC (3.3 V) | 3V3 |
| GND | GND |
| SDA | D4 (GPIO6) |
| SCL | D5 (GPIO7) |
| SDO/SA0 | GND (address 0x6A) or 3V3 (0x6B) |

D4 and D5 are not used by the stock firmware (it uses D0–D3, D6, D8–D10).
Mount the breakout **rigidly on the electrode carrier in the headrest**, not on
the car body: the reference must see the same motion as the electrodes.

## Wire format

One extra frame type; the stock 0xA0 frame is unchanged and is still sent
if no IMU answers at boot.

```
0xA2 | counter | 48 B EEG (16 x int24 BE) | ax ay az gx gy gz (int16 BE) | 0xC0   = 63 bytes
```

Scales: ±4 g (0.122 mg/LSB), ±500 dps (17.5 mdps/LSB). The decoder is
`headrest/protocol.py: decode_octopus`. A notification of 63 bytes needs an
ATT MTU of at least 66; the stock 51-byte frame already needs MTU negotiation,
which BlueZ/bleak do automatically.

## Apply

```bash
cd Octopus_16/Framework
patch -p1 < /path/to/pieeg-headrest/firmware/octopus16_imu_patch/octopus16_imu.patch
```

The patch is against `XIAO_ESP_32_C3.ino` from github.com/pieeg-club/Octopus_16
(commit 015c591). Flash it with the same Arduino settings as the stock firmware.

## Bench check (do these before using it in the car)

1. Serial monitor at 115200: expect `IMU found at 0x6A` at boot.
2. `python -m headrest scan`, then `python -m headrest live --addresses <MAC>`;
   the engineer view (`/engineer`) shows an accelerometer trace. Lying flat,
   az should read about +9.8 m/s² and ax, ay about 0.
3. Tap the board: the tap must appear on the accelerometer trace in the same
   0.1 s as the electrode artefact (that is what "sample-synchronous" means).
4. Check packet loss in the engineer view's sync table: it must stay below 1 %
   with the longer frame. If it rises, widen the connection interval as the
   comment in the stock firmware suggests.
