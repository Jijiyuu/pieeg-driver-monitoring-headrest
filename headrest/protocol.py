"""Wire protocols of the PiEEG boards, decoders and encoders.

Octopus 16 (firmware Octopus_16/Framework/XIAO_ESP_32_S6.ino):
    frame 0xA0, 51 bytes: 0xA0 | counter | ADC1 ch1-8 (8 x 3 B BE) | ADC2 ch9-16 | 0xC0
    One BLE notification may carry N concatenated frames.
    uV = raw * 1.2 / gain / 8388607 * 1e6   (0.0358 uV/count at the shipped gain 4)

Octopus 16 + IMU (this project, firmware/octopus16_imu_patch, UNTESTED ON HARDWARE):
    frame 0xA2, 63 bytes: 0xA2 | counter | 48 B EEG | ax ay az (int16 BE) | gx gy gz (int16 BE) | 0xC0
    The IMU sample is read in the same DRDY task as the EEG sample, so the
    motion reference is sample-synchronous with the EEG (what the NLMS needs).
    Scales follow the LSM6DS3 at +-4 g / +-500 dps (same family as IronBCI-16).

IronBCI-16 (ironbci_16/README.md):
    notification of 192 bytes = 2 samples x 16 ch x 3 B, BE two's complement,
    no framing, no counter, no IMU.  uV = raw * 2*VREF/gain/2^24 (ADS1299 LSB);
    note pieeg.js / PiEEG-server use 4.5/(2^24-1), half of the README value.

Command characteristic (Octopus): register bridge to both ADS131M08.
    1 byte  [addr]                -> read  (answer: notify [addr, hi, lo] from ADC1)
    3 bytes [addr, hi, lo]        -> write
    5 bytes [addr, hi, lo, mh, ml]-> masked write
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---- Octopus 16 ---------------------------------------------------------------
OCTO_SERVICE = "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
OCTO_DATA = "beb5483e-36e1-4688-b7f5-ea07361b26a8"
OCTO_CMD = "c0de0001-36e1-4688-b7f5-ea07361b26a8"
OCTO_NAME_PREFIXES = ("Octopus", "Octopos", "PiEEG", "bioron", "FE-Gamepad")

FRAME_EEG = 0xA0
FRAME_EEG_IMU = 0xA2
FOOTER = 0xC0
LEN_EEG = 51
LEN_EEG_IMU = 63
N_CH = 16

ACC_G_PER_LSB = 0.122e-3      # LSM6DS3 +-4 g
GYRO_DPS_PER_LSB = 17.5e-3    # LSM6DS3 +-500 dps
G = 9.80665

# ---- IronBCI-16 ---------------------------------------------------------------
IRON_SERVICE = "0000fe40-cc7a-482a-984a-7f2ed5b3e58f"
IRON_NOTIFY = "0000fe42-8e22-4541-9d4c-21edae82ed19"
IRON_NAME_PREFIXES = ("IRONBCI", "IronBCI", "EAREEG")

# ---- ADS131M08 registers (TI SBAS950B) -----------------------------------------
REG_ID = 0x00
REG_STATUS = 0x01
REG_MODE = 0x02
REG_CLOCK = 0x03
REG_GAIN1 = 0x04   # PGA gain ch0-3, 3 bits per channel at bits 2:0, 6:4, 10:8, 14:12
REG_GAIN2 = 0x05   # PGA gain ch4-7
REG_CFG = 0x06
MUX_NORMAL, MUX_SHORTED, MUX_DC_POS, MUX_DC_NEG = 0, 1, 2, 3
GAIN_CODES = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4, 32: 5, 64: 6, 128: 7}


def ch_cfg_reg(ch: int) -> int:
    """Address of CHn_CFG (n = 0..7): 0x09 + 5 n."""
    if not 0 <= ch < 8:
        raise ValueError("ADS131M08 has channels 0..7")
    return 0x09 + 5 * ch


def gain_register_value(gain: int) -> int:
    code = GAIN_CODES[gain]
    return code | (code << 4) | (code << 8) | (code << 12)


def cmd_read(addr: int) -> bytes:
    return bytes([addr & 0xFF])


def cmd_write(addr: int, value: int) -> bytes:
    return bytes([addr & 0xFF, (value >> 8) & 0xFF, value & 0xFF])


def cmd_write_masked(addr: int, value: int, mask: int) -> bytes:
    return bytes([addr & 0xFF, (value >> 8) & 0xFF, value & 0xFF, (mask >> 8) & 0xFF, mask & 0xFF])


def parse_cmd_reply(data: bytes) -> tuple[int, int] | None:
    if len(data) != 3:
        return None
    return data[0], (data[1] << 8) | data[2]


def uv_per_count_ads131(gain: int = 4) -> float:
    return 1.2 / gain / 8388607.0 * 1e6


def uv_per_count_ads1299(gain: int = 1, vref: float = 4.5) -> float:
    return 2.0 * vref / gain / 2**24 * 1e6


# ---- decoding --------------------------------------------------------------------
@dataclass
class Decoded:
    counter: np.ndarray      # (n,) uint8 counters, or -1 when the protocol has none
    raw: np.ndarray          # (n, 16) int32 ADC counts
    imu: np.ndarray | None   # (n, 6) float: ax, ay, az [m/s^2], gx, gy, gz [deg/s]; NaN rows if absent
    bad_bytes: int = 0       # bytes skipped while re-synchronising


def _int24_be(b: np.ndarray) -> np.ndarray:
    """b: (..., 3) uint8 -> int32 two's complement."""
    v = (b[..., 0].astype(np.int32) << 16) | (b[..., 1].astype(np.int32) << 8) | b[..., 2].astype(np.int32)
    return np.where(v & 0x800000, v - 0x1000000, v).astype(np.int32)


def _int16_be(b: np.ndarray) -> np.ndarray:
    v = (b[..., 0].astype(np.int32) << 8) | b[..., 1].astype(np.int32)
    return np.where(v & 0x8000, v - 0x10000, v).astype(np.int32)


def decode_octopus(data: bytes | bytearray) -> Decoded:
    """Decode one BLE notification holding any mix of 0xA0 / 0xA2 frames.

    Mis-aligned bytes are skipped one at a time until a valid header/footer
    pair is found, so a corrupted frame costs one sample, not the stream.
    """
    buf = np.frombuffer(bytes(data), dtype=np.uint8)
    counters, raws, imus = [], [], []
    i, bad, n = 0, 0, len(buf)
    while i < n:
        h = buf[i]
        if h == FRAME_EEG and i + LEN_EEG <= n and buf[i + LEN_EEG - 1] == FOOTER:
            fr = buf[i:i + LEN_EEG]
            counters.append(int(fr[1]))
            raws.append(_int24_be(fr[2:50].reshape(16, 3)))
            imus.append(np.full(6, np.nan))
            i += LEN_EEG
        elif h == FRAME_EEG_IMU and i + LEN_EEG_IMU <= n and buf[i + LEN_EEG_IMU - 1] == FOOTER:
            fr = buf[i:i + LEN_EEG_IMU]
            counters.append(int(fr[1]))
            raws.append(_int24_be(fr[2:50].reshape(16, 3)))
            m = _int16_be(fr[50:62].reshape(6, 2)).astype(float)
            imus.append(np.concatenate([m[:3] * ACC_G_PER_LSB * G, m[3:] * GYRO_DPS_PER_LSB]))
            i += LEN_EEG_IMU
        else:
            i += 1
            bad += 1
    if not raws:
        return Decoded(np.zeros(0, np.int16), np.zeros((0, N_CH), np.int32), None, bad)
    imu = np.vstack(imus)
    return Decoded(np.asarray(counters, np.int16), np.vstack(raws),
                   None if np.isnan(imu).all() else imu, bad)


def encode_octopus(counter: int, raw: np.ndarray, imu: np.ndarray | None = None) -> bytes:
    """Encode one sample (used by the simulator / transport emulator and tests).

    raw: (16,) int counts. imu: (6,) [m/s^2 x3, deg/s x3] or None for a 0xA0 frame.
    """
    raw = np.clip(np.asarray(raw, np.int64), -0x800000, 0x7FFFFF) & 0xFFFFFF
    eeg = np.empty((16, 3), np.uint8)
    eeg[:, 0] = (raw >> 16) & 0xFF
    eeg[:, 1] = (raw >> 8) & 0xFF
    eeg[:, 2] = raw & 0xFF
    if imu is None:
        return bytes([FRAME_EEG, counter & 0xFF]) + eeg.tobytes() + bytes([FOOTER])
    acc = np.round(np.asarray(imu[:3]) / G / ACC_G_PER_LSB)
    gyr = np.round(np.asarray(imu[3:6]) / GYRO_DPS_PER_LSB)
    m = np.clip(np.concatenate([acc, gyr]), -32768, 32767).astype(np.int64) & 0xFFFF
    mb = np.empty((6, 2), np.uint8)
    mb[:, 0] = (m >> 8) & 0xFF
    mb[:, 1] = m & 0xFF
    return bytes([FRAME_EEG_IMU, counter & 0xFF]) + eeg.tobytes() + mb.tobytes() + bytes([FOOTER])


def decode_ironbci(data: bytes | bytearray, n_ch: int = 16) -> Decoded:
    buf = np.frombuffer(bytes(data), dtype=np.uint8)
    per = n_ch * 3
    n = len(buf) // per
    raw = _int24_be(buf[: n * per].reshape(n, n_ch, 3)) if n else np.zeros((0, n_ch), np.int32)
    return Decoded(np.full(n, -1, np.int16), raw, None, len(buf) - n * per)


def encode_ironbci(raw: np.ndarray) -> bytes:
    raw = np.clip(np.asarray(raw, np.int64), -0x800000, 0x7FFFFF) & 0xFFFFFF
    out = np.empty(raw.shape + (3,), np.uint8)
    out[..., 0] = (raw >> 16) & 0xFF
    out[..., 1] = (raw >> 8) & 0xFF
    out[..., 2] = raw & 0xFF
    return out.tobytes()
