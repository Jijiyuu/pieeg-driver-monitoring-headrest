import numpy as np
import pytest

from headrest import protocol as P


def test_octopus_roundtrip_a0(rng):
    raw = rng.integers(-0x7FFFFF, 0x7FFFFF, (5, 16)).astype(np.int32)
    data = b"".join(P.encode_octopus(i, raw[i]) for i in range(5))
    assert len(data) == 5 * P.LEN_EEG
    d = P.decode_octopus(data)
    assert np.array_equal(d.raw, raw)
    assert list(d.counter) == [0, 1, 2, 3, 4]
    assert d.bad_bytes == 0


def test_octopus_a2_imu_and_mixed_frames(rng):
    raw = rng.integers(-1000, 1000, (2, 16)).astype(np.int32)
    imu = np.array([0.5, -0.2, 9.81, 10.0, -3.0, 0.0])
    data = P.encode_octopus(7, raw[0], imu) + P.encode_octopus(8, raw[1])
    d = P.decode_octopus(data)
    assert np.array_equal(d.raw, raw)
    assert np.allclose(d.imu[0, :3], imu[:3], atol=P.ACC_G_PER_LSB * P.G)
    assert np.allclose(d.imu[0, 3:], imu[3:], atol=P.GYRO_DPS_PER_LSB)
    assert np.all(np.isnan(d.imu[1]))


def test_octopus_resync_after_garbage(rng):
    raw = rng.integers(-1000, 1000, (2, 16)).astype(np.int32)
    data = b"\x01\x02\xff" + P.encode_octopus(1, raw[0]) + P.encode_octopus(2, raw[1])
    d = P.decode_octopus(data)
    assert len(d.raw) == 2 and d.bad_bytes == 3


def test_ironbci_roundtrip(rng):
    raw = rng.integers(-0x7FFFFF, 0x7FFFFF, (2, 16)).astype(np.int32)
    d = P.decode_ironbci(P.encode_ironbci(raw))
    assert np.array_equal(d.raw, raw) and np.all(d.counter == -1)


def test_scales():
    # Octopus at the shipped gain 4: 0.0358 µV / count (prototype formula)
    assert P.uv_per_count_ads131(4) == pytest.approx(1.2 / 4 / 8388607 * 1e6)
    assert P.uv_per_count_ads131(8) == pytest.approx(P.uv_per_count_ads131(4) / 2)
    assert P.uv_per_count_ads1299(1) == pytest.approx(2 * 4.5 / 2**24 * 1e6)


def test_register_helpers():
    assert P.gain_register_value(8) == 0x3333
    assert P.gain_register_value(4) == 0x2222
    assert P.ch_cfg_reg(0) == 0x09 and P.ch_cfg_reg(7) == 0x09 + 35
    assert P.cmd_write(0x04, 0x3333) == bytes([0x04, 0x33, 0x33])
    assert P.cmd_write_masked(0x09, 1, 3) == bytes([0x09, 0, 1, 0, 3])
    assert P.parse_cmd_reply(bytes([4, 0x33, 0x33])) == (4, 0x3333)
    with pytest.raises(ValueError):
        P.ch_cfg_reg(8)


def test_firmware_patch_byte_order_matches_decoder():
    """Mirror the C repacking in firmware/octopus16_imu_patch: LSM6DS3 burst read from
    OUTX_L_G gives little-endian gx gy gz ax ay az; the frame wants big-endian ax..gz."""
    from headrest.protocol import ACC_G_PER_LSB, FOOTER, FRAME_EEG_IMU, G, GYRO_DPS_PER_LSB, decode_octopus
    vals = {"gx": 100, "gy": -200, "gz": 300, "ax": 8197, "ay": -8197, "az": 1234}
    imu_raw = b"".join(int(vals[k]).to_bytes(2, "little", signed=True) for k in ("gx", "gy", "gz", "ax", "ay", "az"))
    order = [3, 4, 5, 0, 1, 2]
    packed = bytearray(12)
    for j, o in enumerate(order):
        packed[2 * j] = imu_raw[2 * o + 1]
        packed[2 * j + 1] = imu_raw[2 * o]
    frame = bytes([FRAME_EEG_IMU, 7]) + bytes(48) + bytes(packed) + bytes([FOOTER])
    d = decode_octopus(frame)
    assert d.imu is not None and d.counter[0] == 7
    acc = d.imu[0, :3] / (ACC_G_PER_LSB * G)
    gyr = d.imu[0, 3:] / GYRO_DPS_PER_LSB
    assert np.allclose(acc, [8197, -8197, 1234]) and np.allclose(gyr, [100, -200, 300])
