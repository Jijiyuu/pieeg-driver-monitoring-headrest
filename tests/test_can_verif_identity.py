import re
import numpy as np
import pytest

from headrest.can_output import DBC, DriverStateMsg, crc8_j1850, decode, encode
from headrest.identity import DriverProfile, similarity, template_from_spectra
from headrest.verification import SPRT, exgauss_tail, gauss_llr, DEFAULT_MODELS


def test_crc8_j1850_check_value():
    # SAE J1850 CRC-8 check value for "123456789" is 0x4B
    assert crc8_j1850(b"123456789") == 0x4B


def test_can_roundtrip_and_crc():
    m = DriverStateMsg("DROWSY", 2, 5, "CAUTION", True, 0.73, 0.9, None, 3, 1, 9, 2)
    data = encode(m)
    d = decode(data)
    assert d.state == "DROWSY" and d.level == 2 and d.adas_flags == 5 and d.fit_to_drive == "CAUTION"
    assert d.drowsiness == pytest.approx(0.73, abs=0.004) and d.attention is None
    assert d.sources == 3 and d.id_match == 1 and d.counter == 9 and d.microsleeps == 2
    for bit in range(56):
        bad = bytearray(data)
        bad[bit // 8] ^= 1 << (bit % 8)
        with pytest.raises(ValueError):
            decode(bytes(bad))
    with pytest.raises(ValueError):  # wrong data ID (message ID) is detected too
        decode(data, msg_id=0x3A1)


def test_dbc_layout_matches_encoder():
    m = DriverStateMsg("MICROSLEEP", 3, 6, "NO-GO", False, 0.5, 0.25, 1.0, 1, 2, 7, 15)
    v = int.from_bytes(encode(m), "little")
    sig = {}
    for line in DBC.splitlines():
        line = line.strip()
        if line.startswith("SG_"):
            name = line.split()[1]
            m_ = re.search(r":\s*(\d+)\|(\d+)@", line)
            start, length = int(m_.group(1)), int(m_.group(2))
            sig[name] = (v >> int(start)) & ((1 << length) - 1)
    assert sig["State"] == 4 and sig["AlertLevel"] == 3 and sig["AdasFlags"] == 6 and sig["FitToDrive"] == 3
    assert sig["Drowsiness"] == 125 and sig["Confidence"] == 62 and sig["Attention"] == 250
    assert sig["SourceMask"] == 1 and sig["DriverIdMatch"] == 2 and sig["RollingCounter"] == 7
    assert sig["MicrosleepCount"] == 15


def test_v1_failure_rate_reproduces_prototype():
    # prototype: one blink within 1.0 s; ex-Gaussian RT (0.45, 0.08, 0.20) -> ~7.4 % slow responders fail
    assert exgauss_tail(1.0, 0.45, 0.08, 0.20) == pytest.approx(0.074, abs=0.01)
    # v2 window 3 s: even a very slow responder (tau 0.5) misses < 1 %
    assert exgauss_tail(3.0, 0.45, 0.08, 0.50) < 0.01


def test_sprt_decisions():
    s = SPRT()
    for _ in range(3):
        d = s.add(gauss_llr(DEFAULT_MODELS["clench"][2], DEFAULT_MODELS["clench"]))
    assert d == "human"
    s = SPRT()
    for _ in range(4):
        d = s.add(gauss_llr(DEFAULT_MODELS["clench"][0], DEFAULT_MODELS["clench"]))
    assert d == "reject"
    assert SPRT().upper == pytest.approx(np.log(99))


def test_identity_template_and_store(tmp_store, rng):
    f = np.arange(0, 125.5, 0.5)
    base = -np.log10(1 + f) + 0.5 * np.exp(-((f - 10) / 1.5) ** 2)
    other = -np.log10(1 + f) + 0.5 * np.exp(-((f - 8) / 1.5) ** 2) + 0.3 * np.exp(-((f - 20) / 3) ** 2)
    a = template_from_spectra(f, [base + 0.02 * rng.standard_normal(len(f)) for _ in range(20)])
    b = template_from_spectra(f, [base + 0.02 * rng.standard_normal(len(f)) for _ in range(20)])
    c = template_from_spectra(f, [other + 0.02 * rng.standard_normal(len(f)) for _ in range(20)])
    assert similarity(a, b) > 0.9 > similarity(a, c)
    tmp_store.save(DriverProfile("alice", template=list(a)))
    tmp_store.save(DriverProfile("bob", template=list(c)))
    who, score, _ = tmp_store.identify(b)
    assert who == "alice" and score > 0.9
    tmp_store.delete("bob")
    assert tmp_store.list() == ["alice"]
