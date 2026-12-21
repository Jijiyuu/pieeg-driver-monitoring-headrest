import numpy as np
from scipy import signal

from headrest.config import FilterConfig
from headrest.filters import (FilterBank, StreamingSOS, analog_prototype, design_hp, design_lp, design_notch,
                              routh_stable, sos_poles)


def test_all_filters_stable():
    cfg = FilterConfig()
    for sos in (design_hp(cfg), design_lp(cfg), design_notch(50, 30, 250)):
        assert np.all(np.abs(sos_poles(sos)) < 1.0)
    for kind in ("hp", "lp"):
        b, a = analog_prototype(kind, cfg)
        ok, changes = routh_stable(a)
        assert ok and changes == 0


def test_routh_detects_unstable():
    ok, changes = routh_stable(np.array([1.0, -1.0, 2.0]))  # s^2 - s + 2: two RHP roots
    assert not ok and changes == 2


def test_streaming_equals_batch(rng):
    cfg = FilterConfig()
    sos = design_lp(cfg)
    x = rng.standard_normal((1000, 3))
    f = StreamingSOS(sos, 3)
    y = np.vstack([f.process(x[i:i + 37]) for i in range(0, 1000, 37)])
    zi = signal.sosfilt_zi(sos)[:, :, None] * x[0][None, None, :]
    ref, _ = signal.sosfilt(sos, x, axis=0, zi=zi)
    assert np.allclose(y, ref)


def test_nan_passthrough():
    f = StreamingSOS(design_lp(FilterConfig()), 2)
    x = np.ones((10, 2))
    x[3, 0] = np.nan
    y = f.process(x)
    assert np.isnan(y[3, 0]) and np.isfinite(y[3, 1]) and np.isfinite(y[4, 0])


def test_frequency_response():
    cfg = FilterConfig()
    fb = FilterBank(cfg, 1)
    t = np.arange(2500) / 250

    def gain(f):
        x = np.sin(2 * np.pi * f * t)[:, None] * 10
        eeg = FilterBank(cfg, 1).process(x)[0]
        return np.std(eeg[1250:]) / np.std(x[1250:])
    assert abs(20 * np.log10(gain(10.0))) < 1.0       # alpha passband
    assert 20 * np.log10(gain(50.0)) < -30.0          # mains notch
    assert 20 * np.log10(gain(0.2)) < -20.0           # DC drift / respiration
    assert fb is not None
