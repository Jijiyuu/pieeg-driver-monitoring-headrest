import numpy as np
from scipy import signal

from headrest.config import FilterConfig, MotionConfig, QualityConfig
from headrest.motion import NLMSCanceller, theoretical_misadjustment
from headrest.quality import STATE_GOOD, STATE_OFF, QualityMonitor


def _vibration(n, rng, fs=250.0):
    sos = signal.butter(2, [2, 20], btype="bandpass", fs=fs, output="sos")
    return signal.sosfilt(sos, rng.standard_normal((n, 3)), axis=0) * 0.5


def test_nlms_removes_correlated_artifact(rng):
    n, C = 250 * 60, 4
    acc = _vibration(n, rng)
    h = rng.normal(0, 6.0, (C, 3))
    art = signal.lfilter([0.5, 0.3], [1.0], acc, axis=0) @ h.T
    eeg = rng.standard_normal((n, C)) * 3.0
    fcfg = FilterConfig()
    from headrest.filters import FilterBank
    fb = FilterBank(fcfg, C)
    d = fb.process(eeg + art)[0]
    clean_ref = FilterBank(fcfg, C).process(eeg)[0]
    nl = NLMSCanceller(C, 3, MotionConfig(), fcfg)
    out = np.vstack([nl.process(d[i:i + 25], acc[i:i + 25]) for i in range(0, n, 25)])
    tail = slice(n // 2, n)
    before = np.mean((d[tail] - clean_ref[tail]) ** 2)
    after = np.mean((out[tail] - clean_ref[tail]) ** 2)
    assert after < 0.1 * before  # > 90 % of the artefact power removed after convergence
    assert np.all(np.isfinite(nl.W))


def test_nlms_frozen_and_clipped(rng):
    nl = NLMSCanceller(2, 3, MotionConfig(), FilterConfig())
    acc = _vibration(500, rng)
    nl.process(np.full((500, 2), 1e5), acc, adapt_mask=np.array([False, True]))
    assert np.all(nl.W[0] == 0)                      # frozen channel did not adapt
    assert nl.n_resets >= 0 and np.all(np.isfinite(nl.W))
    assert np.abs(nl.W[1]).max() < 1e4               # clipped update bounds the weights


def test_misadjustment_formula():
    assert abs(theoretical_misadjustment(0.05) - 0.05 / 1.95) < 1e-12


def test_quality_flags_and_selection(rng):
    C = 16
    qm = QualityMonitor(QualityConfig(), [C], [150000.0])
    t = np.arange(500) / 250
    eeg = rng.standard_normal((500, C)) * 8
    line = np.tile(1.0 * np.sin(2 * np.pi * 50 * t)[:, None], (1, C))
    eeg[:, 3] = 0.01 * rng.standard_normal(500)        # dead pin
    line[:, 5] = 200 * np.sin(2 * np.pi * 50 * t)       # floating pin
    emg = rng.standard_normal((500, C)) * 0.5
    for _ in range(15):
        q = qm.update(eeg, line, emg, eeg, np.ones((500, C), bool))
    assert q.state[3] == STATE_OFF and q.state[5] == STATE_OFF
    assert q.state[0] == STATE_GOOD
    assert not q.selected[3] and not q.selected[5] and q.selected[0]
    assert q.head_present and q.n_selected == C - 2


def test_head_present_debounce(rng):
    C = 16
    qm = QualityMonitor(QualityConfig(), [C], [150000.0])
    good = rng.standard_normal((500, C)) * 8
    for _ in range(10):
        q = qm.update(good, good * 0.01, good * 0.05, good, np.ones((500, C), bool))
    assert q.head_present
    off = np.tile(300 * np.sin(np.arange(500) / 250 * 2 * np.pi * 50)[:, None], (1, C))
    q = qm.update(off * 3, off, off, off, np.ones((500, C), bool))
    assert q.head_present  # one window is not enough (debounce 3 windows)
    for _ in range(3):
        q = qm.update(off * 3, off, off, off, np.ones((500, C), bool))
    assert not q.head_present
