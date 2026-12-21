import numpy as np
import pytest

from headrest.alerts import AlertController, closed_loop_poly
from headrest.config import AlertConfig, StateConfig
from headrest.features import FeatureExtractor, band_power, psd, weighted_median
from headrest.config import FeatureConfig
from headrest.filters import routh_stable
from headrest.state import Baseline, BaselineRecorder, DrowsinessModel, StateEstimator


def test_band_power_of_alpha_sine():
    t = np.arange(500) / 250
    x = (10 * np.sin(2 * np.pi * 10 * t))[:, None]
    f, p = psd(x, 250)
    a = band_power(f, p, (8, 13))[0]
    assert a == pytest.approx(50.0, rel=0.1)  # sine power A^2/2
    ff = FeatureExtractor(FeatureConfig(), 250).compute(0.0, np.repeat(x, 4, axis=1), np.ones(4), np.ones(4, bool))
    assert abs(ff.iaf - 10.0) <= 0.5


def test_weighted_median():
    assert weighted_median(np.array([1.0, 2, 3, 100]), np.array([1.0, 1, 1, 0.1])) in (2.0, 3.0)
    assert np.isnan(weighted_median(np.array([np.nan]), np.array([1.0])))


def _ff(theta=1.0, alpha=1.0, beta=0.5, log_di=0.8, t=0.0):
    class F:  # minimal FeatureFrame stand-in
        pass
    f = F()
    f.t, f.theta, f.alpha, f.beta, f.delta = t, theta, alpha, beta, 1.0
    f.log_di, f.log_ta, f.engagement, f.rel_alpha, f.iaf = log_di, theta - alpha, -log_di, 0.3, 10.0
    return f


def test_baseline_robust_to_outliers():
    rec = BaselineRecorder()
    for i in range(150):
        rec.add(_ff(theta=1.0 + 0.02 * np.sin(i), log_di=0.8))
    rec.add(_ff(theta=50.0))  # an artefact frame
    b = rec.finish()
    assert b.mean["theta"] == pytest.approx(1.0, abs=0.03)
    assert b.sd["theta"] >= BaselineRecorder.SD_FLOOR["theta"]


def test_drowsiness_monotonic():
    m = DrowsinessModel()
    b = Baseline({"log_di": 0.8, "theta": 1.0, "alpha": 1.0}, {"log_di": 0.05, "theta": 0.1, "alpha": 0.1}, 100)
    ps = [m.prob(m.featurize(_ff(log_di=0.8 + d, theta=1.0 + d), b)) for d in (0.0, 0.1, 0.2, 0.3)]
    assert all(np.diff(ps) > 0) and ps[0] < 0.5 < ps[-1]


def test_microsleep_cusum_triggers_and_ends():
    cfg = StateConfig()
    est = StateEstimator(cfg, 0.2)
    b = Baseline({"log_di": 0.8, "theta": 1.0, "alpha": 1.0, "log_ta": 0.0, "engagement": -0.8},
                 {"log_di": 0.05, "theta": 0.1, "alpha": 0.1, "log_ta": 0.1, "engagement": 0.05}, 100)
    t = 0.0
    seen = []
    for k in range(400):
        burst = 100 <= k < 120  # 4 s of theta burst
        f = _ff(theta=1.4 if burst else 1.0, alpha=0.8 if burst else 1.0, log_di=1.1 if burst else 0.8, t=t)
        f.log_ta = f.theta - f.alpha
        e = est.update(f, f, b, True, 0.9, 40, t, b, settled=1.0)
        seen.append(e.microsleep)
        t += 0.2
    on = np.flatnonzero(seen)
    assert len(on) and 100 <= on[0] <= 110          # detected within 2 s of onset
    assert on[-1] < 130 and len(est.ms_events) == 1  # ended, counted once


def test_microsleep_not_evaluated_while_unsettled():
    est = StateEstimator(StateConfig(), 0.2)
    b = Baseline({"log_di": 0.8, "theta": 1.0, "alpha": 1.0, "log_ta": 0.0}, {"log_di": 0.05, "theta": 0.1,
                 "alpha": 0.1, "log_ta": 0.1}, 100)
    for k in range(50):
        f = _ff(theta=2.0, log_di=1.5, t=k * 0.2)
        e = est.update(f, f, b, True, 0.9, 40, k * 0.2, b, settled=0.5)
    assert not e.microsleep and e.confidence < 0.6


# ---------------------------------------------------------------- alerts
def _drive(ctrl, prof, conf=0.9, head=True, dt=0.2, T=60.0, ms_at=()):
    out = []
    t = 0.0
    while t < T:
        o = ctrl.update(t, prof(t), conf, head, microsleep_onset=any(abs(t - m) < dt / 2 for m in ms_at))
        out.append((t, o.level))
        t += dt
    return np.array(out)


def test_step_settles_within_10s():
    tau = 2.5
    # the controller sees the smoothed probability s(t) = p1 + (p0-p1) exp(-t/tau) after a step at t=5
    s = lambda t: 0.2 if t < 5 else 0.95 + (0.2 - 0.95) * np.exp(-(t - 5) / tau)
    r = _drive(AlertController(AlertConfig()), s, T=40)
    t3 = r[r[:, 1] == 3][0, 0]
    assert t3 - 5 < 10.0


def test_no_chatter_near_threshold(rng):
    noise = rng.normal(0, 0.02, 2000)
    r = _drive(AlertController(AlertConfig()), lambda t: 0.70 + noise[int(t / 0.2) % 2000], T=300)
    changes = np.count_nonzero(np.diff(r[:, 1]))
    assert changes <= 6  # hysteresis + dwell + raise delay


def test_level1_can_recover():  # regression: down-threshold must be reachable (u >= 0)
    s = lambda t: 0.6 if t < 20 else 0.2
    r = _drive(AlertController(AlertConfig()), s, T=120)
    assert r[:, 1].max() >= 1 and r[-1, 1] == 0


def test_hold_when_uncertain_and_microsleep_override():
    c = AlertController(AlertConfig())
    r = _drive(c, lambda t: 0.95, conf=0.1, T=30)
    assert r[:, 1].max() == 0
    c = AlertController(AlertConfig())
    r = _drive(c, lambda t: 0.2, T=30, ms_at=(10.0,))
    assert r[r[:, 0] >= 10.2, 1][0] == 2
    c = AlertController(AlertConfig())
    r = _drive(c, lambda t: 0.2, T=30, ms_at=(10.0, 20.0))
    assert r[-1, 1] == 3


def test_closed_loop_stable_routh():
    den, _, _ = closed_loop_poly(AlertConfig(), tau_s=2.5, window_s=2.0, k_a=0.3, tau_d=60.0, delay_s=1.0)
    ok, _ = routh_stable(np.asarray(den, float))
    assert ok
