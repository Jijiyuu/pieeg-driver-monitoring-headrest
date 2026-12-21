"""Spectral features on a sliding window.

PSD: Hann-windowed periodogram of a 2 s window (0.5 Hz bins), every hop.
Band powers are integrated per channel; the headrest value of each feature is
the usability-weighted median of the log feature over the selected pins, which
is robust to a minority of bad pins that slipped past the quality gate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import FeatureConfig


def psd(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """x: (n, C) without NaN. One-sided PSD (µV²/Hz), Hann window."""
    n = x.shape[0]
    w = np.hanning(n)
    xm = x - x.mean(axis=0)
    X = np.fft.rfft(xm * w[:, None], axis=0)
    p = (np.abs(X) ** 2) / (fs * np.sum(w**2))
    p[1:-1] *= 2.0
    f = np.fft.rfftfreq(n, 1.0 / fs)
    return f, p


def band_power(f: np.ndarray, p: np.ndarray, band: tuple) -> np.ndarray:
    m = (f >= band[0]) & (f < band[1])
    return p[m].sum(axis=0) * (f[1] - f[0])


def weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    ok = np.isfinite(x) & (w > 0)
    if not ok.any():
        return float("nan")
    x, w = x[ok], w[ok]
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, 0.5 * cw[-1])])


@dataclass
class FeatureFrame:
    t: float
    theta: float          # log10 band powers (weighted median over pins)
    alpha: float
    beta: float
    delta: float
    log_di: float         # log10((theta+alpha)/beta), the prototype's index
    log_ta: float         # log10(theta/alpha)
    rel_alpha: float      # alpha / (1-30 Hz)
    engagement: float     # log10(beta/(alpha+theta)), Pope et al. 1995
    iaf: float            # individual alpha peak frequency (Hz)
    n_pins: int
    per_pin_log_di: np.ndarray
    spectrum_f: np.ndarray
    spectrum_med: np.ndarray  # median log-PSD over selected pins (for identity / UI)


class FeatureExtractor:
    def __init__(self, cfg: FeatureConfig, fs: float):
        self.cfg = cfg
        self.fs = fs

    def compute(self, t: float, x: np.ndarray, weights: np.ndarray, selected: np.ndarray) -> FeatureFrame | None:
        """x: (n, C) cleaned EEG window, weights (C,), selected (C,) bool."""
        cols = np.flatnonzero(selected & np.all(np.isfinite(x), axis=0))
        if len(cols) == 0:
            return None
        f, p = psd(x[:, cols], self.fs)
        th = band_power(f, p, self.cfg.theta)
        al = band_power(f, p, self.cfg.alpha)
        be = band_power(f, p, self.cfg.beta)
        de = band_power(f, p, self.cfg.delta)
        tot = band_power(f, p, (1.0, 30.0))
        eps = 1e-6
        w = weights[cols]
        lt, la, lb, ld = (np.log10(v + eps) for v in (th, al, be, de))
        ldi = np.log10((th + al + eps) / (be + eps))
        m = (f >= 7.0) & (f <= 13.5)
        logp = np.log10(p + 1e-9)
        med = np.median(logp, axis=1)
        iaf = float(f[m][np.argmax(med[m])]) if m.any() else float("nan")
        return FeatureFrame(
            t=t,
            theta=weighted_median(lt, w), alpha=weighted_median(la, w), beta=weighted_median(lb, w),
            delta=weighted_median(ld, w),
            log_di=weighted_median(ldi, w),
            log_ta=weighted_median(np.log10((th + eps) / (al + eps)), w),
            rel_alpha=weighted_median(al / (tot + eps), w),
            engagement=weighted_median(np.log10((be + eps) / (al + th + eps)), w),
            iaf=iaf, n_pins=len(cols), per_pin_log_di=ldi, spectrum_f=f, spectrum_med=med,
        )
