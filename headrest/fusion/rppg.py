"""Camera remote photoplethysmography (rPPG): heart rate and HRV from skin colour.

Input is the mean RGB of a skin region per video frame (the face-ROI step is
in camera.py and needs OpenCV; this module is pure signal processing, so it can
be tested on synthetic or recorded traces).

POS (Wang, den Brinker, Stuijk, de Haan, "Algorithmic principles of remote PPG",
IEEE TBME 2017), sliding window of 1.6 s:
    Cn = C / mean(C)                     temporal normalisation per channel
    S1 = G - B,  S2 = G + B - 2R          projection onto the plane orthogonal to skin tone
    h  = S1 + (std S1 / std S2) * S2     alpha tuning
    overlap-add of zero-mean h -> pulse signal
HR  : peak of the 0.7-3.0 Hz spectrum (Welch, 10 s), with SQI = peak power / band power
HRV : beat detection on the pulse -> RR intervals -> RMSSD, SDNN, LF/HF
      (camera HRV is noisy; RMSSD is reported only when SQI is high, study S11)

Honesty note: HR and HRV are weak drowsiness markers (HR drops and vagal HRV
rises with sleepiness, but also with relaxation). In the fusion they carry low
weight; their main job is to keep "driver present, pulse plausible" and a slow
trend available while the head is off the headrest.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal


def pos_pulse(rgb: np.ndarray, fps: float, win_s: float = 1.6) -> np.ndarray:
    """rgb: (n, 3) mean skin colour per frame. Returns the POS pulse signal (n,)."""
    n = rgb.shape[0]
    L = max(2, int(round(win_s * fps)))
    h = np.zeros(n)
    P = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])
    for start in range(0, n - L + 1):
        c = rgb[start:start + L]
        mu = c.mean(axis=0)
        if np.any(mu <= 0) or not np.all(np.isfinite(c)):
            continue
        cn = c / mu
        s = cn @ P.T
        sd2 = s[:, 1].std()
        hh = s[:, 0] + (s[:, 0].std() / sd2 if sd2 > 0 else 0.0) * s[:, 1]
        h[start:start + L] += hh - hh.mean()
    return h


def bandpass(x: np.ndarray, fps: float, lo: float = 0.7, hi: float = 3.0) -> np.ndarray:
    sos = signal.butter(3, [lo, hi], btype="bandpass", fs=fps, output="sos")
    return signal.sosfiltfilt(sos, x)


def heart_rate(pulse: np.ndarray, fps: float, lo: float = 0.7, hi: float = 3.0) -> tuple[float, float]:
    """Returns (HR bpm, SQI 0..1) from the spectral peak."""
    if len(pulse) < 4 * fps:
        return float("nan"), 0.0
    f, p = signal.welch(pulse, fs=fps, nperseg=min(len(pulse), int(10 * fps)), nfft=4096)
    m = (f >= lo) & (f <= hi)
    if not m.any() or p[m].sum() <= 0:
        return float("nan"), 0.0
    k = np.argmax(p[m])
    f0 = f[m][k]
    near = m & (np.abs(f - f0) <= 0.1) | m & (np.abs(f - 2 * f0) <= 0.1)
    sqi = float(p[near].sum() / p[m].sum())
    return float(60.0 * f0), sqi


def beats(pulse: np.ndarray, fps: float, hr_bpm: float) -> np.ndarray:
    """Beat times (s) by peak detection with a refractory period from the HR estimate.
    Peaks are refined by parabolic interpolation (camera fps is coarse for HRV)."""
    x = bandpass(pulse, fps)
    dist = max(1, int(0.6 * fps * 60.0 / max(hr_bpm, 40.0)))
    pk, _ = signal.find_peaks(x, distance=dist, prominence=0.3 * np.std(x))
    t = []
    for k in pk:
        if 0 < k < len(x) - 1:
            a, b, c = x[k - 1], x[k], x[k + 1]
            den = a - 2 * b + c
            off = 0.5 * (a - c) / den if den != 0 else 0.0
            t.append((k + np.clip(off, -0.5, 0.5)) / fps)
    return np.asarray(t)


@dataclass
class HRV:
    rmssd_ms: float
    sdnn_ms: float
    lf_hf: float
    n_beats: int
    artefact_frac: float


def hrv_from_beats(tb: np.ndarray) -> HRV:
    if len(tb) < 8:
        return HRV(float("nan"), float("nan"), float("nan"), len(tb), 1.0)
    rr = np.diff(tb) * 1000.0
    med = np.median(rr)
    ok = np.abs(rr - med) < 0.25 * med  # reject missed / extra beats
    # successive differences only between two accepted, adjacent intervals
    d = np.diff(rr)
    okd = ok[1:] & ok[:-1]
    rmssd = float(np.sqrt(np.mean(d[okd] ** 2))) if okd.sum() >= 5 else float("nan")
    sdnn = float(np.std(rr[ok])) if ok.sum() >= 5 else float("nan")
    lf_hf = float("nan")
    if ok.sum() >= 30:
        tt = tb[1:][ok]
        fi = 4.0
        grid = np.arange(tt[0], tt[-1], 1 / fi)
        if len(grid) > 64:
            ri = np.interp(grid, tt, rr[ok])
            f, p = signal.welch(ri - ri.mean(), fs=fi, nperseg=min(256, len(ri)))
            lf = p[(f >= 0.04) & (f < 0.15)].sum()
            hf = p[(f >= 0.15) & (f < 0.40)].sum()
            lf_hf = float(lf / hf) if hf > 0 else float("nan")
    return HRV(rmssd, sdnn, lf_hf, len(tb), float(1 - ok.mean()))


@dataclass
class RPPGEstimate:
    t: float
    hr_bpm: float
    sqi: float
    rmssd_ms: float
    sdnn_ms: float
    lf_hf: float
    face_present: bool


class RPPGTracker:
    """Streaming wrapper: push RGB frames, read an estimate every second."""

    def __init__(self, fps: float = 30.0, hr_window_s: float = 12.0, hrv_window_s: float = 60.0,
                 sqi_min: float = 0.35):
        self.fps = fps
        self.n_hr = int(hr_window_s * fps)
        self.n_hrv = int(hrv_window_s * fps)
        self.buf = np.full((self.n_hrv, 3), np.nan)
        self.t_buf = np.full(self.n_hrv, np.nan)
        self.n = 0
        self.sqi_min = sqi_min
        self.last: RPPGEstimate | None = None

    def push(self, t: np.ndarray, rgb: np.ndarray):
        """t: (n,), rgb: (n, 3); NaN rows = no face in that frame."""
        k = len(t)
        if k >= self.n_hrv:
            t, rgb, k = t[-self.n_hrv:], rgb[-self.n_hrv:], self.n_hrv
        self.buf = np.roll(self.buf, -k, axis=0)
        self.t_buf = np.roll(self.t_buf, -k)
        self.buf[-k:] = rgb
        self.t_buf[-k:] = t
        self.n += k

    def estimate(self) -> RPPGEstimate | None:
        if self.n < self.n_hr:
            return None
        t_now = float(self.t_buf[-1])
        seg = self.buf[-self.n_hr:]
        face = np.isfinite(seg).all(axis=1)
        if face.mean() < 0.8:
            self.last = RPPGEstimate(t_now, float("nan"), 0.0, float("nan"), float("nan"), float("nan"), False)
            return self.last
        seg = _fill(seg)
        hr, sqi = heart_rate(bandpass(pos_pulse(seg, self.fps), self.fps), self.fps)
        rmssd = sdnn = lfhf = float("nan")
        if sqi >= self.sqi_min and self.n >= self.n_hrv:
            full = self.buf
            if np.isfinite(full).all(axis=1).mean() > 0.9:
                tb = beats(pos_pulse(_fill(full), self.fps), self.fps, hr)
                h = hrv_from_beats(tb)
                if h.artefact_frac < 0.2:
                    rmssd, sdnn, lfhf = h.rmssd_ms, h.sdnn_ms, h.lf_hf
        self.last = RPPGEstimate(t_now, hr if sqi >= self.sqi_min else float("nan"), sqi, rmssd, sdnn, lfhf, True)
        return self.last


def _fill(x: np.ndarray) -> np.ndarray:
    """Linear interpolation over NaN rows."""
    x = x.copy()
    ok = np.isfinite(x).all(axis=1)
    if ok.all() or not ok.any():
        return np.nan_to_num(x, nan=np.nanmean(x) if ok.any() else 0.0)
    idx = np.arange(len(x))
    for c in range(x.shape[1]):
        x[~ok, c] = np.interp(idx[~ok], idx[ok], x[ok, c])
    return x
