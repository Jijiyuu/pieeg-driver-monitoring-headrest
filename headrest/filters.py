"""Streaming IIR filters (second-order sections with carried state) and the
stability / response analysis used by study S1.

Chain (per channel, causal, real-time):
    HPF 1 Hz (Butterworth, order 2)  ->  notch 50 Hz (Q 30)  ->  LPF 30 Hz (Butterworth, order 4)
EMG side path (before the LPF): band-pass 55-95 Hz (Butterworth, order 4) + notch 100 Hz.

Design note: the filters are designed in the s-domain (analog prototype) and
mapped with the bilinear transform (pre-warped). The bilinear map sends the open
left half-plane into the open unit disc, so a Routh-stable prototype gives a
stable digital filter; S1 checks both the Routh array of the prototype and the
digital pole radii directly.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from .config import FilterConfig


class StreamingSOS:
    """Causal SOS filter for multichannel blocks, state carried between calls."""

    def __init__(self, sos: np.ndarray, n_ch: int):
        self.sos = np.asarray(sos, float)
        self.n_ch = n_ch
        self.zi = np.zeros((self.sos.shape[0], 2, n_ch))
        self._primed = False

    def reset(self):
        self.zi[:] = 0
        self._primed = False

    def process(self, x: np.ndarray) -> np.ndarray:
        """x: (n, n_ch). NaNs are treated as zero for the filter state but kept as NaN."""
        if x.size == 0:
            return x.copy()
        nan = ~np.isfinite(x)
        xin = np.where(nan, 0.0, x)
        if not self._primed:
            # start from steady state at the first sample: avoids a large DC step transient
            zi0 = signal.sosfilt_zi(self.sos)  # (sections, 2)
            self.zi = zi0[:, :, None] * xin[0][None, None, :]
            self._primed = True
        y, self.zi = signal.sosfilt(self.sos, xin, axis=0, zi=self.zi)
        y[nan] = np.nan
        return y


def design_hp(cfg: FilterConfig) -> np.ndarray:
    return signal.butter(cfg.hp_order, cfg.hp_hz, btype="highpass", fs=cfg.fs, output="sos")


def design_lp(cfg: FilterConfig) -> np.ndarray:
    return signal.butter(cfg.lp_order, cfg.lp_hz, btype="lowpass", fs=cfg.fs, output="sos")


def design_notch(freq: float, q: float, fs: float) -> np.ndarray:
    b, a = signal.iirnotch(freq, q, fs)
    return signal.tf2sos(b, a)


def design_emg(cfg: FilterConfig) -> np.ndarray:
    bp = signal.butter(4, cfg.emg_band, btype="bandpass", fs=cfg.fs, output="sos")
    return np.vstack([bp, design_notch(100.0, cfg.notch_q, cfg.fs)])


class FilterBank:
    """EEG chain and EMG side path for all channels."""

    def __init__(self, cfg: FilterConfig, n_ch: int):
        self.cfg = cfg
        self.hp = StreamingSOS(design_hp(cfg), n_ch)
        self.notch = StreamingSOS(design_notch(cfg.notch_hz, cfg.notch_q, cfg.fs), n_ch)
        self.lp = StreamingSOS(design_lp(cfg), n_ch)
        self.emg = StreamingSOS(design_emg(cfg), n_ch)
        # line-noise probe: narrow band-pass at mains (before the notch), for contact quality
        self.line = StreamingSOS(signal.butter(2, [cfg.notch_hz - 2, cfg.notch_hz + 2], btype="bandpass",
                                               fs=cfg.fs, output="sos"), n_ch)

    def process(self, x: np.ndarray):
        """Returns (eeg_band, emg_band, line_band, hp_only) for block x (n, ch) in µV."""
        h = self.hp.process(x)
        line = self.line.process(h)
        nt = self.notch.process(h)
        eeg = self.lp.process(nt)
        emg = self.emg.process(h)
        return eeg, emg, line, h


# ------------------------------------------------------------------ analysis
def routh_array(coeffs: np.ndarray) -> np.ndarray:
    """Routh array for a polynomial a0 s^n + a1 s^(n-1) + ... + an (a0 > 0)."""
    c = np.asarray(coeffs, float)
    n = len(c) - 1
    rows = n + 1
    cols = (n + 2) // 2
    R = np.zeros((rows, cols))
    R[0, : len(c[0::2])] = c[0::2]
    R[1, : len(c[1::2])] = c[1::2]
    for i in range(2, rows):
        piv = R[i - 1, 0]
        if abs(piv) < 1e-14:
            piv = 1e-14  # epsilon method for a zero pivot
        for j in range(cols - 1):
            R[i, j] = (piv * R[i - 2, j + 1] - R[i - 2, 0] * R[i - 1, j + 1]) / piv
    return R


def routh_stable(coeffs: np.ndarray) -> tuple[bool, int]:
    """(stable, number of sign changes in the first column = RHP roots)."""
    col = routh_array(coeffs)[:, 0]
    signs = np.sign(col[np.abs(col) > 1e-12])
    changes = int(np.sum(signs[1:] != signs[:-1]))
    return changes == 0 and np.all(col > 0), changes


def analog_prototype(kind: str, cfg: FilterConfig):
    """Analog (s-domain) transfer function, pre-warped, matching the digital design."""
    fs = cfg.fs

    def warp(f):
        return 2 * fs * np.tan(np.pi * f / fs)

    if kind == "hp":
        return signal.butter(cfg.hp_order, warp(cfg.hp_hz), btype="highpass", analog=True)
    if kind == "lp":
        return signal.butter(cfg.lp_order, warp(cfg.lp_hz), btype="lowpass", analog=True)
    if kind == "notch":
        w0 = warp(cfg.notch_hz)
        bw = w0 / cfg.notch_q
        return np.array([1, 0, w0**2]), np.array([1, bw, w0**2])
    raise ValueError(kind)


def sos_poles(sos: np.ndarray) -> np.ndarray:
    _, p, _ = signal.sos2zpk(sos)
    return p


def group_delay_s(sos: np.ndarray, f_hz: float, fs: float) -> float:
    b, a = signal.sos2tf(sos)
    w, gd = signal.group_delay((b, a), w=[f_hz], fs=fs)
    return float(gd[0]) / fs


def step_settling_time(sos: np.ndarray, fs: float, tol: float = 0.02, n: int = 5000) -> float:
    """2 % settling time of the step response (to its final value)."""
    y = signal.sosfilt(sos, np.ones(n))
    final = y[-1]
    env = np.abs(y - final) > tol * max(abs(final), 1e-3 if abs(final) < 1e-6 else abs(final))
    if abs(final) < 1e-6:  # high-pass: settles to zero, use peak as reference
        env = np.abs(y) > tol * np.max(np.abs(y))
    idx = np.flatnonzero(env)
    return (idx[-1] + 1) / fs if len(idx) else 0.0
