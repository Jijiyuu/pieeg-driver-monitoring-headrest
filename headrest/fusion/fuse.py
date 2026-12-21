"""Fusion of driver-state evidence from several sources.

Rule: confidence-weighted logarithmic opinion pool

    logit p_f = Σ_i w_i c_i logit p_i / Σ_i w_i c_i
    c_f       = 1 - Π_i (1 - w_i c_i)            (capped at 0.95)

p_i are drowsiness probabilities from each source, c_i their confidences, w_i the
source reliabilities (EEG 1.0, camera eyelid 0.8, camera rPPG 0.35, vehicle 0.5).
A missing source has c_i = 0, so the pool degrades gracefully:

    head on headrest, camera on   -> EEG dominates, camera corroborates
    head off headrest             -> camera only, lower confidence; the alert
                                     controller still runs if c_f >= conf_min
    nothing observable            -> last value held, confidence decays (τ = 10 s),
                                     ADAS flag "driver unobservable"

rPPG-to-drowsiness mapping (weak, provisional, per-driver baseline):
    logit p_rppg = -0.6 * z_HR + 0.5 * z_lnRMSSD - 0.4
  (sleepiness: lower HR, higher vagal HRV). Its confidence is SQI-limited and capped at 0.5.
The eyelid (PERCLOS) and vehicle (lane-keeping) inputs are interfaces only: no
camera eyelid tracker or vehicle bus is part of this build.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..can_output import SRC_EEG, SRC_EYELID, SRC_RPPG, SRC_VEHICLE

W = {"eeg": 1.0, "eyelid": 0.8, "rppg": 0.35, "vehicle": 0.5}
SRC_BITS = {"eeg": SRC_EEG, "rppg": SRC_RPPG, "eyelid": SRC_EYELID, "vehicle": SRC_VEHICLE}


def logit(p: float) -> float:
    p = float(np.clip(p, 1e-4, 1 - 1e-4))
    return float(np.log(p / (1 - p)))


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


@dataclass
class SourceEvidence:
    p: float
    conf: float


@dataclass
class FusedState:
    t: float
    p: float
    conf: float
    observable: bool
    sources: int
    parts: dict = field(default_factory=dict)


class RPPGBaseline:
    """Per-trip HR / lnRMSSD baseline (first 2 minutes of good-quality estimates)."""

    def __init__(self, duration_s: float = 120.0):
        self.duration_s = duration_s
        self.hr: list[float] = []
        self.lr: list[float] = []
        self.t0: float | None = None
        self.ready = False

    def add(self, t: float, hr: float, rmssd: float):
        if self.ready:
            return
        if self.t0 is None:
            self.t0 = t
        if np.isfinite(hr):
            self.hr.append(hr)
        if np.isfinite(rmssd) and rmssd > 0:
            self.lr.append(np.log(rmssd))
        if t - self.t0 >= self.duration_s and len(self.hr) >= 20:
            self.ready = True

    def z(self, hr: float, rmssd: float) -> tuple[float, float]:
        zh = (hr - np.median(self.hr)) / max(np.std(self.hr), 3.0) if np.isfinite(hr) else 0.0
        if np.isfinite(rmssd) and rmssd > 0 and len(self.lr) >= 5:
            zl = (np.log(rmssd) - np.median(self.lr)) / max(np.std(self.lr), 0.15)
        else:
            zl = 0.0
        return float(zh), float(zl)


class Fusion:
    def __init__(self, hold_tau_s: float = 10.0):
        self.hold_tau_s = hold_tau_s
        self.last: FusedState | None = None
        self.rppg_base = RPPGBaseline()
        self.t_last_obs: float | None = None

    def rppg_evidence(self, est) -> SourceEvidence | None:
        """est: RPPGEstimate or None."""
        if est is None or not est.face_present or not np.isfinite(est.hr_bpm):
            return None
        self.rppg_base.add(est.t, est.hr_bpm, est.rmssd_ms)
        if not self.rppg_base.ready:
            return SourceEvidence(0.5, 0.0)  # pulse present, no baseline yet: presence only
        zh, zl = self.rppg_base.z(est.hr_bpm, est.rmssd_ms)
        p = sigmoid(-0.6 * zh + 0.5 * zl - 0.4)
        c = float(np.clip((est.sqi - 0.3) / 0.4, 0, 1)) * 0.5
        return SourceEvidence(p, c)

    def update(self, t: float, eeg: SourceEvidence | None, rppg: SourceEvidence | None = None,
               eyelid: SourceEvidence | None = None, vehicle: SourceEvidence | None = None,
               camera_present: bool = False) -> FusedState:
        srcs = {"eeg": eeg, "rppg": rppg, "eyelid": eyelid, "vehicle": vehicle}
        num = den = 0.0
        miss = 1.0
        mask = 0
        parts = {}
        for k, ev in srcs.items():
            if ev is None or ev.conf <= 0:
                continue
            wc = W[k] * float(np.clip(ev.conf, 0, 1))
            num += wc * logit(ev.p)
            den += wc
            miss *= (1 - wc)
            mask |= SRC_BITS[k]
            parts[k] = {"p": ev.p, "conf": ev.conf, "weight": wc}
        observable = den > 0 or camera_present
        if den > 0:
            p = sigmoid(num / den)
            c = float(min(0.95, 1 - miss))
            self.t_last_obs = t
        elif self.last is not None:
            # hold with decaying confidence
            age = t - (self.t_last_obs if self.t_last_obs is not None else t)
            p = self.last.p
            c = float(self.last.conf * np.exp(-max(0.0, t - self.last.t) / self.hold_tau_s))
            parts["hold_age_s"] = age
        else:
            p, c = 0.0, 0.0
        self.last = FusedState(t, float(p), c, observable, mask, parts)
        return self.last
