"""Driver-state estimators with confidence.

All features are normalised to the driver's own baseline (30-60 s at start-up,
optionally merged with stored history), because absolute EEG power through
dry pins in a short local derivation varies more between people and sessions
than between alert and drowsy states.

  drowsiness  p = sigmoid(w . f + b), f = [Δlog DI, θ z, α z]   (logistic; S5 fits w, b)
              then a 1st-order smoothing lag (τ_s, the prototype's "smoothing lag")
  microsleep  CUSUM on a per-frame LLR of 1-s and 2-s window features (EEG-only: low-medium confidence)
  attention   engagement index β/(α+θ) vs baseline, τ = 10 s (not independent of drowsiness)
  fatigue     slow trend of p (τ = 5 min) and its slope over 10 min; minutes to threshold

Confidence (0..1) = signal confidence (pins, usability) x baseline maturity x head present.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import StateConfig
from .features import FeatureFrame

FEATS = ("theta", "alpha", "beta", "log_di", "log_ta", "engagement", "rel_alpha")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class Baseline:
    mean: dict = field(default_factory=dict)
    sd: dict = field(default_factory=dict)
    n: int = 0
    iaf: float = float("nan")
    source: str = "none"  # "session", "history", "session+history"

    @property
    def ready(self) -> bool:
        return self.n > 0

    def z(self, name: str, value: float) -> float:
        if name not in self.mean:
            return 0.0
        return (value - self.mean[name]) / max(self.sd.get(name, 1.0), 1e-3)

    def to_dict(self):
        return {"mean": self.mean, "sd": self.sd, "n": self.n, "iaf": self.iaf, "source": self.source}

    @classmethod
    def from_dict(cls, d):
        return cls(dict(d["mean"]), dict(d["sd"]), int(d["n"]), float(d.get("iaf", np.nan)), d.get("source", "history"))


class BaselineRecorder:
    """Collects feature frames during the start-up baseline."""

    # standard-deviation floors (log10 units): protect z-scores from a too-quiet baseline
    SD_FLOOR = {"theta": 0.05, "alpha": 0.05, "beta": 0.05, "log_di": 0.04, "log_ta": 0.05,
                "engagement": 0.04, "rel_alpha": 0.01}

    def __init__(self):
        self.frames: list[FeatureFrame] = []

    def add(self, ff: FeatureFrame):
        self.frames.append(ff)

    def duration(self) -> float:
        return self.frames[-1].t - self.frames[0].t if len(self.frames) > 1 else 0.0

    def finish(self, history: Baseline | None = None) -> Baseline:
        b = Baseline(source="session")
        if not self.frames:
            return history or b
        for k in FEATS:
            v = np.array([getattr(f, k) for f in self.frames], float)
            v = v[np.isfinite(v)]
            if len(v) == 0:
                continue
            # robust: median and MAD-based SD
            med = float(np.median(v))
            sd = float(1.4826 * np.median(np.abs(v - med)))
            b.mean[k], b.sd[k] = med, max(sd, self.SD_FLOOR[k])
        b.n = len(self.frames)
        b.iaf = float(np.nanmedian([f.iaf for f in self.frames]))
        if history is not None and history.ready:
            # combine: session mean (it reflects today's contact), history SD (more samples)
            for k in b.mean:
                if k in history.sd:
                    b.sd[k] = max(b.sd[k], history.sd[k])
            b.source = "session+history"
        return b


DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "drowsiness_cui2021.json"


@dataclass
class DrowsinessModel:
    features: tuple = ("dlog_di", "theta_z", "alpha_z")
    weights: tuple = (3.0, 0.35, 0.10)
    bias: float = -1.2
    threshold: float = 0.5
    source: str = "provisional (simulation + literature)"
    metrics: dict = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: StateConfig) -> "DrowsinessModel":
        """model_path "" -> the model fitted on real driving EEG in study S5 (shipped in
        headrest/models/); "provisional" -> the hand-set weights in StateConfig; else a JSON file."""
        path = DEFAULT_MODEL if not cfg.model_path else (None if cfg.model_path == "provisional" else Path(cfg.model_path))
        if path is not None and path.exists():
            d = json.loads(path.read_text())
            return cls(tuple(d["features"]), tuple(d["weights"]), float(d["bias"]),
                       float(d.get("threshold", 0.5)), d.get("source", str(path)), d.get("metrics", {}))
        return cls(weights=(cfg.w_log_di, cfg.w_theta_z, cfg.w_alpha_z), bias=cfg.bias)

    def featurize(self, ff: FeatureFrame, base: Baseline) -> dict:
        return {
            "dlog_di": ff.log_di - base.mean.get("log_di", ff.log_di),
            "theta_z": base.z("theta", ff.theta),
            "alpha_z": base.z("alpha", ff.alpha),
            "beta_z": base.z("beta", ff.beta),
            "dlog_ta": ff.log_ta - base.mean.get("log_ta", ff.log_ta),
            "rel_alpha_z": base.z("rel_alpha", ff.rel_alpha),
        }

    def prob(self, f: dict) -> float:
        x = sum(w * f.get(k, 0.0) for k, w in zip(self.features, self.weights)) + self.bias
        return float(sigmoid(x))


@dataclass
class StateEstimate:
    t: float
    label: str                 # BASELINE | ALERT | MILD | DROWSY | MICROSLEEP | NO_CONTACT | UNCERTAIN
    drowsiness: float          # smoothed probability 0..1
    drowsiness_raw: float
    di_ratio: float            # (θ+α)/β relative to baseline (prototype index)
    microsleep: bool
    microsleep_events: int
    attention: float           # 0..1, 0.5 = baseline engagement
    fatigue: float             # slow trend level 0..1
    fatigue_slope_per_10min: float
    minutes_to_threshold: float | None
    confidence: float
    conf_parts: dict
    features: dict


class StateEstimator:
    def __init__(self, cfg: StateConfig, hop_s: float):
        self.cfg = cfg
        self.hop = hop_s
        self.model = DrowsinessModel.from_config(cfg)
        self.a_s = 1.0 - np.exp(-hop_s / cfg.smooth_tau_s)
        self.a_attn = 1.0 - np.exp(-hop_s / cfg.attn_tau_s)
        self.a_fat = 1.0 - np.exp(-hop_s / cfg.fatigue_tau_s)
        self.p_s: float | None = None
        self.attn = 0.5
        self.fat: float | None = None
        self.fat_hist: deque = deque()
        self.ms_active_since: float | None = None
        self.ms_events: list[tuple[float, float]] = []
        self._ms_on = False
        self.ms_S = 0.0
        self.ms_mu: np.ndarray | None = None
        self.a_ms = 1.0 - np.exp(-hop_s / cfg.ms_ref_tau_s)

    def update(self, ff: FeatureFrame | None, ff_short: FeatureFrame | None, base: Baseline,
               head_present: bool, usability: float, n_pins: int, t: float,
               base_short: Baseline | None = None, settled: float = 1.0) -> StateEstimate:
        c = self.cfg
        if ff is None or not head_present or n_pins == 0:
            # hold the smoothed values, zero confidence: decisions are gated downstream
            p = self.p_s if self.p_s is not None else 0.0
            return StateEstimate(t, "NO_CONTACT", p, float("nan"), float("nan"), False, len(self.ms_events),
                                 self.attn, self.fat or 0.0, 0.0, None, 0.0,
                                 {"signal": 0.0, "baseline": float(base.ready), "head": float(head_present)}, {})
        f = self.model.featurize(ff, base)
        p_raw = self.model.prob(f)
        self.p_s = p_raw if self.p_s is None else self.p_s + self.a_s * (p_raw - self.p_s)

        # attention / engagement
        ez = base.z("engagement", ff.engagement)
        self.attn += self.a_attn * (float(sigmoid(1.2 * ez)) - self.attn)

        # fatigue trend
        self.fat = self.p_s if self.fat is None else self.fat + self.a_fat * (self.p_s - self.fat)
        self.fat_hist.append((t, self.fat))
        while self.fat_hist and t - self.fat_hist[0][0] > c.fatigue_trend_window_s:
            self.fat_hist.popleft()
        slope, mtt = 0.0, None
        if len(self.fat_hist) > 20 and t - self.fat_hist[0][0] > 60:
            tt = np.array([a for a, _ in self.fat_hist])
            yy = np.array([b for _, b in self.fat_hist])
            k = np.polyfit(tt - tt[0], yy, 1)[0]
            slope = float(k * 600.0)
            if k > 1e-6 and self.fat < self.model.threshold:
                mtt = float((self.model.threshold - self.fat) / k / 60.0)

        # microsleep (fast window): sequential test (CUSUM) on a per-frame LLR
        ms_now = False
        if ff_short is not None and settled >= 1.0:
            bs = base_short if (base_short is not None and base_short.ready) else base
            x = (ff_short.log_di - bs.mean.get("log_di", ff_short.log_di),
                 ff_short.log_ta - bs.mean.get("log_ta", ff_short.log_ta),
                 base.z("theta", ff.theta),
                 ff.log_di - base.mean.get("log_di", ff.log_di))
            x = np.asarray(x, float)
            # transient detector: features relative to a slow running reference (tau = ms_ref_tau_s),
            # so the minutes-long drowsiness trend does not accumulate in the CUSUM; the reference
            # is frozen while a candidate episode is building (S > 0)
            if self.ms_mu is None:
                self.ms_mu = np.zeros_like(x)
            xr = x - self.ms_mu
            if self.ms_S == 0.0:
                self.ms_mu += self.a_ms * (x - self.ms_mu)
            llr = float(np.dot(c.ms_weights, xr) + c.ms_bias)
            self.ms_S = float(np.clip(self.ms_S + llr - c.ms_k, 0.0, 3 * c.ms_h))
            ms_now = self.ms_S >= c.ms_h
        else:
            self.ms_S = 0.0
        if ms_now:
            if self.ms_active_since is None:
                self.ms_active_since = t
        elif self.ms_active_since is not None:
            dur = t - self.ms_active_since
            if dur <= c.ms_max_s:
                self.ms_events.append((self.ms_active_since, dur))
            self.ms_active_since = None
        active = self.ms_active_since is not None

        c_sig = min(1.0, n_pins / 8.0) * float(np.clip(usability, 0, 1)) * float(np.clip(settled, 0, 1))
        c_base = 1.0 if base.source != "none" else 0.3
        conf = c_sig * c_base
        p = self.p_s
        if active:
            label = "MICROSLEEP"
        elif conf < 0.35:
            label = "UNCERTAIN"
        elif p >= 0.7:
            label = "DROWSY"
        elif p >= 0.5:
            label = "MILD"
        else:
            label = "ALERT"
        return StateEstimate(
            t, label, float(p), p_raw, float(10 ** f["dlog_di"]), active, len(self.ms_events), float(self.attn),
            float(self.fat), slope, mtt, float(conf), {"signal": c_sig, "baseline": c_base, "head": 1.0},
            {k: float(v) for k, v in f.items()})
