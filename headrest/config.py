"""Central configuration. Every tunable number lives here, with its origin.

Values marked PROVISIONAL are set from simulation or literature and must be
re-tuned on real data (study S5) or on the bench before being trusted.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class FilterConfig:
    fs: float = 250.0
    hp_hz: float = 1.0          # prototype: 2nd-order high-pass at 1 Hz
    hp_order: int = 2
    lp_hz: float = 30.0         # prototype: low-pass at 30 Hz
    lp_order: int = 4
    notch_hz: float = 50.0      # mains (use 60 in the Americas)
    notch_q: float = 30.0
    emg_band: tuple = (55.0, 95.0)  # EMG estimate, computed before the 30 Hz LPF


@dataclass
class MotionConfig:
    enabled: bool = True
    method: str = "rls"         # "rls" (default) or "nlms" (comparison, study S2)
    taps: int = 6               # FIR taps per reference axis (24 ms at 250 Hz: contact lag + electrode transfer)
    rls_lambda: float = 0.9998  # forgetting factor: memory 1/(1-λ) = 5000 samples = 20 s
    rls_p0: float = 100.0       # initial P = p0 I, (m/s^2)^-2
    rls_excite: float = 1e-3    # x^T x below this (~0.008 m/s^2 RMS per tap): no update, no windup
    rls_p_max: float = 1e5      # trace bound on P (covariance resetting)
    mu: float = 0.05            # NLMS normalised step, stable for 0 < mu < 2
    eps: float = 0.02           # NLMS regulariser, (m/s^2)^2
    leak: float = 1e-5          # NLMS weight leakage, keeps weights bounded
    err_clip_uv: float = 50.0   # error clipped in the update (Huber-type): a pin popping off
                                #   cannot throw the weights away in one block
    max_artifact_uv: float = 100.0  # artefact estimate above this -> that channel's weights reset
    use_gyro: bool = False


@dataclass
class FeatureConfig:
    window_s: float = 2.0       # Welch / periodogram window
    hop_s: float = 0.2          # decision update period (5 Hz)
    theta: tuple = (4.0, 8.0)
    alpha: tuple = (8.0, 13.0)
    beta: tuple = (13.0, 30.0)
    delta: tuple = (1.0, 4.0)


@dataclass
class QualityConfig:
    # Per-pin score thresholds with hysteresis for electrode selection
    select_on: float = 0.60
    select_off: float = 0.45
    max_per_board: int = 16
    min_channels: int = 4       # fewer good pins than this -> no EEG decision
    # Physical limits used by the sub-scores (µV unless noted)
    flat_rms_uv: float = 0.4    # below: shorted / dead pin
    max_rms_uv: float = 80.0    # above (1-30 Hz): artefact / no contact
    line_ok_uv: float = 3.0     # 50 Hz amplitude that is still fine
    line_bad_uv: float = 30.0   # 50 Hz amplitude that means floating pin
    emg_ok_uv: float = 2.0
    emg_bad_uv: float = 12.0
    rail_fraction_bad: float = 0.01
    # Motion-aware feature weight: expected residual vibration power after the canceller
    motion_residual_frac: float = 0.0   # ρ_u prior; 0 = OFF. S2: reweighting pins shifts the index (pins differ) -> needs per-pin baselines
    motion_r0: float = 0.05             # residual-to-EEG power ratio at which the weight halves


@dataclass
class StateConfig:
    baseline_s: float = 30.0          # prototype: 30 s per-driver baseline
    smooth_tau_s: float = 2.5         # prototype "smoothing lag" (1st-order); 2.5 s meets < 10 s settling (S8)
    # Drowsiness logistic model on baseline-normalised features.
    # "" = the model fitted on real driving EEG in study S5 (headrest/models/drowsiness_cui2021.json);
    # "provisional" = the hand-set weights below (simulation + literature); or a path to a model JSON.
    model_path: str = ""
    w_log_di: float = 3.0
    w_theta_z: float = 0.35
    w_alpha_z: float = 0.10
    bias: float = -1.2
    # Microsleep (fast detector)
    ms_window_s: float = 1.0
    # microsleep: CUSUM on a per-frame log-likelihood ratio (logistic, fitted in simulation: PROVISIONAL)
    #   llr = w . [dlogDI_1s, dlog(theta/alpha)_1s, theta_z_2s, dlogDI_2s] + b
    #   S = clip(S + llr - k, 0, 3h); active while S >= h
    ms_weights: tuple = (3.8, 3.4, 0.4, 2.9)
    ms_bias: float = -1.7
    ms_k: float = 1.0
    ms_h: float = 8.0
    ms_ref_tau_s: float = 60.0        # running reference for the microsleep features (transient detector)
    settle_s: tuple = (1.0, 3.0)      # after re-contact: confidence ramps 0 -> 1 between these times;
                                      #   microsleep is evaluated only once fully settled
    ms_max_s: float = 15.0
    # Attention / engagement (Pope et al. 1995 engagement index b/(a+t))
    attn_tau_s: float = 10.0
    # Fatigue trend
    fatigue_tau_s: float = 300.0
    fatigue_trend_window_s: float = 600.0


@dataclass
class AlertConfig:
    p_ref: float = 0.5        # drowsiness probability set-point (alert above this)
    kp: float = 1.0           # proportional gain on e+ = max(s - p_ref, 0): fast severity path
    ki: float = 1.0 / 60.0    # integral gain (1/s): slow escalation path (~1 level/min)
    leak_tau_s: float = 120.0  # integrator leak: de-escalation, no windup
    load_max: float = 1.0     # anti-windup clamp
    up: tuple = (0.02, 0.20, 0.35)     # demand thresholds for levels 1, 2, 3 (s = 0.52, 0.70, 0.85 with L = 0)
    hysteresis: float = 0.05           # down-threshold = up - hysteresis (Schmitt trigger)
    min_dwell_s: float = 5.0           # minimum time in a level before going down
    raise_delay_s: float = 2.0         # demand must stay above a level's threshold this long to raise
                                       #   (rejects single-window noise; microsleep bypasses it)
    conf_min: float = 0.35             # below: hold level and integrator, state "uncertain"
    microsleep_level: int = 2
    repeated_ms_window_s: float = 300.0
    repeated_ms_count: int = 2         # this many in the window -> level 3


@dataclass
class CanConfig:
    msg_id: int = 0x3A0
    period_s: float = 0.1
    channel: str = "vcan0"
    interface: str = "socketcan"


@dataclass
class Config:
    n_boards: int = 3
    gain: int = 8                       # Octopus ADS131M08 PGA gain (see research note)
    filters: FilterConfig = field(default_factory=FilterConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    state: StateConfig = field(default_factory=StateConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    can: CanConfig = field(default_factory=CanConfig)
    data_dir: str = "~/.pieeg-headrest"  # local only: profiles, recordings

    @property
    def fs(self) -> float:
        return self.filters.fs

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        cfg = cls()
        if not path:
            return cfg
        raw = json.loads(Path(path).read_text())
        for section, values in raw.items():
            target = getattr(cfg, section, None)
            if hasattr(target, "__dataclass_fields__") and isinstance(values, dict):
                for k, v in values.items():
                    setattr(target, k, tuple(v) if isinstance(v, list) else v)
            elif section in cfg.__dataclass_fields__:
                setattr(cfg, section, values)
        return cfg

    def data_path(self) -> Path:
        p = Path(self.data_dir).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return p
