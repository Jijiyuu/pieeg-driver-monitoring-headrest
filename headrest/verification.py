"""Human verification (liveness) by cue-response, from the forehead OR the back of the head.

v1 (reconstruction of the prototype): one blink-on-cue, fixed 1.0 s window after
the cue, pass if a blink is detected in the window. Its false-reject rate is the
probability that the reaction time exceeds the window: for ex-Gaussian RTs
(mu 0.45, sigma 0.08, tau 0.2 s), P(RT > 1.0) = 7.4 % -- the reported 7.5 %.

v2:
  * challenges that work at the BACK of the head, where blinks are invisible:
      - "eyes_closed": close the eyes on cue -> occipital alpha rises (Berger effect)
      - "clench": clench the teeth on cue -> broadband EMG burst on all pins
      - "blink": kept for forehead boards (PiEEG XR, Octopus on Fp)
  * response window W = 3.0 s (covers the 99.4th RT percentile even for tau = 0.5 s)
  * randomised cue times (2-5 s apart) and a randomised challenge order, so a
    replayed recording lines up with the cues only by chance
  * Wald's sequential probability ratio test over up to N = 6 trials:
        LLR_k = (mu1 - mu0) / sd^2 * (s_k - (mu0 + mu1) / 2)   (pooled sd: monotone in s_k)
        clipped to ±2.5 so that no single trial can decide (the bounds are ±4.6),
        Λ = Σ LLR_k; accept "human" when Λ >= ln((1-β)/α); reject when Λ <= ln(β/(1-α))
    with α = FAR target, β = FRR target (both 1 %). With the clip, a decision needs
    two net clear trials: a genuine driver who misses one cue (slow, distracted)
    gets more trials instead of failing. If each trial is missed with probability q
    the walk is a gambler's ruin with P(reject) = q^2 / (q^2 + (1-q)^2) -- 0.28 % at
    q = 5 % (study S7 measures it).
The H0/H1 statistic distributions are calibrated in study S7 (simulation) and
should be re-calibrated on the bench (BENCH_GUIDE.md).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .features import band_power, psd

# (mu0, sd0, mu1, sd1) of the per-trial statistic under H0 (no response) / H1 (response).
# Calibrated in studies/s07_human_verification.py (simulation; re-calibrate on the bench).
DEFAULT_MODELS = {
    "eyes_closed": (0.05, 0.08, 0.38, 0.14),
    "clench": (0.10, 0.10, 1.40, 0.30),
    "blink": (-0.40, 0.15, 0.60, 0.20),
}


def alpha_statistic(x: np.ndarray, fs: float, cue: int, window_s: float = 3.0, band=(8.0, 13.0)) -> tuple[float, float]:
    """x: (n, C) cleaned EEG. Returns (s, onset_s): log10 max post/pre alpha power."""
    pre = x[max(0, cue - int(2 * fs)): cue]
    if len(pre) < fs:
        return float("nan"), float("nan")
    f, p = psd(pre, fs)
    a_pre = np.median(np.log10(band_power(f, p, band) + 1e-9))
    best, onset = -np.inf, float("nan")
    w = int(1.0 * fs)
    for k, start in enumerate(range(cue + int(0.25 * fs), cue + int(window_s * fs) - w + 1, int(0.25 * fs))):
        seg = x[start:start + w]
        if len(seg) < w:
            break
        f, p = psd(seg, fs)
        a = np.median(np.log10(band_power(f, p, band) + 1e-9)) - a_pre
        if a > best:
            best = a
        if np.isnan(onset) and a > 0.15:
            onset = (start + w / 2 - cue) / fs
    return float(best), onset


def emg_statistic(emg: np.ndarray, fs: float, cue: int, window_s: float = 3.0) -> tuple[float, float]:
    """emg: (n, C) EMG-band signal. log10 of max post/pre RMS ratio (0.25 s windows)."""
    pre = emg[max(0, cue - int(1.5 * fs)): cue]
    if len(pre) < fs // 2:
        return float("nan"), float("nan")
    r_pre = np.median(np.sqrt(np.mean(pre**2, axis=0))) + 1e-6
    w = int(0.25 * fs)
    best, onset = -np.inf, float("nan")
    for start in range(cue + int(0.1 * fs), cue + int(window_s * fs) - w + 1, w // 2):
        seg = emg[start:start + w]
        r = np.median(np.sqrt(np.mean(seg**2, axis=0))) + 1e-6
        s = np.log10(r / r_pre)
        best = max(best, s)
        if np.isnan(onset) and s > 0.5:
            onset = (start - cue) / fs
    return float(best), onset


def blink_statistic(x: np.ndarray, fs: float, cue: int, window_s: float) -> tuple[float, float]:
    """Forehead blink: log10 of post-cue peak amplitude over 5 x pre-cue RMS."""
    pre = x[max(0, cue - int(1.5 * fs)): cue]
    post = x[cue: cue + int(window_s * fs)]
    if len(pre) < fs // 2 or len(post) == 0:
        return float("nan"), float("nan")
    rms = np.median(np.sqrt(np.mean(pre**2, axis=0))) + 1e-6
    env = np.median(np.abs(post), axis=1)
    s = np.log10(env.max() / (5 * rms))
    onset = float(np.argmax(env > 5 * rms) / fs) if (env > 5 * rms).any() else float("nan")
    return float(s), onset


LLR_CAP = 2.5


def gauss_llr(s: float, model: tuple, cap: float = LLR_CAP) -> float:
    """Per-trial log-likelihood ratio H1/H0 with a pooled sd, so it is monotone in s.

    (With unequal variances an outlier far BELOW both means would favour the wider
    H1 distribution -- e.g. a strong alpha decrease counting as 'eyes closed'.)"""
    mu0, sd0, mu1, sd1 = model
    if not np.isfinite(s):
        return -1.0  # missing data counts mildly against
    sd2 = 0.5 * (sd0**2 + sd1**2)
    llr = (mu1 - mu0) / sd2 * (s - 0.5 * (mu0 + mu1))
    return float(np.clip(llr, -cap, cap))


@dataclass
class SPRT:
    alpha: float = 0.01   # target false-accept rate
    beta: float = 0.01    # target false-reject rate
    max_trials: int = 6
    llr: float = 0.0
    trials: list = field(default_factory=list)

    @property
    def upper(self) -> float:
        return float(np.log((1 - self.beta) / self.alpha))

    @property
    def lower(self) -> float:
        return float(np.log(self.beta / (1 - self.alpha)))

    def add(self, llr: float, info: dict | None = None) -> str:
        self.llr += llr
        self.trials.append({"llr": llr, **(info or {})})
        return self.decision()

    def decision(self) -> str:
        if self.llr >= self.upper:
            return "human"
        if self.llr <= self.lower:
            return "reject"
        if len(self.trials) >= self.max_trials:
            return "human" if self.llr > 0.0 else "reject"  # truncated SPRT: sign of the evidence
        return "continue"


@dataclass
class Challenge:
    kind: str
    t_cue: float
    prompt: str


PROMPTS = {"eyes_closed": "Close your eyes now, open them at the tone",
           "clench": "Clench your teeth briefly now",
           "blink": "Blink twice now"}


class HumanVerifierV2:
    """Schedules randomised challenges and runs the SPRT on their responses."""

    def __init__(self, kinds=("eyes_closed", "clench"), seed: int | None = None, window_s: float = 3.0,
                 models: dict | None = None, alpha: float = 0.01, beta: float = 0.01, max_trials: int = 6):
        self.kinds = kinds
        self.rng = np.random.default_rng(seed)
        self.window_s = window_s
        self.models = {**DEFAULT_MODELS, **(models or {})}
        self.sprt = SPRT(alpha, beta, max_trials)

    def next_challenge(self, t_now: float) -> Challenge:
        kind = str(self.rng.choice(self.kinds))
        t = t_now + float(self.rng.uniform(2.0, 5.0))
        return Challenge(kind, t, PROMPTS[kind])

    def score(self, kind: str, eeg: np.ndarray, emg: np.ndarray, fs: float, cue: int) -> tuple[float, float]:
        if kind == "eyes_closed":
            return alpha_statistic(eeg, fs, cue, self.window_s)
        if kind == "clench":
            return emg_statistic(emg, fs, cue, self.window_s)
        return blink_statistic(eeg, fs, cue, self.window_s)

    def add_trial(self, kind: str, s: float, onset: float) -> str:
        return self.sprt.add(gauss_llr(s, self.models[kind]), {"kind": kind, "s": s, "onset": onset})


def v1_blink_test(x: np.ndarray, fs: float, cue: int, window_s: float = 1.0, k_sigma: float = 5.0) -> bool:
    """Prototype-style test: one blink must be detected within window_s after the cue."""
    s, _ = blink_statistic(x, fs, cue, window_s)
    return bool(np.isfinite(s) and s > np.log10(k_sigma / 5.0))


def exgauss_tail(t: float, mu: float, sigma: float, tau: float) -> float:
    """P(RT > t) for an ex-Gaussian RT (closed form)."""
    from scipy.stats import norm
    z = (t - mu) / sigma
    return float(1 - norm.cdf(z) + np.exp(-(t - mu) / tau + sigma**2 / (2 * tau**2)) * norm.cdf(z - sigma / tau))
