"""Adaptive road-vibration canceller (problem 1).

Adaptive noise cancellation (Widrow et al., 1975) with a multi-reference FIR
filter per EEG channel. Per EEG channel i:

    d_i(n)  = s_i(n) + v_i(n)               primary: EEG + vibration artefact
    x(n)    = [r_1(n..n-L+1), ..., r_R(n..n-L+1)]   reference taps (IMU axes), N = R*L
    y_i(n)  = w_i(n)^T x(n)                 artefact estimate
    e_i(n)  = d_i(n) - y_i(n)               cleaned EEG (the output)

Two update laws (MotionConfig.method):

RLS (default), exponentially weighted, forgetting factor λ:
    k(n)    = P x / (λ + x^T P x)
    w_i    += clip(e_i, ±c) k(n)
    P       = (P - k x^T P) / λ
  The reference is the same for every channel, so the inverse correlation
  matrix P (N x N) and the gain k are shared: cost O(N^2 + C N) per sample.
  RLS converges in ~2N samples whatever the eigenvalue spread of the
  reference -- road vibration is strongly coloured (body resonances at 1.3,
  4.5 and 12 Hz), which is what makes NLMS slow. Memory 1/(1-λ) samples
  (λ = 0.9998 -> 5000 samples = 20 s), excess MSE ~ N(1-λ)/(1+λ) of the EEG
  power (0.18 % for N = 18), so the EEG itself is left alone. Shorter memory or
  more taps fit more EEG by chance (S2: -5 % index bias at N = 24, λ = 0.9995).
  Windup guard: P is only updated while the reference carries vibration
  (x^T x > excite) and its trace is bounded (covariance resetting), so a
  parked car cannot make P blow up.

NLMS (kept for comparison in S2):
    w_i    += mu clip(e_i, ±c) x / (eps + x^T x)
  Stable for 0 < mu < 2, misadjustment ~ mu/(2-mu), time constant ~ N/mu
  samples for a white reference. S2 shows why it is not the default: with a
  memory short enough to track the slowly changing coupling (mu = 0.05, ~4 s)
  its gradient noise lands in the beta band and it partly cancels the narrow-
  band alpha with the narrow-band vibration reference, lowering the index by
  ~25 % even with NO vibration coupled in; with a small mu it cannot track.

Because EEG is statistically independent of road vibration, either filter can
only remove the part of v_i that is linearly predictable from the IMU; the
residual floor is the incoherent part of the artefact (set by physics, not by
the filter). Robustness: adaptation freezes on channels without contact, the
error is clipped at c = 50 µV in the update (a pin popping off cannot throw the
weights away before the quality gate reacts), and a channel whose artefact
estimate exceeds 100 µV RMS is reset to w = 0.

The reference is band-limited with the same HP/LP as the EEG so both sides of
the canceller see the same band.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from .config import FilterConfig, MotionConfig
from .filters import StreamingSOS, design_hp, design_lp


class MotionCanceller:
    def __init__(self, n_ch: int, n_ref: int, cfg: MotionConfig, fcfg: FilterConfig):
        self.cfg = cfg
        self.n_ch = n_ch
        self.n_ref = n_ref
        self.L = cfg.taps
        self.N = n_ref * self.L
        self.method = cfg.method
        self.W = np.zeros((n_ch, self.N))
        self.hist = np.zeros((n_ref, self.L))  # tap delay line per reference
        self.P = np.eye(self.N) * cfg.rls_p0
        sos = np.vstack([design_hp(fcfg), design_lp(fcfg)])
        self.ref_filter = StreamingSOS(sos, n_ref)
        self.last_artifact_rms = np.zeros(n_ch)
        self.n_resets = 0
        self.n_p_resets = 0

    def reset(self):
        self.W[:] = 0
        self.hist[:] = 0
        self.P = np.eye(self.N) * self.cfg.rls_p0

    def process(self, d: np.ndarray, ref: np.ndarray, adapt_mask: np.ndarray | None = None) -> np.ndarray:
        """d: (n, n_ch) band-passed EEG; ref: (n, n_ref) raw reference (NaN allowed).

        adapt_mask: (n_ch,) bool, channels allowed to adapt (contact OK).
        Returns the cleaned EEG (n, n_ch). NaN channels pass through as NaN.
        """
        n = d.shape[0]
        if not self.cfg.enabled or ref is None or ref.shape[1] == 0 or np.isnan(ref).all():
            return d
        # reference in physical units (m/s^2)
        r = self.ref_filter.process(np.nan_to_num(ref))
        clip = self.cfg.err_clip_uv
        am = np.ones(self.n_ch, bool) if adapt_mask is None else adapt_mask.astype(bool)
        out = np.empty_like(d)
        dd = np.nan_to_num(d)
        nanmask = ~np.isfinite(d)
        art = np.zeros(self.n_ch)
        rls = self.method == "rls"
        lam, excite, p_max = self.cfg.rls_lambda, self.cfg.rls_excite, self.cfg.rls_p_max
        mu, eps, leak = self.cfg.mu, self.cfg.eps, self.cfg.leak
        for t in range(n):
            self.hist[:, 1:] = self.hist[:, :-1]
            self.hist[:, 0] = r[t]
            x = self.hist.ravel()
            y = self.W @ x
            e = dd[t] - y
            out[t] = e
            art += y * y
            upd = am & ~nanmask[t]
            xx = x @ x
            if rls:
                if xx < excite:
                    continue  # no vibration: nothing to learn, P must not wind up
                Px = self.P @ x
                k = Px / (lam + x @ Px)
                self.W[upd] += np.outer(np.clip(e[upd], -clip, clip), k)
                self.P = (self.P - np.outer(k, Px)) / lam
            else:
                g = mu / (eps + xx)
                if leak:
                    self.W[upd] *= (1.0 - leak)
                self.W[upd] += g * np.outer(np.clip(e[upd], -clip, clip), x)
        if rls:
            self.P = 0.5 * (self.P + self.P.T)
            tr = np.trace(self.P)
            if not np.isfinite(tr) or tr > p_max:
                self.P = np.eye(self.N) * self.cfg.rls_p0
                self.n_p_resets += 1
        self.last_artifact_rms = np.sqrt(art / max(n, 1))
        # divergence guard: an artefact estimate no physical vibration can produce
        bad = self.last_artifact_rms > self.cfg.max_artifact_uv
        if bad.any():
            self.W[bad] = 0.0
            self.n_resets += int(bad.sum())
        out[nanmask] = np.nan
        return out


NLMSCanceller = MotionCanceller  # backwards-compatible name


def theoretical_misadjustment(mu: float) -> float:
    """NLMS excess-MSE ratio."""
    return mu / (2.0 - mu)


def theoretical_misadjustment_rls(lam: float, n_weights: int) -> float:
    """RLS excess-MSE ratio ~ N (1 - λ) / (1 + λ)."""
    return n_weights * (1.0 - lam) / (1.0 + lam)


def theoretical_time_constant_samples(mu: float, n_weights: int) -> float:
    """NLMS, white reference."""
    return n_weights / mu


def coherence_bound(artifact: np.ndarray, ref: np.ndarray, fs: float, band=(2.0, 20.0)) -> float:
    """Best achievable residual fraction of artefact power for a linear canceller:
    1 - multiple coherence (averaged over the band). Diagnostic for S2."""
    f, cxx = signal.welch(artifact, fs=fs, nperseg=512)
    num = np.zeros_like(cxx)
    for k in range(ref.shape[1]):
        _, c = signal.coherence(artifact, ref[:, k], fs=fs, nperseg=512)
        num += c  # upper bound approximation for weakly correlated axes
    m = (f >= band[0]) & (f <= band[1])
    return float(np.clip(1.0 - np.mean(np.clip(num[m], 0, 1)), 0, 1))
