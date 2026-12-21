"""Graded alert controller.

Structure (a PI controller with a quantised, hysteretic output):

    s(t)  smoothed drowsiness probability (1st-order lag tau_s, from StateEstimator)
    e(t)  = s(t) - p_ref
    L'(t) = ki * e(t) - L(t) / tau_leak,   0 <= L <= L_max     (leaky integral, anti-windup clamp)
    u(t)  = kp * max(e, 0) + L(t)                               (alert demand)
    level = Q_h(u)  with up-thresholds (u1, u2, u3), a raise delay (u must stay above u_k
                    for T_r = 2 s), hysteresis h and a minimum dwell for going down

Two time scales by design:
  * fast proportional path: severity -> level in seconds (settling < 10 s, study S8)
  * slow integral path: persistent drowsiness escalates one level in ~45-60 s
    (an unanswered chime becomes seat vibration, then "take a break")

Overrides: a microsleep forces level >= 2; repeated microsleeps (2 in 5 min) force level 3.
Gating: when confidence < conf_min or the head is off the headrest, the level and
the integrator are HELD (neither raised on unreliable data nor dropped while the
driver cannot be observed); the output state says "uncertain".

Levels: 0 none, 1 chime, 2 chime + seat vibration, 3 "take a break" (persistent).
ADAS request flags (advisory; the vehicle decides): bit0 assist_increase (level >= 2),
bit1 attention_critical (microsleep active), bit2 driver_unobservable.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy import signal

from .config import AlertConfig

LEVEL_NAMES = {0: "none", 1: "chime", 2: "seat vibration", 3: "take a break"}


@dataclass
class AlertOutput:
    t: float
    level: int
    demand: float
    load: float
    held: bool
    reason: str
    adas_flags: int
    changed: bool


class AlertController:
    def __init__(self, cfg: AlertConfig, level3_min_dwell_s: float = 60.0):
        self.cfg = cfg
        self.level = 0
        self.L = 0.0
        self.t_level = None
        self.t_last = None
        self.ms_times: deque = deque()
        self.level3_min_dwell_s = level3_min_dwell_s
        self.history: list[tuple[float, int, str]] = []
        self.above_since: list[float | None] = [None, None, None]

    def reset(self):
        self.level, self.L, self.t_level = 0, 0.0, None
        self.ms_times.clear()
        self.above_since = [None, None, None]

    def _thr_up(self, lvl: int) -> float:
        return self.cfg.up[lvl - 1]

    def _thr_down(self, lvl: int) -> float:
        # Schmitt trigger: down = up - h, but never below up/2 (u >= 0, so a negative
        # down-threshold would make the level impossible to leave)
        up = self.cfg.up[lvl - 1]
        return max(up - self.cfg.hysteresis, 0.5 * up)

    def update(self, t: float, s: float, confidence: float, head_present: bool,
               microsleep_onset: bool = False, microsleep_active: bool = False) -> AlertOutput:
        c = self.cfg
        dt = 0.0 if self.t_last is None else max(0.0, t - self.t_last)
        self.t_last = t
        if self.t_level is None:
            self.t_level = t
        prev = self.level
        reason = ""
        held = (confidence < c.conf_min) or (not head_present)
        e = s - c.p_ref
        if not held:
            # leaky integral with anti-windup clamp (exact discretisation of the linear part)
            if dt > 0:
                a = np.exp(-dt / c.leak_tau_s)
                self.L = float(np.clip(a * self.L + c.ki * c.leak_tau_s * (1 - a) * e, 0.0, c.load_max))
            u = c.kp * max(e, 0.0) + self.L
            target = 0
            for lvl in (1, 2, 3):
                if u >= self._thr_up(lvl):
                    if self.above_since[lvl - 1] is None:
                        self.above_since[lvl - 1] = t
                    if t - self.above_since[lvl - 1] >= c.raise_delay_s - 1e-9:
                        target = lvl
                else:
                    self.above_since[lvl - 1] = None
            if target > self.level:
                self.level = target
                reason = f"demand {u:.2f} >= {self._thr_up(target):.2f}"
            elif self.level > 0 and u < self._thr_down(self.level):
                dwell = c.min_dwell_s if self.level < 3 else self.level3_min_dwell_s
                if t - self.t_level >= dwell:
                    self.level -= 1
                    reason = "recovered"
        else:
            u = c.kp * max(e, 0.0) + self.L
            reason = "held: low confidence" if head_present else "held: head off headrest"

        # microsleep overrides (applied even when held: the event itself is the evidence)
        if microsleep_onset:
            self.ms_times.append(t)
        while self.ms_times and t - self.ms_times[0] > c.repeated_ms_window_s:
            self.ms_times.popleft()
        if microsleep_onset and self.level < c.microsleep_level:
            self.level = c.microsleep_level
            reason = "microsleep"
        if len(self.ms_times) >= c.repeated_ms_count and self.level < 3:
            self.level = 3
            reason = f"{len(self.ms_times)} microsleeps in {c.repeated_ms_window_s:.0f} s"

        changed = self.level != prev
        if changed:
            self.t_level = t
            self.history.append((t, self.level, reason))
        flags = (1 if self.level >= 2 else 0) | (2 if microsleep_active else 0) | (4 if not head_present else 0)
        return AlertOutput(t, self.level, float(u), float(self.L), held, reason, flags, changed)


# ------------------------------------------------------------------ linear analysis (S8)
def smoothing_tf(tau_s: float):
    """G_s(s) = 1 / (tau_s s + 1)."""
    return np.array([1.0]), np.array([tau_s, 1.0])


def controller_tf(cfg: AlertConfig):
    """C(s) = kp + ki / (s + 1/tau_leak)  (linear part, e > 0 region, no clamp)."""
    a = 1.0 / cfg.leak_tau_s
    return np.array([cfg.kp, cfg.kp * a + cfg.ki]), np.array([1.0, a])


def driver_tf(k_a: float, tau_d: float, delay_s: float):
    """Driver drowsiness response to alert demand: -k_a e^{-s d} / (tau_d s + 1) (Pade 1st order)."""
    num = np.polymul([-k_a], [-delay_s / 2, 1.0])
    den = np.polymul([tau_d, 1.0], [delay_s / 2, 1.0])
    return num, den


def closed_loop_poly(cfg: AlertConfig, tau_s: float, window_s: float, k_a: float, tau_d: float, delay_s: float):
    """Characteristic polynomial 1 + C G_s G_w P = 0 of the linearised drowsiness loop
    (the minus sign of the driver plant is the negative feedback: alerts reduce drowsiness)."""
    Cn, Cd = controller_tf(cfg)
    Gn, Gd = smoothing_tf(tau_s)
    T = window_s / 2.0
    Wn, Wd = np.array([-T / 2, 1.0]), np.array([T / 2, 1.0])  # 1st-order Pade of the window delay
    Pn, Pd = driver_tf(k_a, tau_d, delay_s)
    num = np.polymul(np.polymul(np.polymul(Cn, Gn), Wn), -Pn)  # loop gain with feedback sign
    den = np.polymul(np.polymul(np.polymul(Cd, Gd), Wd), Pd)
    return np.polyadd(den, num), num, den


def open_loop_step_level(cfg: AlertConfig, tau_s: float, p0: float, p1: float, fs_hop: float = 0.2,
                         T: float = 60.0, window_delay_s: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate the alert level for a step of the raw drowsiness probability p0 -> p1 at t=0."""
    ctl = AlertController(cfg)
    a = 1.0 - np.exp(-fs_hop / tau_s)
    s = p0
    ts = np.arange(-10.0, T, fs_hop)
    lv, us = [], []
    for t in ts:
        p = p1 if t >= window_delay_s else p0
        s += a * (p - s)
        o = ctl.update(t, s, 1.0, True)
        lv.append(o.level)
        us.append(o.demand)
    return ts, np.array(lv), np.array(us)


def settling_time(ts: np.ndarray, levels: np.ndarray, t0: float = 0.0) -> float:
    final = levels[-1]
    after = ts >= t0
    wrong = np.flatnonzero(after & (levels != final))
    if len(wrong) == 0:
        return 0.0
    return float(ts[wrong[-1]] + (ts[1] - ts[0]) - t0)


def bode_margins(num, den):
    """Gain/phase margins of a loop transfer function (rad/s grid)."""
    w = np.logspace(-4, 2, 4000)
    _, h = signal.freqs(num, den, worN=w)
    mag = np.abs(h)
    ph = np.unwrap(np.angle(h))
    gm, pm = np.inf, np.inf
    idx = np.flatnonzero(np.diff(np.sign(ph + np.pi)))
    if len(idx):
        gm = 1.0 / mag[idx[0]]
    idx = np.flatnonzero(np.diff(np.sign(mag - 1.0)))
    if len(idx):
        pm = np.degrees(np.pi + ph[idx[0]])
    return gm, pm
