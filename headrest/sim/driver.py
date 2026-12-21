"""Driver model: latent drowsiness, eyes, microsleeps, head contact, responses.

x(t) in [0, 1] is latent drowsiness (0 fully alert, 1 asleep at the wheel).
    x_base' = (x_drive(t) - x_base) / tau_x + OU noise      (time-on-task / circadian drive)
    a(t)    = sum of alert-induced arousal pulses, each decaying with tau_a
    x(t)    = clip(x_base - a, 0, 1)
Alerts raise arousal (level 1: chime +0.15, level 2: vibration +0.30); a break
(level 3 acted upon) lowers the drive. Microsleeps: Poisson with a rate that
rises steeply above x = 0.6 (assumption, shaped after the microsleep literature
showing they cluster in the drowsiest periods). Reaction times to cues are
ex-Gaussian (mu, sigma, tau): the long right tail is what made the original
fixed-window blink test reject slow responders.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SCENARIOS = {
    # name: (x0, ramp per minute, tau_x s)
    "alert_commute": (0.10, 0.002, 120.0),
    "night_drive": (0.25, 0.012, 90.0),
    "sleep_deprived": (0.55, 0.010, 60.0),
    "flat": (0.20, 0.0, 60.0),
}


@dataclass
class DriverParams:
    name: str = "driver_a"
    iaf: float = 10.0               # individual alpha frequency (Hz)
    theta0: float = 2.0             # band amplitudes, µV RMS in a short (Octopus) derivation
    alpha0: float = 2.5
    beta0: float = 1.5
    delta0: float = 2.0
    pink0: float = 2.0
    alpha_reactivity: float = 3.0   # eyes-closed alpha power factor (Berger effect)
    effect_scale: float = 1.0       # scales the drowsiness effect on band powers
    rt_mu: float = 0.45             # reaction time, ex-Gaussian (s)
    rt_sigma: float = 0.08
    rt_tau: float = 0.20
    lapse: float = 0.02             # probability of not responding to one cue
    neck_emg_uv: float = 4.0
    board_gain: tuple = (1.0, 0.9, 0.9)
    seed: int = 0

    @classmethod
    def random(cls, rng: np.random.Generator, name: str = "driver") -> "DriverParams":
        return cls(
            name=name,
            iaf=float(np.clip(rng.normal(10.0, 0.9), 8.0, 12.5)),
            theta0=float(rng.lognormal(np.log(2.0), 0.25)),
            alpha0=float(rng.lognormal(np.log(2.5), 0.35)),
            beta0=float(rng.lognormal(np.log(1.5), 0.25)),
            delta0=float(rng.lognormal(np.log(2.0), 0.25)),
            pink0=float(rng.lognormal(np.log(2.0), 0.2)),
            alpha_reactivity=float(rng.lognormal(np.log(2.8), 0.45)),
            rt_mu=float(np.clip(rng.normal(0.45, 0.07), 0.3, 0.7)),
            rt_sigma=float(np.clip(rng.normal(0.08, 0.02), 0.03, 0.15)),
            rt_tau=float(np.clip(rng.lognormal(np.log(0.18), 0.4), 0.05, 0.8)),
            neck_emg_uv=float(rng.lognormal(np.log(4.0), 0.4)),
            board_gain=tuple(float(g) for g in rng.uniform(0.75, 1.15, 3)),
            seed=int(rng.integers(1 << 30)),
        )

    def draw_rt(self, rng: np.random.Generator) -> float | None:
        if rng.random() < self.lapse:
            return None
        return float(max(0.15, rng.normal(self.rt_mu, self.rt_sigma) + rng.exponential(self.rt_tau)))


@dataclass
class DriverState:
    t: float = 0.0
    x: float = 0.0
    eyes_closed: bool = False
    microsleep: bool = False
    head_on: bool = True
    head_partial: tuple = ()        # boards that lost contact while the head is on
    clench: bool = False
    blink: bool = False
    events: list = field(default_factory=list)


class DriverModel:
    def __init__(self, params: DriverParams, scenario: str = "night_drive", fs: float = 250.0,
                 lift_rate_per_min: float = 0.5, seed: int = 0):
        self.p = params
        self.fs = fs
        self.rng = np.random.default_rng(seed)
        x0, self.ramp, self.tau_x = SCENARIOS[scenario] if isinstance(scenario, str) else scenario
        self.x_base = x0
        self.drive_offset = x0
        self.arousal: list[tuple[float, float]] = []  # (t0, amplitude)
        self.tau_a = 90.0
        self.st = DriverState(x=x0)
        self.lift_rate = lift_rate_per_min / 60.0
        self.ms_until = -1.0
        self.closed_until = -1.0
        self.lift_until = -1.0
        self.clench_until = -1.0
        self.blink_until = -1.0
        self.forced_x: float | None = None
        self.pending: list[tuple[float, str, float]] = []  # (t, kind, duration) scheduled responses

    # ---- external inputs ----------------------------------------------------
    def alert(self, t: float, level: int):
        boost = {1: 0.15, 2: 0.30, 3: 0.30}.get(level, 0.0)
        if boost:
            self.arousal.append((t, boost))
        if level == 3:
            self.st.events.append((t, "break_advised"))

    def take_break(self, t: float, minutes: float = 15.0):
        self.drive_offset = max(0.05, self.drive_offset - 0.4)
        self.x_base = max(0.05, self.x_base - 0.4)
        self.st.events.append((t, "break"))

    def cue(self, t: float, kind: str, duration: float = 3.0) -> float | None:
        """Present a verification cue; the driver responds after an ex-Gaussian RT (or lapses).

        kind: 'blink' | 'eyes_closed' | 'clench'. Returns the response onset time or None.
        """
        rt = self.p.draw_rt(self.rng)
        if rt is None:
            return None
        self.pending.append((t + rt, kind, duration))
        return t + rt

    def set_x(self, x: float | None):
        self.forced_x = x

    def lift_head(self, t: float, duration: float):
        self.lift_until = t + duration

    # ---- dynamics -------------------------------------------------------------
    def step(self, t: float, dt: float) -> DriverState:
        s = self.st
        s.t = t
        drive = np.clip(self.drive_offset + self.ramp * t / 60.0, 0.0, 1.0)
        self.x_base += (drive - self.x_base) * dt / self.tau_x + 0.01 * np.sqrt(dt) * self.rng.standard_normal()
        a = sum(A * np.exp(-(t - t0) / self.tau_a) for t0, A in self.arousal if t >= t0)
        self.arousal = [(t0, A) for t0, A in self.arousal if t - t0 < 6 * self.tau_a]
        s.x = float(np.clip(self.x_base - a, 0.0, 1.0)) if self.forced_x is None else self.forced_x

        # microsleeps (not during an active one)
        if t >= self.ms_until:
            s.microsleep = False
            rate = 0.0 if s.x < 0.6 else 0.02 * np.exp(8.0 * (s.x - 0.6))  # events / s
            if self.rng.random() < rate * dt:
                dur = float(np.clip(self.rng.lognormal(np.log(3.0), 0.5), 1.0, 12.0))
                self.ms_until = t + dur
                s.microsleep = True
                s.events.append((t, f"microsleep {dur:.1f}s"))
        else:
            s.microsleep = True

        # cued responses
        for item in list(self.pending):
            t_on, kind, dur = item
            if t >= t_on:
                self.pending.remove(item)
                if kind == "eyes_closed":
                    self.closed_until = t + dur
                elif kind == "clench":
                    self.clench_until = t + min(dur, 1.0)
                elif kind == "blink":
                    self.blink_until = t + 0.3
                s.events.append((t, f"response {kind}"))
        s.eyes_closed = t < self.closed_until or s.microsleep
        s.clench = t < self.clench_until
        s.blink = t < self.blink_until

        # spontaneous head lift-off (mirror checks, reaching)
        if t >= self.lift_until and self.rng.random() < self.lift_rate * dt:
            self.lift_until = t + float(self.rng.uniform(1.0, 4.0))
            s.events.append((t, "head_lift"))
        s.head_on = t >= self.lift_until
        return s
