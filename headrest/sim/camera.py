"""Simulated driver camera: mean skin RGB per frame with a pulse, for rPPG tests.

Pulse model: beat times from an RR process with HRV
    RR_k = RR0 (1 + a_LF sin(2π 0.1 t) + a_HF sin(2π f_resp t)) + white jitter
    HR0 = 72 - 10 x (x = drowsiness 0..1), RMSSD rises with x (vagal)
Per beat a skewed pulse shape. The pulsatile colour vector is the standard skin
vector of the POS paper (R:G:B = 0.33:0.77:0.53 normalised), amplitude ~0.2 %
of the DC level (green). Disturbances: illumination flicker and slow changes
(street lights, tunnels), head motion (multiplicative, all channels), camera
noise, and face-lost frames (NaN) while the driver looks away.
"""
from __future__ import annotations

import numpy as np

PULSE_VEC = np.array([0.33, 0.77, 0.53])
SKIN_DC = np.array([150.0, 110.0, 90.0])


class SimCamera:
    def __init__(self, fps: float = 30.0, seed: int = 0, pulse_amp: float = 0.002, noise: float = 0.04,
                 illum: float = 0.02, motion: float = 0.004, face_lost_rate_per_min: float = 0.5):
        self.fps = fps
        self.rng = np.random.default_rng(seed)
        self.pulse_amp = pulse_amp
        self.noise = noise
        self.illum = illum
        self.motion = motion
        self.lost_rate = face_lost_rate_per_min / 60.0
        self.t = 0.0
        self.next_beat = 0.0
        self.beat_times: list[float] = []
        self.all_beats: list[float] = []
        self.lost_until = -1.0
        self.f_resp = 0.25
        self._illum_state = 0.0
        self._mot_state = 0.0

    def hr0(self, x: float) -> float:
        return 72.0 - 10.0 * x

    def generate(self, dt: float, x: float, head_on: bool = True):
        """Returns (t (n,), rgb (n, 3), hr_true) for the next dt seconds."""
        n = int(round(dt * self.fps))
        t = self.t + np.arange(n) / self.fps
        rr0 = 60.0 / self.hr0(x)
        a_hf = 0.03 + 0.03 * x  # vagal modulation grows with sleepiness (provisional)
        # beats up to the end of the block
        while self.next_beat <= t[-1] + 2.0:
            tb = self.next_beat
            rr = rr0 * (1 + 0.03 * np.sin(2 * np.pi * 0.1 * tb) + a_hf * np.sin(2 * np.pi * self.f_resp * tb)) \
                + 0.01 * self.rng.standard_normal()
            self.beat_times.append(tb)
            self.all_beats.append(tb)
            self.next_beat = tb + rr
        self.beat_times = [b for b in self.beat_times if b > t[0] - 3.0]
        if len(self.all_beats) > 2000:
            del self.all_beats[:1000]
        pulse = np.zeros(n)
        for b in self.beat_times:
            u = (t - b) / rr0
            m = (u >= 0) & (u < 1)
            pulse[m] += np.exp(-((u[m] - 0.18) / 0.08) ** 2) + 0.4 * np.exp(-((u[m] - 0.45) / 0.12) ** 2)
        pulse -= 0.35
        a = np.exp(-1.0 / (self.fps * 5.0))
        ill = np.empty(n)
        mot = np.empty(n)
        for i in range(n):
            self._illum_state = a * self._illum_state + np.sqrt(1 - a * a) * self.rng.standard_normal()
            self._mot_state = 0.8 * self._mot_state + 0.6 * self.rng.standard_normal()
            ill[i] = self._illum_state
            mot[i] = self._mot_state
        dc = SKIN_DC * (1 + self.illum * ill[:, None]) * (1 + self.motion * mot[:, None])
        rgb = dc * (1 + self.pulse_amp * pulse[:, None] * PULSE_VEC / PULSE_VEC[1])
        rgb += self.noise * self.rng.standard_normal((n, 3))
        # face lost (looking over the shoulder, hand in front of the face)
        for i in range(n):
            if t[i] >= self.lost_until and self.rng.random() < self.lost_rate / self.fps:
                self.lost_until = t[i] + self.rng.uniform(0.5, 3.0)
            if t[i] < self.lost_until:
                rgb[i] = np.nan
        self.t = t[-1] + 1 / self.fps
        return t, rgb, self.hr0(x)

    def true_hrv(self, t0: float, t1: float) -> tuple[float, float]:
        """RMSSD and mean HR of the generated beats in [t0, t1]."""
        b = np.array([x for x in self.all_beats if t0 <= x <= t1])
        if len(b) < 3:
            return float("nan"), float("nan")
        rr = np.diff(b) * 1000
        return float(np.sqrt(np.mean(np.diff(rr) ** 2))), float(60000 / rr.mean())
