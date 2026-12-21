"""Headrest acceleration model (3 axes, m/s^2).

Shape: white noise through second-order resonators for the main car-body
modes seen at a seat (sources: ISO 5982 ranges 0.5-20 Hz, seat-to-head peaks
near 2 Hz (x) and 4 Hz (z) in the Southampton review; wheel-hop ~10-15 Hz),
plus a broadband 2-20 Hz component, plus the engine 2nd order. Amplitudes are
scaled to a target RMS per road class. The level classes are assumptions for
simulation (not measured in a car), roughly: smooth motorway 0.15 m/s^2,
typical road 0.4, rough asphalt 0.8, cobbles 1.5 (vertical, unweighted).
"""
from __future__ import annotations

import numpy as np
from scipy import signal

ROADS = {
    "parked": 0.0,
    "idle": 0.03,
    "smooth": 0.15,
    "typical": 0.40,
    "rough": 0.80,
    "cobble": 1.50,
}
AXIS_RATIO = np.array([0.6, 0.4, 1.0])  # x (fore-aft), y (lateral), z (vertical)


def _resonator(f0, zeta, fs):
    w0 = 2 * np.pi * f0
    b, a = signal.bilinear([w0**2], [1, 2 * zeta * w0, w0**2], fs)
    return signal.tf2sos(b, a)


class RoadVibration:
    def __init__(self, fs: float = 250.0, road: str = "typical", rpm: float = 2000.0, seed: int = 0):
        self.fs = fs
        self.rng = np.random.default_rng(seed)
        self.set_road(road)
        self.rpm = rpm
        self.phase = 0.0
        comps = [_resonator(1.3, 0.3, fs), _resonator(4.5, 0.25, fs), _resonator(12.0, 0.2, fs),
                 signal.butter(2, [2.0, 20.0], btype="bandpass", fs=fs, output="sos")]
        self.weights = np.array([0.5, 1.0, 0.8, 1.0])
        self.filters = comps
        self.zi = [np.zeros((s.shape[0], 2, 3)) for s in comps]
        # normalise each component to unit variance on white input
        self.norm = []
        w = np.random.default_rng(1).standard_normal(40000)
        for s in comps:
            self.norm.append(1.0 / np.std(signal.sosfilt(s, w)[5000:]))
        tot = np.sqrt(np.sum(self.weights**2))
        self.weights = self.weights / tot
        self.pothole_rate_hz = 0.0

    def set_road(self, road: str | float):
        self.road = road
        self.rms_z = ROADS[road] if isinstance(road, str) else float(road)
        self.pothole_rate_hz = {"rough": 0.05, "cobble": 0.2}.get(road, 0.0) if isinstance(road, str) else 0.0

    def generate(self, n: int) -> np.ndarray:
        """(n, 3) acceleration at the headrest frame, m/s^2."""
        out = np.zeros((n, 3))
        if self.rms_z <= 0:
            return out + 0.002 * self.rng.standard_normal((n, 3))
        w = self.rng.standard_normal((n, 3))
        w[:, 0] = 0.6 * w[:, 2] + 0.8 * w[:, 0]  # fore-aft partly correlated with vertical (pitch)
        for i, s in enumerate(self.filters):
            y, self.zi[i] = signal.sosfilt(s, w, axis=0, zi=self.zi[i])
            out += self.weights[i] * self.norm[i] * y
        out *= self.rms_z * AXIS_RATIO
        # engine 2nd order (4-cylinder)
        f_e = 2 * self.rpm / 60.0
        ph = self.phase + 2 * np.pi * f_e * np.arange(1, n + 1) / self.fs
        self.phase = ph[-1] % (2 * np.pi)
        out[:, 2] += 0.05 * np.sin(ph)
        # potholes / joints: damped impulses
        if self.pothole_rate_hz > 0:
            k = self.rng.poisson(self.pothole_rate_hz * n / self.fs)
            for _ in range(k):
                i0 = self.rng.integers(0, n)
                tt = np.arange(n - i0) / self.fs
                out[i0:, 2] += 4 * self.rms_z * np.exp(-tt / 0.08) * np.sin(2 * np.pi * 8 * tt)
        return out
