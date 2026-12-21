"""BLE transport emulator: per-board clock drift, latency, jitter, bursty loss.

Each board samples on its own crystal: sample k is taken at master time
    t_b(k) = t0_b + k / (fs (1 + d_b)),  d_b ~ N(0, 30 ppm)
Its notification leaves at the next connection event (CI = 7.5 ms, the firmware
default), plus a per-board floor latency and exponential jitter; BLE delivers in
order. Loss follows a two-state Gilbert-Elliott chain (good: 0.1 % loss, bad:
30 % loss; mean bad burst 10 notifications), which is how 2.4 GHz interference
in a car behaves (bursts, not independent drops).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..protocol import encode_ironbci, encode_octopus


@dataclass
class LinkParams:
    drift_ppm: float = 0.0
    t0: float = 0.0
    floor_s: float = 0.006
    jitter_mean_s: float = 0.004
    ci_s: float = 0.0075
    p_loss_good: float = 0.001
    p_loss_bad: float = 0.30
    p_g2b: float = 0.002
    p_b2g: float = 0.10
    frames_per_notif: int = 1
    frame: str = "A2"        # "A0" (EEG only), "A2" (EEG + IMU), "iron" (IronBCI 192 B)


class BoardLink:
    def __init__(self, params: LinkParams, fs: float = 250.0, seed: int = 0):
        self.p = params
        self.fs = fs
        self.rng = np.random.default_rng(seed)
        self.k = 0               # next board sample index
        self.counter = 0
        self.bad = False
        self.last_arrival = -np.inf
        self.pending_frames: list[bytes] = []
        self.pending_raw: list[np.ndarray] = []
        self.sent = 0
        self.lost = 0

    def sample_time(self, k: np.ndarray | int):
        return self.p.t0 + np.asarray(k) / (self.fs * (1.0 + self.p.drift_ppm * 1e-6))

    def take(self, master_t0: float, master_vals: np.ndarray, master_imu: np.ndarray | None):
        """Board samples that fall inside the master block starting at master_t0.

        master_vals: (n, 16) raw counts on the master grid. Each board sample takes
        the master sample nearest to its own sampling instant (clock drift = rare
        sample slips). Returns a list of (t_send, bytes) notifications.
        """
        n = master_vals.shape[0]
        t_end = master_t0 + n / self.fs
        out = []
        while True:
            ts = float(self.sample_time(self.k))
            if ts >= t_end - 0.5 / self.fs:
                break
            m = int(round((ts - master_t0) * self.fs))
            m = min(max(m, 0), n - 1)
            raw = master_vals[m]
            if self.p.frame == "iron":
                self.pending_raw.append(raw)
                if len(self.pending_raw) == 2:
                    out.append((ts, encode_ironbci(np.vstack(self.pending_raw))))
                    self.pending_raw = []
            else:
                imu = master_imu[m] if (self.p.frame == "A2" and master_imu is not None) else None
                self.pending_frames.append(encode_octopus(self.counter, raw, imu))
                self.counter = (self.counter + 1) & 0xFF
                if len(self.pending_frames) >= self.p.frames_per_notif:
                    out.append((ts, b"".join(self.pending_frames)))
                    self.pending_frames = []
            self.k += 1
        return out

    def deliver(self, t_send: float) -> float | None:
        """Arrival time of a notification sent at t_send, or None if lost."""
        p = self.p
        self.bad = (self.rng.random() >= p.p_b2g) if self.bad else (self.rng.random() < p.p_g2b)
        self.sent += 1
        if self.rng.random() < (p.p_loss_bad if self.bad else p.p_loss_good):
            self.lost += 1
            return None
        ev = np.ceil((t_send + p.floor_s) / p.ci_s) * p.ci_s
        t = ev + self.rng.exponential(p.jitter_mean_s)
        t = max(t, self.last_arrival + 1e-5)
        self.last_arrival = t
        return float(t)
