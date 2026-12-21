"""Simulated headrest: driver + road + EEG + BLE links, closed loop with the alerts.

Two ways to consume it:
  * advance(dt)          -> BLE notifications (t_arrival, board, bytes) for the full
                            live path (decoder, clock sync) — used by `headrest sim`,
                            the dashboard and studies S3 / S9 / S12
  * advance_aligned(dt)  -> an AlignedBlock directly (perfect sync, no BLE), fast,
                            used by studies that test the signal chain only
Ground truth for the last block is in `self.truth`.
"""
from __future__ import annotations

import heapq

import numpy as np

from ..boards import Board, default_boards
from ..sync import AlignedBlock
from .driver import DriverModel, DriverParams
from .eeg import ContactProfile, HeadrestEEG, MotionProfile
from .transport import BoardLink, LinkParams
from .vehicle import RoadVibration


class SimulatedHeadrest:
    def __init__(self, n_boards: int = 3, gain: int = 8, scenario: str = "night_drive", road: str = "typical",
                 driver: DriverParams | None = None, seed: int = 0, imu: str = "same_packet",
                 contact: ContactProfile | None = None, motion: MotionProfile | None = None,
                 link: LinkParams | None = None, montage: str = "headrest", lift_rate_per_min: float = 0.3,
                 boards: list[Board] | None = None, fs: float = 250.0, driver_step_s: float = 0.02):
        self.fs = fs
        self.rng = np.random.default_rng(seed)
        self.boards = boards or default_boards(n_boards, gain=gain)
        self.driver_params = driver or DriverParams(seed=seed)
        self.driver = DriverModel(self.driver_params, scenario, fs, lift_rate_per_min, seed=seed + 1)
        self.road = RoadVibration(fs, road, seed=seed + 2)
        self.eeg = HeadrestEEG(self.boards, self.driver_params, fs, seed=seed + 3, contact=contact,
                               motion=motion, montage=montage)
        self.imu_mode = imu
        self.links = []
        for i, b in enumerate(self.boards):
            lp = LinkParams(**(link.__dict__ if link else {}))
            if link is None:
                lp.drift_ppm = float(self.rng.normal(0, 30))
                lp.t0 = float(self.rng.uniform(0, 0.004))
                lp.floor_s = float(self.rng.uniform(0.005, 0.008))
            lp.frame = "iron" if b.kind == "ironbci16" else ("A2" if imu == "same_packet" else "A0")
            self.links.append(BoardLink(lp, fs, seed=seed + 10 + i))
        self.t = 0.0
        self.M = 0  # master samples generated
        self._frac = 0.0
        self.queue: list = []  # heap of (t_arrival, seq, board, bytes)
        self._seq = 0
        self.driver_step = max(1, int(round(driver_step_s * fs)))
        self.partial_off = np.zeros(len(self.boards), bool)
        self.truth: dict = {}
        self.imu_noise = 0.01  # m/s^2 RMS (LSM6DS3 class)
        self.imu_rot = [np.eye(3) for _ in self.boards]

    # ---- controls -----------------------------------------------------------
    def set_road(self, road: str):
        self.road.set_road(road)

    def board_contact(self, board: int, on: bool):
        self.partial_off[board] = not on

    # ---- generation -----------------------------------------------------------
    def _block(self, dt: float):
        n_f = dt * self.fs + self._frac
        n = int(n_f)
        self._frac = n_f - n
        if n == 0:
            return None
        t = self.t + np.arange(n) / self.fs
        st = {k: np.zeros(n, bool) for k in ("eyes_closed", "microsleep", "clench", "blink", "head_on")}
        st["x"] = np.zeros(n)
        for i0 in range(0, n, self.driver_step):
            s = self.driver.step(float(t[i0]), self.driver_step / self.fs)
            sl = slice(i0, min(n, i0 + self.driver_step))
            st["x"][sl] = s.x
            for k in ("eyes_closed", "microsleep", "clench", "blink", "head_on"):
                st[k][sl] = getattr(s, k)
        st["board_off"] = np.repeat(self.partial_off[None, :], n, axis=0)
        accel = self.road.generate(n)
        raws, clean, art = self.eeg.generate(n, st, accel)
        imu = np.zeros((n, len(self.boards), 6))
        for b in range(len(self.boards)):
            imu[:, b, :3] = accel @ self.imu_rot[b].T + self.imu_noise * self.rng.standard_normal((n, 3))
        self.truth = {"t": t, "x": st["x"], "microsleep": st["microsleep"], "eyes_closed": st["eyes_closed"],
                      "head_on": st["head_on"], "clean": clean, "artifact": art, "accel": accel,
                      "clench": st["clench"], "blink": st["blink"]}
        t0 = self.t
        self.t += n / self.fs
        self.M += n
        return t0, n, raws, imu, clean, art

    def advance(self, dt: float):
        """Advance by dt; returns notifications that have ARRIVED by the new time."""
        blk = self._block(dt)
        if blk is not None:
            t0, n, raws, imu, _, _ = blk
            for b, link in enumerate(self.links):
                for t_send, data in link.take(t0, raws[b], imu[:, b] if self.imu_mode == "same_packet" else None):
                    ta = link.deliver(t_send)
                    if ta is not None:
                        heapq.heappush(self.queue, (ta, self._seq, b, data))
                        self._seq += 1
        out = []
        while self.queue and self.queue[0][0] <= self.t:
            ta, _, b, data = heapq.heappop(self.queue)
            out.append((ta, b, data))
        return out

    def advance_aligned(self, dt: float) -> AlignedBlock | None:
        blk = self._block(dt)
        if blk is None:
            return None
        t0, n, raws, imu, _, _ = blk
        eeg = np.hstack([r.astype(float) * bd.uv_per_count for r, bd in zip(raws, self.boards)])
        imu_out = imu if self.imu_mode == "same_packet" else np.full_like(imu, np.nan)
        return AlignedBlock(t=t0 + np.arange(n) / self.fs, eeg=eeg, valid=np.ones_like(eeg, bool),
                            imu=imu_out, board_ok=np.ones((n, len(self.boards)), bool),
                            interpolated=np.zeros((n, len(self.boards)), bool))
