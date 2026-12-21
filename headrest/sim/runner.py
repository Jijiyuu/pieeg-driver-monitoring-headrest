"""Closed-loop simulation runner: simulated car + driver  <->  HeadrestMonitor.

    driver model --EEG/IMU--> [BLE links -> decoder -> sync]  (path="ble")
                              [direct aligned blocks]         (path="aligned")
                 --> HeadrestMonitor --> alert level --> driver arousal (feedback)
                                      --> verification cues --> driver responses
    camera model --RGB--> rPPG tracker --> fusion (optional)

Everything here is SIMULATED. The runner is used by `headrest sim`, by the
dashboard's simulation mode and by the studies.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import Config
from ..identity import ProfileStore
from ..pipeline import DecisionFrame, HeadrestMonitor
from ..protocol import decode_ironbci, decode_octopus
from ..sync import Synchronizer
from .camera import SimCamera
from .scenario import SimulatedHeadrest


@dataclass
class RunLog:
    frames: list = field(default_factory=list)          # DecisionFrame
    truth_t: list = field(default_factory=list)
    truth_x: list = field(default_factory=list)
    truth_ms: list = field(default_factory=list)
    truth_head: list = field(default_factory=list)
    alerts: list = field(default_factory=list)          # (t, level, reason)
    events: list = field(default_factory=list)
    can: list = field(default_factory=list)

    def arrays(self) -> dict:
        f = self.frames
        return {
            "t": np.array([x.t for x in f]),
            "p": np.array([x.drowsiness for x in f]),
            "fused": np.array([x.fused_p for x in f]),
            "conf": np.array([x.fused_conf for x in f]),
            "level": np.array([x.level for x in f]),
            "ms": np.array([x.microsleep for x in f]),
            "head": np.array([x.head_present for x in f]),
            "mode": np.array([x.mode for x in f]),
            "state": np.array([x.state for x in f]),
            "truth_t": np.array(self.truth_t), "truth_x": np.array(self.truth_x),
            "truth_ms": np.array(self.truth_ms), "truth_head": np.array(self.truth_head),
        }


class SimRunner:
    def __init__(self, cfg: Config | None = None, scenario: str = "night_drive", road: str = "typical",
                 n_boards: int = 3, seed: int = 0, path: str = "aligned", closed_loop: bool = True,
                 fit_check: bool = True, liveness: bool = True, camera: bool = False,
                 store: ProfileStore | None = None, driver_name: str | None = None, sim_kwargs: dict | None = None):
        self.cfg = cfg or Config()
        self.sim = SimulatedHeadrest(n_boards=n_boards, gain=self.cfg.gain, scenario=scenario, road=road,
                                     seed=seed, **(sim_kwargs or {}))
        self.path = path
        self.closed_loop = closed_loop
        self.sync = Synchronizer(self.sim.boards, self.sim.fs) if path == "ble" else None
        self.mon = HeadrestMonitor(self.cfg, self.sim.boards, store=store, driver_name=driver_name,
                                   fit_check=fit_check, liveness=liveness, seed=seed,
                                   sync_stats=self.sync.stats if self.sync else None,
                                   on_challenge=self._on_challenge, on_alert=self._on_alert)
        self.camera = SimCamera(seed=seed + 50) if camera else None
        self.rppg = None
        if camera:
            from ..fusion.rppg import RPPGTracker
            self.rppg = RPPGTracker()
        self.log = RunLog()
        self.last_block = None
        self.on_notification = None   # (t_arrival, board, bytes) -> None, e.g. a Recorder
        self._cam_acc = 0.0
        self.t = 0.0

    def _on_challenge(self, ch):
        self.sim.driver.cue(ch.t_cue, ch.kind, 3.0)
        self.log.events.append((ch.t_cue, f"cue {ch.kind}"))

    def _on_alert(self, a):
        self.log.alerts.append((a.t, a.level, a.reason))
        if self.closed_loop:
            self.sim.driver.alert(a.t, a.level)

    def step(self, dt: float = 0.1) -> list[DecisionFrame]:
        sim = self.sim
        if self.path == "ble":
            frames = []
            for ta, b, data in sim.advance(dt):
                if self.on_notification is not None:
                    self.on_notification(ta, b, data)
                bd = sim.boards[b]
                dec = decode_ironbci(data) if bd.kind == "ironbci16" else decode_octopus(data)
                self.sync.push(b, dec, ta)
            blk = self.sync.pull(sim.t)
        else:
            blk = sim.advance_aligned(dt)
        tr = sim.truth
        if tr:
            self.log.truth_t.append(float(tr["t"][-1]))
            self.log.truth_x.append(float(tr["x"][-1]))
            self.log.truth_ms.append(bool(tr["microsleep"].any()))
            self.log.truth_head.append(bool(tr["head_on"].mean() > 0.5))
        if self.camera is not None and tr:
            self._cam_acc += dt
            if self._cam_acc >= 1.0:
                head_on = bool(tr["head_on"][-1])
                tc, rgb, _ = self.camera.generate(self._cam_acc, float(tr["x"][-1]), head_on)
                self.rppg.push(tc, rgb)
                self.mon.set_camera(self.rppg.estimate(), camera_present=True)
                self._cam_acc = 0.0
        self.last_block = blk
        out = self.mon.process_block(blk) if blk is not None else []
        self.log.frames.extend(out)
        self.t = sim.t
        return out

    def run(self, duration_s: float, dt: float = 0.1, progress=None) -> RunLog:
        n = int(round(duration_s / dt))
        for k in range(n):
            self.step(dt)
            if progress and k % int(10 / dt) == 0:
                progress(self)
        self.log.events.extend(self.sim.driver.st.events)
        return self.log
