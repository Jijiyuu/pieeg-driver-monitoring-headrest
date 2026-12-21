"""HeadrestMonitor: the real-time processing chain, one call per aligned block.

    AlignedBlock (µV, NaN = missing)                         every BLE batch
      -> FilterBank      HPF 1 Hz | notch 50 | LPF 30  + EMG band + 50 Hz probe
      -> MotionCanceller RLS, accelerometer reference (3 axes, mean of boards)
      -> ring buffers (12 s)
    every hop (0.2 s = 50 samples):
      -> QualityMonitor  per-pin contact / usability, selection, head-present gate
      -> FeatureExtractor  2 s window (state) + 1 s window (microsleep)
      -> FitToDriveCheck   at start-up: self-test, contact, baseline, liveness, decision
      -> StateEstimator    drowsiness p, microsleep, attention, fatigue trend, confidence
      -> Fusion            + camera rPPG (and eyelid / vehicle hooks)
      -> AlertController   level 0..3, hysteresis, dwell, ADAS flags
      -> DecisionFrame     (dashboard, CAN, log)

Decision latency budget (study S9): sync jitter buffer 0.25 s + hop quantisation
<= 0.2 s + compute (~5-20 ms per hop on a laptop). The 2 s analysis window adds
group delay to the *feature* (about 1 s for a step), which is part of the
detection delay measured end-to-end in S9, not of the processing latency.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .alerts import LEVEL_NAMES, AlertController
from .boards import Board
from .can_output import FTD_CODES, SRC_EEG, DriverStateMsg
from .config import Config
from .features import FeatureExtractor, FeatureFrame
from .filters import FilterBank
from .fit_to_drive import FitToDriveCheck
from .fusion.fuse import Fusion, SourceEvidence
from .identity import ProfileStore
from .motion import MotionCanceller
from .quality import STATE_NAMES, QualityMonitor, QualityReport
from .state import Baseline, BaselineRecorder, StateEstimate, StateEstimator
from .sync import AlignedBlock


@dataclass
class DecisionFrame:
    t: float
    mode: str                 # FIT_CHECK | BASELINE | MONITOR
    phase: str
    prompt: str
    state: str
    drowsiness: float
    di_ratio: float
    confidence: float
    attention: float
    fatigue: float
    fatigue_slope: float
    minutes_to_threshold: float | None
    microsleep: bool
    microsleep_count: int
    level: int
    level_name: str
    alert_reason: str
    adas_flags: int
    fit_to_drive: str
    fit_reasons: list
    identity: str
    head_present: bool
    n_selected: int
    sources: int
    fused_p: float
    fused_conf: float
    proc_ms: float
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        for k, v in list(d.items()):
            if isinstance(v, float) and not np.isfinite(v):
                d[k] = None
        return d


class Ring:
    """Fixed-size ring buffer of (n, C) rows with absolute sample counting."""

    def __init__(self, n: int, c: int, fill=np.nan, dtype=float):
        self.buf = np.full((n, c), fill, dtype)
        self.n = n
        self.count = 0

    def push(self, x: np.ndarray):
        k = len(x)
        if k >= self.n:
            self.buf[:] = x[-self.n:]
        else:
            self.buf = np.roll(self.buf, -k, axis=0)
            self.buf[-k:] = x
        self.count += k

    def last(self, k: int) -> np.ndarray:
        return self.buf[-k:]


class HeadrestMonitor:
    def __init__(self, cfg: Config, boards: list[Board], store: ProfileStore | None = None,
                 driver_name: str | None = None, fit_check: bool = True, liveness: bool = True,
                 seed: int | None = None, sync_stats=None, on_challenge=None, on_alert=None):
        self.cfg = cfg
        self.boards = boards
        self.fs = cfg.fs
        self.C = sum(b.n_ch for b in boards)
        self.B = len(boards)
        self.hop = int(round(cfg.features.hop_s * self.fs))
        self.win = int(round(cfg.features.window_s * self.fs))
        self.win_short = int(round(cfg.state.ms_window_s * self.fs))
        self.fb = FilterBank(cfg.filters, self.C)
        self.motion = MotionCanceller(self.C, 3, cfg.motion, cfg.filters)
        fs_uv = [8388607 * b.uv_per_count for b in boards]
        self.qm = QualityMonitor(cfg.quality, [b.n_ch for b in boards], fs_uv, hop_s=cfg.features.hop_s)
        self.fx = FeatureExtractor(cfg.features, self.fs)
        self.est = StateEstimator(cfg.state, cfg.features.hop_s)
        self.alerts = AlertController(cfg.alerts)
        self.fusion = Fusion()
        self.store = store
        self.driver_name = driver_name
        self.ftd = FitToDriveCheck(store, driver_name, baseline_s=cfg.state.baseline_s, liveness=liveness,
                                   seed=seed) if fit_check else None
        self.base = Baseline()
        self.base_short = Baseline()
        self.base_rec: BaselineRecorder | None = None if fit_check else BaselineRecorder()
        self.base_rec_short = BaselineRecorder()
        self.sync_stats = sync_stats
        self.on_challenge = on_challenge
        self.on_alert = on_alert
        R = int(12 * self.fs)
        self.r_eeg = Ring(R, self.C)   # after motion cancellation: features
        self.r_pre = Ring(R, self.C)   # before: contact quality (a property of the electrode)
        self.r_emg = Ring(R, self.C)
        self.r_line = Ring(R, self.C)
        self.r_raw = Ring(R, self.C)
        self.r_valid = Ring(R, self.C, False, bool)
        self.r_t = Ring(R, 1)
        self.r_acc = Ring(R, 3)
        self.since_hop = 0
        self.q: QualityReport | None = None
        self.ff: FeatureFrame | None = None
        self.last_est: StateEstimate | None = None
        self.last: DecisionFrame | None = None
        self.frames: list[DecisionFrame] = []
        self.keep_frames = 20000
        self._prev_ms = False
        self._last_challenge = None
        self.rppg_est = None
        self.camera_present = False
        self.counts = {"blocks": 0, "samples": 0}
        self.t_monitor: float | None = None
        self.t_unsettled: float | None = None
        from collections import deque
        self.nsel_hist = deque(maxlen=max(1, int(round(1.0 / cfg.features.hop_s))))
        self.warmup_s = 5.0

    # ------------------------------------------------------------------ inputs
    def set_camera(self, rppg_est, camera_present: bool = True):
        self.rppg_est = rppg_est
        self.camera_present = camera_present

    def _default_stats(self) -> list[dict]:
        v = self.r_valid.last(min(self.r_valid.count, self.r_valid.n))
        out = []
        c0 = 0
        for i, b in enumerate(self.boards):
            frac = float(v[:, c0:c0 + b.n_ch].any(axis=1).mean()) if len(v) else 0.0
            out.append({"board": b.board_id, "position": b.position, "received": int(frac * len(v)),
                        "lost": int((1 - frac) * len(v)), "dup": 0, "loss_pct": 100 * (1 - frac),
                        "drift_ppm": 0.0, "bad_bytes": 0})
            c0 += b.n_ch
        return out

    # ------------------------------------------------------------------ main
    def process_block(self, blk: AlignedBlock) -> list[DecisionFrame]:
        out = []
        n = blk.n
        if n == 0:
            return out
        # split long blocks at hop boundaries so decisions are made every hop
        start = 0
        while start < n:
            take = min(n - start, self.hop - self.since_hop)
            sl = slice(start, start + take)
            self._ingest(blk.t[sl], blk.eeg[sl], blk.valid[sl], blk.imu[sl])
            self.since_hop += take
            start += take
            if self.since_hop >= self.hop:
                self.since_hop = 0
                if self.r_t.count >= self.win:
                    f = self._decide()
                    if f is not None:
                        out.append(f)
        self.counts["blocks"] += 1
        self.counts["samples"] += n
        return out

    def _ingest(self, t, x, valid, imu):
        eeg, emg, line, _ = self.fb.process(x)
        acc = np.nanmean(imu[:, :, :3], axis=1) if imu is not None and np.isfinite(imu[:, :, :3]).any() else None
        if acc is not None:
            acc = np.where(np.isfinite(acc), acc, 0.0)
        adapt = self.q.contact > 0.4 if self.q is not None else None
        clean = self.motion.process(eeg, acc, adapt) if acc is not None else eeg
        self.r_pre.push(eeg)
        self.r_eeg.push(clean)
        self.r_emg.push(emg)
        self.r_line.push(line)
        self.r_raw.push(np.nan_to_num(x))
        self.r_valid.push(valid)
        self.r_t.push(np.asarray(t, float)[:, None])
        self.r_acc.push(acc if acc is not None else np.full((len(t), 3), np.nan))

    def _decide(self) -> DecisionFrame | None:
        t0c = time.perf_counter()
        t = float(self.r_t.buf[-1, 0])
        W = self.win
        eeg_w = self.r_eeg.last(W)
        with np.errstate(invalid="ignore"):
            clean_rms = np.sqrt(np.nanmean(eeg_w[-int(self.fs):] ** 2, axis=0))
        q = self.qm.update(self.r_pre.last(W), self.r_line.last(W), self.r_emg.last(W), self.r_raw.last(W),
                           self.r_valid.last(W), self.motion.last_artifact_rms, clean_rms)
        self.q = q
        enough = q.n_selected >= self.cfg.quality.min_channels
        fw = q.usability * q.motion_weight
        ff = self.fx.compute(t, eeg_w, fw, q.selected) if enough else None
        ffs = self.fx.compute(t, eeg_w[-self.win_short:], fw, q.selected) if enough else None
        self.ff = ff
        usab = float(np.median(q.usability[q.selected])) if q.n_selected else 0.0

        mode, phase, prompt = "MONITOR", "MONITOR", ""
        # ---- start-up fit-to-drive check
        if self.ftd is not None and self.ftd.phase != "DONE":
            mode = "FIT_CHECK"
            stats = self.sync_stats() if self.sync_stats else self._default_stats()
            cols = np.flatnonzero(q.selected & np.all(np.isfinite(self.r_eeg.buf[-int(6 * self.fs):]), axis=0))
            win_eeg = self.r_eeg.buf[:, cols] if len(cols) else None
            win_emg = self.r_emg.buf[:, cols] if len(cols) else None
            n_have = min(self.r_t.count, self.r_t.n)
            t_first = float(self.r_t.buf[-n_have, 0])
            if win_eeg is not None:
                win_eeg, win_emg = win_eeg[-n_have:], win_emg[-n_have:]
                # NaN inside the long window (old gaps) -> zero, harmless for the statistics
                win_eeg = np.nan_to_num(win_eeg)
                win_emg = np.nan_to_num(win_emg)
            phase = self.ftd.step(t, q, ff, stats, win_eeg, win_emg, self.fs, t_first, ffs)
            ch = self.ftd.challenge
            if ch is not None and ch is not self._last_challenge and self.ftd.phase == "LIVENESS":
                self._last_challenge = ch
                if self.on_challenge:
                    self.on_challenge(ch)
            prompt = self.ftd.prompt()
            if self.ftd.phase == "DONE":
                b = self.ftd.result.baseline
                if b is not None and b.ready:
                    self.base = b
                    self.base_short = self.ftd.result.baseline_short or Baseline()
                else:
                    self.base_rec = BaselineRecorder()
                    self.base_rec_short = BaselineRecorder()
        # ---- baseline outside the fit check (no fit check, or it could not record one)
        elif self.base_rec is not None:
            mode, phase, prompt = "BASELINE", "BASELINE", "Learning your baseline: drive normally"
            if ff is not None and q.head_present:
                self.base_rec.add(ff)
                if ffs is not None:
                    self.base_rec_short.add(ffs)
            if len(self.base_rec.frames) * self.cfg.features.hop_s >= self.cfg.state.baseline_s:
                hist = None
                if self.store is not None and self.driver_name:
                    p = self.store.load(self.driver_name)
                    hist = p.history_baseline() if p else None
                self.base = self.base_rec.finish(hist)
                self.base_short = self.base_rec_short.finish(None)
                self.base_rec = None

        # ---- settling guard: after re-contact the windows still hold the electrode transient
        # (head off, too few pins, or >= 3 pins re-selected within the last second: their
        # windows still contain the re-contact step)
        self.nsel_hist.append(q.n_selected)
        rose = q.n_selected - min(self.nsel_hist) >= 3
        if (not q.head_present) or q.n_selected < self.cfg.quality.min_channels or rose:
            self.t_unsettled = t
        s0, s1 = self.cfg.state.settle_s
        settled = float(np.clip((t - self.t_unsettled - s0) / max(s1 - s0, 1e-3), 0.0, 1.0)) \
            if self.t_unsettled is not None else 1.0

        # ---- monitoring
        if mode == "MONITOR":
            est = self.est.update(ff, ffs, self.base, q.head_present, usab, q.n_selected, t, self.base_short,
                                  settled)
        else:
            est = StateEstimate(t, "BASELINE", 0.0, float("nan"), float("nan"), False, 0, 0.5, 0.0, 0.0, None,
                                0.0, {}, {})
        self.last_est = est
        eeg_ev = SourceEvidence(est.drowsiness, est.confidence) if (mode == "MONITOR" and est.confidence > 0) else None
        rppg_ev = self.fusion.rppg_evidence(self.rppg_est) if self.rppg_est is not None else None
        fused = self.fusion.update(t, eeg_ev, rppg_ev, camera_present=self.camera_present)
        ms_onset = est.microsleep and not self._prev_ms
        self._prev_ms = est.microsleep
        if mode == "MONITOR" and self.t_monitor is None:
            self.t_monitor = t
        warmup = mode == "MONITOR" and (t - self.t_monitor) < self.warmup_s
        if mode == "MONITOR":
            observable = q.head_present or fused.observable
            # warm-up after the fit check: the last cued response (eyes closed, clench) must not
            # be read as drowsiness -> controller held for warmup_s
            a = self.alerts.update(t, fused.p, 0.0 if warmup else fused.conf, observable,
                                   ms_onset and not warmup, est.microsleep and not warmup)
            if a.changed and self.on_alert:
                self.on_alert(a)
            level, reason, flags = a.level, a.reason, a.adas_flags
            if not q.head_present:
                flags |= 4
        else:
            level, reason, flags = 0, "", 0
        ftd = self.ftd.result if self.ftd is not None else None
        proc_ms = (time.perf_counter() - t0c) * 1000
        f = DecisionFrame(
            t=t, mode=mode, phase=phase, prompt=prompt, state=est.label, drowsiness=est.drowsiness,
            di_ratio=est.di_ratio, confidence=est.confidence, attention=est.attention, fatigue=est.fatigue,
            fatigue_slope=est.fatigue_slope_per_10min, minutes_to_threshold=est.minutes_to_threshold,
            microsleep=est.microsleep, microsleep_count=est.microsleep_events, level=level,
            level_name=LEVEL_NAMES[level], alert_reason=reason, adas_flags=flags,
            fit_to_drive=ftd.decision if ftd and self.ftd.phase == "DONE" else ("RUNNING" if ftd else "UNKNOWN"),
            fit_reasons=list(ftd.reasons) if ftd else [], identity=ftd.identity if ftd else "unknown",
            head_present=q.head_present, n_selected=q.n_selected,
            sources=fused.sources | (SRC_EEG if eeg_ev is not None else 0), fused_p=fused.p, fused_conf=fused.conf,
            proc_ms=proc_ms,
            extra={"features": est.features, "conf_parts": est.conf_parts, "usability": usab})
        self.last = f
        self.frames.append(f)
        if len(self.frames) > self.keep_frames:
            del self.frames[: self.keep_frames // 2]
        return f

    # ------------------------------------------------------------------ outputs
    def can_message(self) -> DriverStateMsg:
        f = self.last
        if f is None:
            return DriverStateMsg("BASELINE", 0, 0, "UNKNOWN", False, None, None, None, 0, 0, 0, 0)
        state = f.state if f.mode == "MONITOR" else "BASELINE"
        valid = f.mode == "MONITOR" and f.head_present and f.confidence >= self.cfg.alerts.conf_min
        idm = {"match": 1, "mismatch": 2}.get(f.identity, 0)
        ftd = f.fit_to_drive if f.fit_to_drive in FTD_CODES else "UNKNOWN"
        return DriverStateMsg(state, f.level, f.adas_flags, ftd, valid,
                              f.fused_p if f.mode == "MONITOR" else None,
                              f.fused_conf if f.mode == "MONITOR" else None,
                              f.attention if valid else None, f.sources, idm,
                              0, f.microsleep_count)

    def engineer_snapshot(self, seconds: float = 4.0, decimate: int = 2) -> dict:
        """Raw / cleaned traces, spectrum and the contact map for the engineer view."""
        k = int(seconds * self.fs)
        q = self.q
        ff = self.ff
        labels = [lab for b in self.boards for lab in b.channel_labels()]
        pos = np.vstack([b.pin_positions_headrest() for b in self.boards])
        snap = {
            "t_end": float(self.r_t.buf[-1, 0]) if self.r_t.count else 0.0,
            "fs": self.fs / decimate,
            "labels": labels,
            "pos": pos.round(2).tolist(),
            "clean": _tolist(self.r_eeg.last(k)[::decimate].T),
            "raw_hp": None,
            "acc": _tolist(self.r_acc.last(k)[::decimate].T),
        }
        if q is not None:
            snap.update({
                "contact": q.contact.round(3).tolist(), "usability": q.usability.round(3).tolist(),
                "state": [STATE_NAMES[int(s)] for s in q.state], "selected": q.selected.tolist(),
                "board_contact": q.board_contact.round(3).tolist(), "head_present": q.head_present,
                "rms": np.round(q.detail["rms"], 2).tolist(), "line": np.round(q.detail["line"], 2).tolist(),
                "emg": np.round(q.detail["emg"], 2).tolist(),
                "motion_rms": np.round(self.motion.last_artifact_rms, 2).tolist(),
            })
        if ff is not None:
            m = ff.spectrum_f <= 40
            snap["spectrum"] = {"f": ff.spectrum_f[m].round(2).tolist(), "logp": ff.spectrum_med[m].round(3).tolist()}
            snap["features"] = {"theta": ff.theta, "alpha": ff.alpha, "beta": ff.beta, "log_di": ff.log_di,
                                "iaf": ff.iaf, "n_pins": ff.n_pins}
        snap["baseline"] = self.base.to_dict() if self.base.ready else None
        return snap


def _tolist(a: np.ndarray):
    a = np.round(a.astype(float), 2)
    return [[None if not np.isfinite(v) else float(v) for v in row] for row in a]
