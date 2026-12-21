"""Multi-board time synchronisation.

Each board samples on its own crystal (nominal 250 SPS, tens of ppm apart) and
its samples reach the host over BLE with a positive, variable delay. Per board
we estimate a clock model

    t_board(idx) = o + idx * P * (1 + d)

from (sample index, host arrival time) pairs. BLE delay is >= a floor, so the
*lower envelope* of arrival times is the clean observation: we take the minimum
of (t_arrival - idx P) in 1-s blocks and fit a line through the block minima
(least squares over the last `fit_blocks` blocks). The slope is the drift d, the
intercept the offset o (which includes the constant floor latency).

Aligned output is produced on a master timeline T(k) = T0 + k/fs, delayed by
`latency_s` to absorb jitter. Board sample idx_b(k) = round((T(k) - o_b)/P_b):
drift appears as rare integer sample slips (one every ~80 s at 50 ppm), so the
EEG waveform is never interpolated except across short packet-loss gaps.

Residual inter-board error is the difference of the BLE floor latencies. When
boards carry IMUs, `refine_with_reference` measures it by cross-correlating
the common headrest vibration and removes it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .boards import Board
from .protocol import Decoded


@dataclass
class AlignedBlock:
    t: np.ndarray            # (n,) master time
    eeg: np.ndarray          # (n, C) µV, NaN where missing
    valid: np.ndarray        # (n, C) bool
    imu: np.ndarray          # (n, B, 6) NaN where absent
    board_ok: np.ndarray     # (n, B) bool: board delivering
    interpolated: np.ndarray  # (n, B) bool: sample filled across a short gap

    @property
    def n(self) -> int:
        return len(self.t)


class BoardStream:
    def __init__(self, board: Board, fs: float = 250.0, capacity_s: float = 30.0,
                 block: int = 250, fit_blocks: int = 120):
        self.board = board
        self.fs = fs
        self.P = 1.0 / fs
        self.cap = int(capacity_s * fs)
        self.ring_idx = np.full(self.cap, -1, np.int64)
        self.ring_raw = np.zeros((self.cap, board.n_ch), np.float32)
        self.ring_imu = np.full((self.cap, 6), np.nan, np.float32)
        self.last_counter: int | None = None
        self.last_idx = -1
        self.block = block
        self.fit_blocks = fit_blocks
        self._blk_min: dict[int, tuple[int, float]] = {}
        self._fit_block = -1
        self.o: float | None = None
        self.d: float = 0.0
        self.extra_offset = 0.0  # from cross-correlation refinement (s)
        self.last_arrival = -np.inf
        self.n_received = 0
        self.n_lost = 0
        self.n_dup = 0
        self.bad_bytes = 0

    # ---- ingest ------------------------------------------------------------
    def push(self, dec: Decoded, t_arrival: float) -> None:
        n = len(dec.raw)
        if n == 0:
            self.bad_bytes += dec.bad_bytes
            return
        self.bad_bytes += dec.bad_bytes
        idxs = np.empty(n, np.int64)
        for j in range(n):
            c = int(dec.counter[j])
            if c < 0:  # no counter (IronBCI): count samples, detect gaps by time
                idx = self.last_idx + 1
                if self.o is not None and j == n - 1:
                    pred = int(round((t_arrival - self.o) / self._period()))
                    if pred - idx > 0.1 * self.fs:  # >100 ms of silence: samples were lost
                        gap = pred - idx
                        self.n_lost += gap
                        idx += gap
                        idxs[: j] += gap
            elif self.last_counter is None:
                idx = c if self.last_idx < 0 else self.last_idx + 1
            else:
                diff = (c - self.last_counter) & 0xFF
                if diff == 0:
                    self.n_dup += 1
                    idxs[j] = -1
                    continue
                idx = self.last_idx + diff
                # counter alias after a long outage (> 255 samples): use the clock
                if self.o is not None and j == n - 1:
                    pred = (t_arrival - self.o) / self._period()
                    k = int(round((pred - idx) / 256.0))
                    if k > 0:
                        idx += 256 * k
                self.n_lost += max(0, idx - self.last_idx - 1)
            if c >= 0:
                self.last_counter = c
            idxs[j] = idx
            self.last_idx = idx
        keep = idxs >= 0
        idxs, raw = idxs[keep], dec.raw[keep]
        imu = dec.imu[keep] if dec.imu is not None else None
        slots = idxs % self.cap
        self.ring_idx[slots] = idxs
        self.ring_raw[slots] = raw.astype(np.float32) * self.board.uv_per_count
        self.ring_imu[slots] = imu if imu is not None else np.nan
        self.n_received += len(idxs)
        self.last_arrival = t_arrival
        if len(idxs):
            self._observe(int(idxs[-1]), t_arrival)

    def _period(self) -> float:
        return self.P * (1.0 + self.d)

    def _observe(self, idx: int, t: float) -> None:
        r = t - idx * self.P
        b = idx // self.block
        if b not in self._blk_min or r < self._blk_min[b][1]:
            self._blk_min[b] = (idx, r)
        if self.o is None:
            self.o = r
            return
        if len(self._blk_min) <= 2:
            self.o = min(self.o, r)
        # refit when a block completes
        if b == self._fit_block:
            return
        self._fit_block = b
        done = [k for k in self._blk_min if k < b]
        if len(done) >= 2:
            ks = sorted(done)[-self.fit_blocks:]
            x = np.array([self._blk_min[k][0] for k in ks], float)
            rs = np.array([self._blk_min[k][1] for k in ks])
            if len(ks) >= 4:
                A = np.c_[np.ones_like(x), x]
                coef, *_ = np.linalg.lstsq(A, rs, rcond=None)
                # r(idx) = o + idx*P*d  ->  slope = P*d
                self.o, self.d = float(coef[0]), float(coef[1] / self.P)
            else:
                self.o = float(rs.min())
            for k in [k for k in self._blk_min if k < b - self.fit_blocks - 2]:
                del self._blk_min[k]

    # ---- lookup ------------------------------------------------------------
    def index_at(self, t: np.ndarray) -> np.ndarray:
        return np.round((t - self.o - self.extra_offset) / self._period()).astype(np.int64)

    def lookup(self, idx: np.ndarray, max_interp: int = 4):
        slots = idx % self.cap
        ok = self.ring_idx[slots] == idx
        eeg = self.ring_raw[slots].astype(float)
        imu = self.ring_imu[slots].astype(float)
        eeg[~ok] = np.nan
        imu[~ok] = np.nan
        interp = np.zeros(len(idx), bool)
        for j in np.flatnonzero(~ok):
            i0 = idx[j]
            lo = next((i0 - g for g in range(1, max_interp + 1) if self.ring_idx[(i0 - g) % self.cap] == i0 - g), None)
            hi = next((i0 + g for g in range(1, max_interp + 1) if self.ring_idx[(i0 + g) % self.cap] == i0 + g), None)
            if lo is not None and hi is not None:
                w = (i0 - lo) / (hi - lo)
                eeg[j] = (1 - w) * self.ring_raw[lo % self.cap] + w * self.ring_raw[hi % self.cap]
                imu[j] = (1 - w) * self.ring_imu[lo % self.cap] + w * self.ring_imu[hi % self.cap]
                ok[j] = True
                interp[j] = True
        return eeg, imu, ok, interp


class Synchronizer:
    def __init__(self, boards: list[Board], fs: float = 250.0, latency_s: float = 0.25,
                 timeout_s: float = 1.0, max_interp: int = 4):
        self.boards = boards
        self.fs = fs
        self.streams = [BoardStream(b, fs) for b in boards]
        self.latency_s = latency_s
        self.timeout_s = timeout_s
        self.max_interp = max_interp
        self.T0: float | None = None
        self.next_k = 0
        self.n_ch = sum(b.n_ch for b in boards)

    def push(self, board_index: int, dec: Decoded, t_arrival: float) -> None:
        self.streams[board_index].push(dec, t_arrival)

    def ready(self) -> bool:
        return all(s.o is not None for s in self.streams)

    def pull(self, t_now: float) -> AlignedBlock | None:
        if not self.ready():
            return None
        if self.T0 is None:
            self.T0 = max(s.o + max(s.last_idx - 2 * self.max_interp, 0) * s.P for s in self.streams)
        t_end = t_now - self.latency_s
        k_end = int(np.floor((t_end - self.T0) * self.fs))
        if k_end < self.next_k:
            return None
        k = np.arange(self.next_k, k_end + 1)
        self.next_k = k_end + 1
        t = self.T0 + k / self.fs
        B = len(self.streams)
        eeg = np.full((len(k), self.n_ch), np.nan)
        valid = np.zeros((len(k), self.n_ch), bool)
        imu = np.full((len(k), B, 6), np.nan)
        board_ok = np.zeros((len(k), B), bool)
        interp = np.zeros((len(k), B), bool)
        c0 = 0
        for b, s in enumerate(self.streams):
            nc = s.board.n_ch
            alive = (t_now - s.last_arrival) < self.timeout_s
            idx = s.index_at(t)
            e, m, ok, it = s.lookup(idx, self.max_interp)
            ok &= alive
            eeg[:, c0:c0 + nc] = np.where(ok[:, None], e, np.nan)
            valid[:, c0:c0 + nc] = ok[:, None]
            imu[:, b] = m
            board_ok[:, b] = ok
            interp[:, b] = it
            c0 += nc
        return AlignedBlock(t, eeg, valid, imu, board_ok, interp)

    def refine_with_reference(self, ref: np.ndarray, max_lag: int = 8) -> list[int]:
        """ref: (n, B) a common physical signal seen by every board (e.g. IMU z).

        Returns the lag (samples) of each board relative to board 0 and applies
        it as an offset correction. Positive lag = board is late.
        """
        lags = [0]
        r0 = ref[:, 0] - np.nanmean(ref[:, 0])
        for b in range(1, ref.shape[1]):
            rb = ref[:, b] - np.nanmean(ref[:, b])
            ok = np.isfinite(r0) & np.isfinite(rb)
            best, best_c = 0, -np.inf
            for L in range(-max_lag, max_lag + 1):
                a = r0[max(0, -L): len(r0) - max(0, L)]
                c = rb[max(0, L): len(rb) - max(0, -L)]
                o = ok[max(0, -L): len(ok) - max(0, L)] & ok[max(0, L): len(ok) - max(0, -L)]
                if o.sum() < 50:
                    continue
                cc = np.dot(a[o], c[o]) / (np.linalg.norm(a[o]) * np.linalg.norm(c[o]) + 1e-12)
                if cc > best_c:
                    best, best_c = L, cc
            lags.append(best)
            self.streams[b].extra_offset += -best / self.fs
        return lags

    def stats(self) -> list[dict]:
        out = []
        for s in self.streams:
            tot = s.n_received + s.n_lost
            out.append({
                "board": s.board.board_id, "position": s.board.position,
                "received": s.n_received, "lost": s.n_lost, "dup": s.n_dup,
                "loss_pct": 100.0 * s.n_lost / tot if tot else 0.0,
                # board clock frequency error (+ = runs fast); the model's d is the period error (= -f)
                "drift_ppm": -s.d * 1e6, "bad_bytes": s.bad_bytes,
            })
        return out
