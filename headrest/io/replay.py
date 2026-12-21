"""Replay: recorded sessions (bit-exact live path) and public datasets.

* `StreamReplay(dir)` yields the recorded BLE notifications in arrival order, so
  decoding, clock synchronisation and every later stage run exactly as they did live.
* `load_table(path)` imports a PiEEG / Octopus table (the xlsx files of the
  Octopus_16 repository, or CSV with columns CH1..CH16 in raw counts or µV)
  and returns AlignedBlocks for the processing chain.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..boards import Board
from ..protocol import decode_ironbci, decode_octopus, uv_per_count_ads131
from ..sync import AlignedBlock, Synchronizer
from .recorder import REC_HDR


def boards_from_meta(meta: dict) -> list[Board]:
    return [Board(board_id=b["board_id"], kind=b["kind"], position=b["position"], gain=b["gain"], n_ch=b["n_ch"])
            for b in meta["boards"]]


class StreamReplay:
    def __init__(self, path: str | Path):
        self.dir = Path(path)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.boards = boards_from_meta(self.meta)

    def notifications(self):
        with open(self.dir / "stream.bin", "rb") as f:
            while True:
                hdr = f.read(REC_HDR.size)
                if len(hdr) < REC_HDR.size:
                    return
                t, b, n = REC_HDR.unpack(hdr)
                data = f.read(n)
                if len(data) < n:
                    return
                yield t, b, data

    def blocks(self, block_s: float = 0.1):
        """Decode + synchronise; yields (t_now, AlignedBlock)."""
        sync = Synchronizer(self.boards)
        t_next = None
        for t, b, data in self.notifications():
            bd = self.boards[b]
            dec = decode_ironbci(data) if bd.kind == "ironbci16" else decode_octopus(data)
            sync.push(b, dec, t)
            if t_next is None:
                t_next = t + block_s
            if t >= t_next:
                blk = sync.pull(t)
                t_next = t + block_s
                if blk is not None and blk.n:
                    yield t, blk
        self.sync = sync

    def decisions(self) -> list[dict]:
        p = self.dir / "decisions.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def load_table(path: str | Path, gain: int = 4, fs: float = 250.0, units: str = "auto"):
    """Load an Octopus/PiEEG table. Returns (AlignedBlock for the whole file, info dict).

    units: "counts" (raw ADC, scaled with the ADS131M08 gain), "uv", or "auto"
    (counts if values exceed 1e5 in magnitude, which µV EEG never does).
    The public Octopus_16 files were recorded at gain 4 (firmware default).
    """
    import pandas as pd
    path = Path(path)
    df = pd.read_excel(path) if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(path)
    tcol = next((c for c in df.columns if str(c).lower().startswith("time")), None)
    if tcol is not None:
        df = df[pd.to_numeric(df[tcol], errors="coerce").notna()]  # drop MIN/MAX/MEAN/STD footer rows
    chs = [c for c in df.columns if str(c).upper().startswith("CH")]
    X = df[chs].to_numpy(float)
    if units == "auto":
        units = "counts" if np.nanmax(np.abs(X)) > 1e5 else "uv"
    if units == "counts":
        X = X * uv_per_count_ads131(gain)
    n = len(X)
    info = {"file": path.name, "n": n, "channels": len(chs), "units": units, "gain": gain}
    if "Counter" in df.columns:
        c = df["Counter"].to_numpy(int)
        info["lost_packets"] = int(((np.diff(c) - 1) % 256).sum())
    t = np.arange(n) / fs
    blk = AlignedBlock(t=t, eeg=X, valid=np.isfinite(X), imu=np.full((n, 1, 6), np.nan),
                       board_ok=np.ones((n, 1), bool), interpolated=np.zeros((n, 1), bool))
    return blk, info


def split_block(blk: AlignedBlock, block_n: int = 25):
    for i in range(0, blk.n, block_n):
        sl = slice(i, i + block_n)
        yield AlignedBlock(blk.t[sl], blk.eeg[sl], blk.valid[sl], blk.imu[sl], blk.board_ok[sl], blk.interpolated[sl])
