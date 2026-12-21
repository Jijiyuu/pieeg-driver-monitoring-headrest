"""Local session recording (never uploaded).

A session is a directory under <data_dir>/recordings/<YYYYmmdd-HHMMSS>[-label]/:

    meta.json           boards (kind, position, gain), config, software version, start time,
                        source ("live" | "sim"), and whether a driver profile was used (no name
                        is stored unless the user names the recording)
    stream.bin          raw BLE notifications as received:  repeated records of
                            <f8 t_arrival_s (session clock)> <u1 board> <u2 length> <bytes>
                        (little-endian) -> replay runs the exact decode + sync path
    decisions.jsonl     one DecisionFrame per hop (state, level, confidence, ...)
    events.jsonl        alerts, fit-to-drive result, prompts, operator markers

Raw EEG is recorded only when the user starts a recording (engineer view or
`--record`). Delete a recording by deleting its directory.
"""
from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import numpy as np

from .. import __version__
from ..boards import Board

REC_HDR = struct.Struct("<dBH")


def _jsonable(o):
    if isinstance(o, (np.floating,)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return str(o)


class Recorder:
    def __init__(self, root: Path, boards: list[Board], config_json: str = "{}", source: str = "live",
                 label: str = ""):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        name = stamp + (f"-{label}" if label else "")
        self.dir = Path(root) / "recordings" / name
        self.dir.mkdir(parents=True, exist_ok=False)
        meta = {
            "version": __version__, "created": time.time(), "source": source,
            "boards": [{"board_id": b.board_id, "kind": b.kind, "position": b.position, "gain": b.gain,
                        "n_ch": b.n_ch} for b in boards],
            "config": json.loads(config_json),
            "format": "stream.bin: <f8 t><u1 board><u2 len><bytes> little-endian",
        }
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2))
        self._stream = open(self.dir / "stream.bin", "ab")
        self._dec = open(self.dir / "decisions.jsonl", "a")
        self._ev = open(self.dir / "events.jsonl", "a")
        self.n_notif = 0
        self.closed = False

    def notification(self, t_arrival: float, board: int, data: bytes):
        self._stream.write(REC_HDR.pack(float(t_arrival), int(board), len(data)))
        self._stream.write(bytes(data))
        self.n_notif += 1

    def decision(self, frame):
        d = frame.to_dict() if hasattr(frame, "to_dict") else dict(frame)
        d.pop("extra", None)
        self._dec.write(json.dumps(d, default=_jsonable) + "\n")

    def event(self, t: float, kind: str, **info):
        self._ev.write(json.dumps({"t": t, "kind": kind, **info}, default=_jsonable) + "\n")

    def flush(self):
        for f in (self._stream, self._dec, self._ev):
            f.flush()

    def close(self):
        if not self.closed:
            for f in (self._stream, self._dec, self._ev):
                f.close()
            self.closed = True


def list_recordings(root: Path) -> list[dict]:
    d = Path(root) / "recordings"
    out = []
    if d.exists():
        for p in sorted(d.iterdir()):
            if (p / "meta.json").exists():
                m = json.loads((p / "meta.json").read_text())
                size = (p / "stream.bin").stat().st_size if (p / "stream.bin").exists() else 0
                out.append({"name": p.name, "path": str(p), "source": m.get("source"), "boards": len(m["boards"]),
                            "created": m.get("created"), "bytes": size})
    return out
