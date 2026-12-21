"""S3 - Multi-board time sync under clock drift, BLE jitter and loss. [SIM]"""
import numpy as np

from ._common import Study


def main(quick=False):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
    from test_sync import _run
    S = Study("S3", "Multi-board time sync", "SIM", quick)
    cases = [("A0", (40.0, -35.0, 10.0)), ("A0", (50.0, -50.0, 0.0))] + ([] if quick else [("A2", (25.0, -45.0, 30.0))])
    for frame, drift in cases:
        sync, blocks, boards = _run(frame=frame, drift=drift, seconds=60.0 if quick else 120.0)
        eeg = np.vstack([b.eeg for b in blocks])
        vals = eeg[:, [0, 16, 32]] / boards[0].uv_per_count
        ok = np.all(np.isfinite(vals), axis=1)
        d = np.abs(vals[ok, 1:] - vals[ok, :1])
        d = d[d < 1000]
        within = float(np.mean(d <= 1.5))
        st = sync.stats()
        derr = max(abs(s["drift_ppm"] - d0) for s, d0 in zip(st, drift))
        loss = max(s["loss_pct"] for s in st)
        S.check(f"alignment within 1 sample, drift {drift} ppm, frame {frame}", "> 99 % of samples",
                f"{within * 100:.2f} %", within > 0.99)
        S.check(f"drift estimate error, drift {drift} ppm", "< 15 ppm", f"{derr:.1f} ppm (loss {loss:.1f} %)", derr < 15)
    return S.save()
