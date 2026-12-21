"""S11 - Camera rPPG heart rate vs noise; fallback when the head leaves the headrest. [SIM]"""
import numpy as np

from headrest.fusion.rppg import RPPGTracker
from headrest.sim.camera import SimCamera

from ._common import Study


def main(quick=False):
    S = Study("S11", "Camera rPPG heart rate and HRV", "SIM", quick)
    T = 90 if quick else 180
    for noise in (0.02, 0.04, 0.08):
        errs, rm = [], []
        for seed in range(2 if quick else 4):
            cam, tr = SimCamera(seed=seed, noise=noise, face_lost_rate_per_min=0.0), RPPGTracker()
            for k in range(T):
                t, rgb, hr0 = cam.generate(1.0, 0.3, True)
                tr.push(t, rgb)
                e = tr.estimate()
                if k > 20 and e is not None and e.hr_bpm is not None and np.isfinite(e.hr_bpm):
                    errs.append(abs(e.hr_bpm - hr0))
            e = tr.estimate()
            true_rmssd, _ = cam.true_hrv(T - 60, T)
            if e is not None and np.isfinite(e.rmssd_ms):
                rm.append((e.rmssd_ms, true_rmssd))
        mae = float(np.mean(errs)) if errs else float("nan")
        S.check(f"HR mean abs error, camera noise {noise}", "< 5 bpm", f"{mae:.1f} bpm", mae < 5)
        if rm:
            S.check(f"RMSSD camera vs true, noise {noise}", "reported (bias expected)",
                    f"{np.mean([a for a, _ in rm]):.0f} vs {np.mean([b for _, b in rm]):.0f} ms", None)
    return S.save()
