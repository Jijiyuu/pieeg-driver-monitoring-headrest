"""S14 - Microsleep detection (CUSUM-LLR) and decision latency in closed-loop scenarios. [SIM]"""
import numpy as np

from headrest.config import Config
from headrest.sim.runner import SimRunner

from ._common import Study


def _episodes(t, flag):
    out, on = [], None
    for ti, f in zip(t, flag):
        if f and on is None:
            on = ti
        if not f and on is not None:
            out.append((on, ti))
            on = None
    return out


def main(quick=False):
    S = Study("S14", "Microsleep detection and latency", "SIM", quick)
    runs = [("sleep_deprived", 0, 900)] if quick else [("sleep_deprived", 0, 900), ("sleep_deprived", 1, 900),
                                                       ("night_drive", 0, 1800), ("alert_commute", 0, 900)]
    tp, fn, fa, delays, hours, proc = 0, 0, 0, [], 0.0, []
    for sc, seed, dur in runs:
        r = SimRunner(Config(), sc, "typical", 3, seed, fit_check=False, liveness=False)
        log = r.run(dur)
        tt, ms = np.array(log.truth_t), np.array(log.truth_ms)
        true_ep = _episodes(tt, ms)
        ft = np.array([f.t for f in log.frames])
        det = np.array([f.microsleep for f in log.frames])
        proc += [f.proc_ms for f in log.frames]
        det_on = [a for a, _ in _episodes(ft, det)]
        used = set()
        for a, b in true_ep:
            hit = [d for d in det_on if a - 0.5 <= d <= b + 3.0]
            if hit:
                tp += 1
                delays.append(hit[0] - a)
                used.add(hit[0])
            else:
                fn += 1
        fa += sum(1 for d in det_on if d not in used)
        hours += dur / 3600
    sens = tp / max(tp + fn, 1)
    S.data.update({"tp": tp, "fn": fn, "fa": fa, "delays_s": delays, "hours": hours})
    S.check("microsleep sensitivity (simulated episodes)", "≥ 0.75", f"{sens:.2f} ({tp}/{tp + fn})", sens >= 0.75)
    S.check("false alarms per hour", "< 2", f"{fa / hours:.1f} ({fa} in {hours:.1f} h)", fa / hours < 2)
    if delays:
        S.check("detection delay after microsleep onset (median)", "< 3 s (alert within 1 s of decision)",
                f"{np.median(delays):.1f} s", np.median(delays) < 3)
    p99 = float(np.percentile(proc, 99))
    S.check("processing time per decision, 48 ch (p99)", "< 200 ms (hop)", f"{p99:.1f} ms", p99 < 200)
    S.check("decision latency (hop 0.2 s + half of 1 s window + processing)", "< 1 s", f"{0.2 + 0.5 + p99 / 1000:.2f} s",
            0.7 + p99 / 1000 < 1.0)
    return S.save()
