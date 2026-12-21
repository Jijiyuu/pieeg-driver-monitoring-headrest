"""S1 - Filter stability and response (analysis). Routh on the analog prototypes,
digital pole radii, group delay in the EEG bands, step settling."""
import numpy as np

from headrest.config import FilterConfig
from headrest.filters import (analog_prototype, design_hp, design_lp, design_notch, group_delay_s, routh_stable,
                              sos_poles, step_settling_time)

from ._common import Study


def main(quick=False):
    S = Study("S1", "Filter stability and response", "ANALYSIS", quick)
    c = FilterConfig()
    for kind in ("hp", "notch", "lp"):
        b, a = analog_prototype(kind, c)
        ok, ch = routh_stable(np.asarray(a, float))
        S.check(f"Routh, analog {kind} prototype", "0 sign changes", f"{ch} sign changes", ok)
    filt = {"hp": design_hp(c), "notch": design_notch(c.notch_hz, c.notch_q, c.fs), "lp": design_lp(c)}
    for k, sos in filt.items():
        r = float(np.max(np.abs(sos_poles(sos))))
        S.check(f"max digital pole radius, {k}", "< 1", f"{r:.5f}", r < 1)
    chain = np.vstack(list(filt.values()))
    gd = {f: group_delay_s(chain, f, c.fs) * 1000 for f in (6.0, 10.0, 20.0)}
    S.data["group_delay_ms"] = gd
    S.check("group delay of the chain at 6 / 10 / 20 Hz", "< 100 ms (decision budget 1 s)",
            " / ".join(f"{v:.0f}" for v in gd.values()) + " ms", max(gd.values()) < 100)
    ts = step_settling_time(chain, c.fs)
    S.check("2 % settling of the chain after a DC step (re-contact)", "< 3 s (settling guard)", f"{ts:.2f} s", ts < 3.0)
    return S.save()
