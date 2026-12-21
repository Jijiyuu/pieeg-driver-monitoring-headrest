"""S10 - Fit-to-drive decisions on simulated rested / sleep-deprived / unresponsive starts. [SIM]"""
from collections import Counter

from headrest.config import Config
from headrest.sim.driver import DriverParams
from headrest.sim.runner import SimRunner

from ._common import Study


def _fit(scenario, seed, store=None, name=None, lapse=None, person=None):
    kw = {"lift_rate_per_min": 0}
    dp = DriverParams(seed=seed if person is None else person)
    if lapse is not None:
        dp.lapse = lapse
    kw["driver"] = dp
    r = SimRunner(Config(), scenario, "parked", 3, seed, store=store, driver_name=name, sim_kwargs=kw)
    while r.mon.ftd.phase != "DONE" and r.t < 180:
        r.step(0.1)
    return r


def main(quick=False):
    import tempfile
    from headrest.identity import ProfileStore
    S = Study("S10", "Fit-to-drive check", "SIM", quick)
    seeds = range(3 if quick else 8)
    rested = Counter(_fit("alert_commute", s).mon.ftd.result.decision for s in seeds)
    S.check("rested driver, no history", "GO (with 'no history' note)", dict(rested), rested["NO-GO"] == 0)
    none = Counter(_fit("alert_commute", s, lapse=1.0).mon.ftd.result.decision for s in seeds)
    S.check("driver never responds to cues (liveness)", "NO-GO", dict(none), none["NO-GO"] == len(list(seeds)))
    sleepy = Counter()
    for s in seeds:
        store = ProfileStore(tempfile.mkdtemp())
        for k in range(2):  # two rested starts build the personal history
            r = _fit("alert_commute", 100 * s + k, store, "d", person=s)
            r.mon.ftd.save_to_profile(enroll=True)
        sleepy[_fit("sleep_deprived", s, store, "d", person=s).mon.ftd.result.decision] += 1
    S.check("sleep-deprived start, with 2 rested starts as history", "CAUTION or NO-GO", dict(sleepy),
            sleepy["GO"] <= len(list(seeds)) // 4, "same simulated person, different days (noise seeds)")
    t = _fit("alert_commute", 0).t
    S.check("check duration", "30-60 s baseline + liveness", f"{t:.0f} s", 30 <= t <= 120)
    return S.save()
