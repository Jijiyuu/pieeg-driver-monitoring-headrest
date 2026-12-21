"""End-to-end tests on the simulator (SIMULATED data)."""
import numpy as np
import pytest

from headrest.config import Config
from headrest.fusion.fuse import Fusion, SourceEvidence
from headrest.fusion.rppg import RPPGTracker
from headrest.sim.camera import SimCamera
from headrest.sim.driver import DriverParams
from headrest.sim.runner import SimRunner


def test_fit_check_go_for_alert_responsive_driver():
    r = SimRunner(scenario="alert_commute", road="parked", seed=3, path="aligned")
    while r.mon.ftd.phase != "DONE" and r.t < 120:
        r.step(0.1)
    res = r.mon.ftd.result
    assert res.liveness == "confirmed"
    assert res.decision in ("GO", "CAUTION")  # no history -> may be CAUTION-free GO with a note
    assert res.baseline is not None and res.baseline.ready


def test_fit_check_nogo_when_driver_never_responds():
    r = SimRunner(scenario="alert_commute", road="parked", seed=4, path="aligned")
    r.sim.driver.p.lapse = 1.0  # never responds to cues (e.g. a replayed recording, or asleep)
    while r.mon.ftd.phase != "DONE" and r.t < 150:
        r.step(0.1)
    assert r.mon.ftd.result.liveness in ("not confirmed", "timeout")
    assert r.mon.ftd.result.decision == "NO-GO"


def test_history_makes_sleepy_start_detectable(tmp_store):
    # enrol on two alert days, then start a trip sleep-deprived
    for day in range(2):
        r = SimRunner(scenario="alert_commute", road="parked", seed=10 + day, path="aligned", store=tmp_store,
                      driver_name="dana", liveness=False)
        while r.mon.ftd.phase != "DONE":
            r.step(0.1)
        r.mon.ftd.save_to_profile(enroll=True)
    r = SimRunner(scenario="sleep_deprived", road="parked", seed=10, path="aligned", store=tmp_store,
                  driver_name="dana", liveness=False)
    r.sim.driver.set_x(0.85)
    while r.mon.ftd.phase != "DONE":
        r.step(0.1)
    res = r.mon.ftd.result
    assert res.decision in ("CAUTION", "NO-GO"), res.reasons
    assert res.sleepiness_vs_history["dlog_di"] > 0.05
    assert res.identity == "match"


def test_monitor_head_off_and_recovery():
    r = SimRunner(scenario="flat", road="typical", seed=5, path="aligned", fit_check=False,
                  sim_kwargs={"lift_rate_per_min": 0.0})
    r.run(45)
    r.sim.driver.lift_head(r.t, 4.0)
    states = []
    for _ in range(150):
        states += [f.state for f in r.step(0.1)]
    assert "NO_CONTACT" in states
    assert states[-1] in ("ALERT", "MILD", "DROWSY")
    assert max(f.proc_ms for f in r.log.frames) < 200


def test_ble_path_runs_and_syncs():
    r = SimRunner(scenario="night_drive", seed=6, path="ble", fit_check=False)
    r.run(40)
    st = r.sync.stats()
    assert all(s["received"] > 9000 for s in st)
    assert r.log.frames and r.log.frames[-1].n_selected >= 20


def test_rppg_heart_rate():
    cam = SimCamera(seed=2, face_lost_rate_per_min=0)
    tr = RPPGTracker()
    errs = []
    for k in range(40):
        t, rgb, _ = cam.generate(1.0, 0.3)
        tr.push(t, rgb)
        e = tr.estimate()
        if e is not None and k > 15:
            errs.append(abs(e.hr_bpm - cam.true_hrv(t[-1] - 12, t[-1])[1]))
    assert np.nanmedian(errs) < 3.0


def test_fusion_falls_back_to_camera_and_holds():
    f = Fusion()
    a = f.update(0.0, SourceEvidence(0.8, 0.9), SourceEvidence(0.4, 0.4))
    assert 0.65 < a.p < 0.8 and a.sources == 3
    b = f.update(1.0, None, SourceEvidence(0.6, 0.45))
    assert b.sources == 2 and b.p == pytest.approx(0.6, abs=1e-6) and 0 < b.conf < 0.5
    c = f.update(11.0, None, None)
    assert c.sources == 0 and c.conf < b.conf * 0.5
