"""Start-up fit-to-drive check.

    SELF_TEST -> CONTACT -> BASELINE (30-60 s) -> LIVENESS -> DECISION

SELF_TEST  every configured board streams; packet loss < 5 %; clock drift < 300 ppm;
           (live mode) shorted-input noise floor and gain read-back (BENCH_GUIDE.md)
CONTACT    head on the headrest and >= 8 usable pins (timeout 30 s)
BASELINE   eyes open, looking ahead; per-driver feature statistics; EMG-heavy windows
           are excluded, the phase extends (max 60 s) until 30 s of clean data
LIVENESS   v2 cue-response (eyes-closed alpha / jaw clench), SPRT, up to 4 cues
DECISION   GO / CAUTION / NO-GO (advisory: the car decides what to do with it)

Sleepiness at start-up is judged against the driver's OWN history when a profile
exists (today's baseline vs the median of past baselines). Without history only
coarse population checks are possible and the result says "no history".
Thresholds are PROVISIONAL (study S10, simulation).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .features import FeatureFrame
from .identity import DriverProfile, ProfileStore, template_from_spectra
from .quality import QualityReport
from .state import Baseline, BaselineRecorder
from .verification import HumanVerifierV2

PHASES = ("SELF_TEST", "CONTACT", "BASELINE", "LIVENESS", "DECISION", "DONE")


@dataclass
class FitResult:
    decision: str = "UNKNOWN"         # GO | CAUTION | NO-GO
    reasons: list = field(default_factory=list)
    confidence: float = 0.0
    liveness: str = "not run"
    identity: str = "unknown"
    identity_score: float = float("nan")
    sleepiness_vs_history: dict = field(default_factory=dict)
    baseline: Baseline | None = None
    baseline_short: Baseline | None = None
    duration_s: float = 0.0


class FitToDriveCheck:
    def __init__(self, store: ProfileStore | None = None, driver_name: str | None = None,
                 baseline_s: float = 30.0, max_baseline_s: float = 60.0, contact_timeout_s: float = 30.0,
                 min_pins: int = 8, liveness: bool = True, kinds=("eyes_closed", "clench"), seed: int | None = None):
        self.store = store
        self.driver_name = driver_name
        self.baseline_s = baseline_s
        self.max_baseline_s = max_baseline_s
        self.contact_timeout_s = contact_timeout_s
        self.min_pins = min_pins
        self.do_liveness = liveness
        self.phase = "SELF_TEST"
        self.t_phase = None
        self.t_start = None
        self.rec = BaselineRecorder()
        self.rec_short = BaselineRecorder()   # 1-s window statistics (microsleep detector)
        self.spectra: list[np.ndarray] = []
        self.spec_f = None
        self.verifier = HumanVerifierV2(kinds=kinds, seed=seed)
        self.challenge = None
        self.challenge_scored = True
        self.result = FitResult()
        self.messages: list[str] = []
        self.self_test_ok = True
        self.self_test_notes: list[str] = []

    # ------------------------------------------------------------------ helpers
    def _enter(self, phase: str, t: float):
        self.phase = phase
        self.t_phase = t
        self.messages.append(f"{t:7.1f}s  {phase}")

    def prompt(self) -> str:
        if self.phase == "CONTACT":
            return "Rest your head against the headrest"
        if self.phase == "BASELINE":
            return "Look ahead and relax for 30 seconds"
        if self.phase == "LIVENESS" and self.challenge is not None:
            return self.challenge.prompt
        if self.phase == "DONE":
            return f"Fit-to-drive: {self.result.decision}"
        return "Checking the headrest"

    # ------------------------------------------------------------------ main step
    def step(self, t: float, q: QualityReport | None, ff: FeatureFrame | None, sync_stats: list[dict],
             window_eeg: np.ndarray | None = None, window_emg: np.ndarray | None = None, fs: float = 250.0,
             window_t0: float | None = None, ff_short: FeatureFrame | None = None) -> str:
        """Call every hop. Returns the current phase. When LIVENESS needs a cue, `self.challenge`
        holds it (the caller presents the prompt / tone at challenge.t_cue)."""
        if self.t_start is None:
            self.t_start = t
            self._enter("SELF_TEST", t)
        dt_phase = t - self.t_phase

        if self.phase == "SELF_TEST":
            if dt_phase >= 2.0:
                notes = []
                for s in sync_stats:
                    if s["received"] == 0:
                        notes.append(f"board {s['board']} not streaming")
                    elif s["loss_pct"] > 5.0:
                        notes.append(f"board {s['board']} packet loss {s['loss_pct']:.1f} %")
                    if abs(s["drift_ppm"]) > 300:
                        notes.append(f"board {s['board']} clock drift {s['drift_ppm']:.0f} ppm")
                self.self_test_notes += notes
                self.self_test_ok = not any("not streaming" in n for n in notes)
                self._enter("CONTACT", t)

        elif self.phase == "CONTACT":
            if q is not None and q.head_present and q.n_selected >= self.min_pins:
                self._enter("BASELINE", t)
            elif dt_phase >= self.contact_timeout_s:
                if q is not None and q.n_selected >= 4:
                    self.result.reasons.append(f"limited contact ({q.n_selected} pins)")
                    self._enter("BASELINE", t)
                else:
                    self.result.reasons.append("no usable EEG contact")
                    return self._decide(t, contact_failed=True)

        elif self.phase == "BASELINE":
            usable = False
            if q is not None and q.head_present and ff is not None and q.n_selected > 0:
                # exclude windows dominated by muscle (talking, chewing) or motion
                usable = float(np.median(q.detail["s_emg"][q.selected])) > 0.5
            if usable and ff is not None:
                self.rec.add(ff)
                if ff_short is not None:
                    self.rec_short.add(ff_short)
                self.spectra.append(ff.spectrum_med)
                self.spec_f = ff.spectrum_f
            clean_s = len(self.rec.frames) * 0.2
            if clean_s >= self.baseline_s or (dt_phase >= self.max_baseline_s and clean_s >= 10.0):
                self._enter("LIVENESS" if self.do_liveness else "DECISION", t)
                if self.do_liveness:
                    self.challenge = self.verifier.next_challenge(t)
                    self.challenge_scored = False
            elif dt_phase >= self.max_baseline_s:
                self.result.reasons.append("baseline too noisy (EMG / motion)")
                return self._decide(t)

        elif self.phase == "LIVENESS":
            ch = self.challenge
            if ch is not None and not self.challenge_scored and window_eeg is not None and window_t0 is not None:
                cue = int(round((ch.t_cue - window_t0) * fs))
                if cue >= int(2 * fs) and cue + int(self.verifier.window_s * fs) <= len(window_eeg):
                    s, onset = self.verifier.score(ch.kind, window_eeg, window_emg, fs, cue)
                    d = self.verifier.add_trial(ch.kind, s, onset)
                    self.challenge_scored = True
                    if d == "continue":
                        self.challenge = self.verifier.next_challenge(t)
                        self.challenge_scored = False
                    else:
                        self.result.liveness = "confirmed" if d == "human" else "not confirmed"
                        self._enter("DECISION", t)
            if self.phase == "LIVENESS" and dt_phase > 60.0:
                self.result.liveness = "timeout"
                self._enter("DECISION", t)

        if self.phase == "DECISION":
            return self._decide(t)
        return self.phase

    # ------------------------------------------------------------------ decision
    def _decide(self, t: float, contact_failed: bool = False) -> str:
        r = self.result
        history = None
        prof = None
        if self.store is not None and self.driver_name:
            prof = self.store.load(self.driver_name)
            history = prof.history_baseline() if prof else None
        base = self.rec.finish(history)
        r.baseline = base
        r.baseline_short = self.rec_short.finish(None) if self.rec_short.frames else None
        r.duration_s = t - (self.t_start or t)
        reasons = list(self.self_test_notes) + r.reasons
        severity = 0  # 0 go, 1 caution, 2 no-go
        conf = 0.8

        if not self.self_test_ok:
            severity = 2
            reasons.append("self-test failed")
        if contact_failed:
            severity = max(severity, 2)
            conf = 0.2
        if self.do_liveness and r.liveness != "confirmed" and not contact_failed:
            severity = 2
            reasons.append(f"liveness {r.liveness}")

        # identity (soft)
        if self.spectra and self.spec_f is not None:
            tmpl = template_from_spectra(self.spec_f, self.spectra)
            if self.store is not None:
                who, score, _ = self.store.identify(tmpl)
                r.identity_score = score
                if self.driver_name and prof and prof.template:
                    from .identity import similarity
                    s = similarity(np.asarray(prof.template), tmpl)
                    r.identity_score = s
                    r.identity = "match" if s >= 0.80 else "mismatch"
                    if r.identity == "mismatch":
                        severity = max(severity, 1)
                        reasons.append(f"EEG profile does not match {self.driver_name} (soft, r={s:.2f})")
                else:
                    r.identity = who or "unknown"
            self._template = tmpl

        # sleepiness vs own history
        if history is not None and base.ready:
            d_di = base.mean.get("log_di", 0) - history.mean.get("log_di", 0)
            z_th = (base.mean.get("theta", 0) - history.mean.get("theta", 0)) / max(history.sd.get("theta", 0.1), 0.05)
            r.sleepiness_vs_history = {"dlog_di": d_di, "theta_z": z_th}
            if d_di > 0.20 or z_th > 3.0:
                severity = max(severity, 2)
                reasons.append(f"strong sleepiness markers vs your history (DI x{10**d_di:.2f})")
            elif d_di > 0.10 or z_th > 2.0:
                severity = max(severity, 1)
                reasons.append(f"sleepiness markers above your usual (DI x{10**d_di:.2f})")
        elif not contact_failed:
            reasons.append("no personal history: sleepiness at start-up not assessed")
            conf = min(conf, 0.5)
        if any("limited contact" in x for x in reasons):
            severity = max(severity, 1)
            conf = min(conf, 0.5)

        r.decision = ("GO", "CAUTION", "NO-GO")[severity]
        r.reasons = reasons
        r.confidence = conf
        self._enter("DONE", t)
        return "DONE"

    def save_to_profile(self, enroll: bool = False):
        """Append today's baseline (and the template on enrolment) to the driver's profile."""
        if self.store is None or not self.driver_name or self.result.baseline is None:
            return
        prof = self.store.load(self.driver_name) or DriverProfile(self.driver_name)
        if (enroll or not prof.template) and getattr(self, "_template", None) is not None:
            prof.template = list(map(float, self._template))
        prof.iaf = self.result.baseline.iaf
        prof.baselines.append(self.result.baseline.to_dict())
        prof.baselines = prof.baselines[-30:]
        self.store.save(prof)
