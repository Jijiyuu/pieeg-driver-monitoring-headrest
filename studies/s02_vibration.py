"""S2 - Road vibration vs the drowsiness index, with and without the motion canceller. [SIM]

Problem 1: the prototype's index (θ+α)/β dropped 43 % on the road. The simulator's
electrode coupling is calibrated so a "typical" road reproduces that drop with no
canceller; then the error with NLMS (prototype-style) and RLS (this build) is
measured against an identical run whose vibration is not coupled to the
electrodes (same seed, so EEG, EMG and noise are sample-identical).

Theory: after cancellation a fraction r of the artefact power remains in every
band (r ~ incoherent fraction ρ_u + misadjustment). With artefact-to-EEG power
ratios a_ta (θ+α) and a_b (β), the index ratio is (1 + r a_ta) / (1 + r a_b).
"""
from __future__ import annotations

import time

import numpy as np

from headrest.config import Config
from headrest.sim.eeg import MotionProfile
from headrest.sim.runner import SimRunner

from ._common import SERIES, Study, plt, savefig


def run(coupling, method, inc=0.05, road="typical", seed=0, dur=100.0, t_skip=40.0):
    cfg = Config()
    if method == "none":
        cfg.motion.enabled = False
    elif method == "nlms":  # prototype-style settings
        cfg.motion.method, cfg.motion.taps, cfg.motion.mu = "nlms", 16, 0.05
    r = SimRunner(cfg, "flat", road, 3, seed, fit_check=False, liveness=False,
                  sim_kwargs={"lift_rate_per_min": 0,
                              "motion": MotionProfile(coupling_uv_per_ms2=coupling, incoherent_frac=inc)})
    rows, wall = [], time.perf_counter()
    while r.t < dur:
        if r.step(0.1) and r.mon.ff is not None and r.t > t_skip:
            f = r.mon.ff
            rows.append((f.log_di, f.theta, f.alpha, f.beta))
    return np.array(rows), time.perf_counter() - wall


def main(quick: bool = False):
    S = Study("S2", "Road vibration vs drowsiness index (motion canceller)", "SIM", quick)
    seeds = [0] if quick else [0, 1, 2]
    dur = 70.0 if quick else 100.0

    def ratio(a, c):
        return float(10 ** (a[:, 0].mean() - c[:, 0].mean()))

    ctrl = {s: run(0.0, "none", seed=s, dur=dur)[0] for s in seeds}
    cp = MotionProfile().coupling_uv_per_ms2

    # 1. calibration of the coupling (no canceller) - reproduces the prototype's symptom
    grid = [4.0, 6.0, 8.0, cp, 12.0]
    cal = [ratio(run(g, "none", seed=0, dur=dur)[0], ctrl[0]) for g in grid]
    S.data["calibration"] = {"coupling_uv_per_ms2": grid, "di_ratio_no_canceller": cal}
    S.check("index drop with no canceller, typical road (calibrated)", "43 % (prototype report)",
            f"{(1 - cal[grid.index(cp)]) * 100:.0f} %", abs(1 - cal[grid.index(cp)] - 0.43) < 0.05,
            f"coupling {cp} µV per m/s², electrode tilt 15 Hz (assumptions)")

    # 2. main comparison + bias with nothing coupled
    res = {m: [] for m in ("none", "nlms", "rls")}
    bias = {m: [] for m in ("nlms", "rls")}
    cost = []
    for s in seeds:
        for m in res:
            a, w = run(cp, m, seed=s, dur=dur)
            res[m].append(ratio(a, ctrl[s]))
            if m == "rls":
                cost.append(w)
        for m in bias:
            bias[m].append(ratio(run(0.0, m, seed=s, dur=dur)[0], ctrl[s]))
    S.data["di_ratio"] = res
    S.data["bias_no_coupling"] = bias
    err = {m: float(np.max(np.abs(np.array(v) - 1))) for m, v in res.items()}
    S.check("index error, no canceller", "reported only", f"{err['none'] * 100:.0f} %", None)
    S.check("index error, NLMS (mu 0.05, 16 taps)", "< 10 %", f"{err['nlms'] * 100:.1f} %", err["nlms"] < 0.10)
    S.check("index error, RLS (6 taps, λ 0.9998), ρ_u = 5 %", "< 10 %", f"{err['rls'] * 100:.1f} % (worst of {len(seeds)} seeds)",
            err["rls"] < 0.10)
    bn = float(np.max(np.abs(np.array(bias["nlms"]) - 1)))
    br = float(np.max(np.abs(np.array(bias["rls"]) - 1)))
    S.check("index bias with vibration NOT coupled, NLMS", "< 2 %", f"{bn * 100:.1f} %", bn < 0.02,
            "the filter itself distorts the EEG")
    S.check("index bias with vibration NOT coupled, RLS", "< 2 %", f"{br * 100:.1f} %", br < 0.02)

    # 3. sensitivity to the incoherent fraction + theory
    c0 = ctrl[0]
    a_none = run(cp, "none", seed=0, dur=dur)[0]
    E = 10 ** c0[:, 1:].mean(0)
    T = 10 ** a_none[:, 1:].mean(0)
    A = np.maximum(T - E, 0)
    a_ta, a_b = (A[0] + A[1]) / (E[0] + E[1]), A[2] / E[2]
    rhos = [0.0, 0.02, 0.05, 0.10] if not quick else [0.0, 0.05]
    meas, theo = [], []
    for rho in rhos:
        meas.append(ratio(run(cp, "rls", inc=rho, seed=0, dur=dur)[0], c0))
        r_res = rho + 0.01  # + tracking/misadjustment floor measured at ρ_u = 0 (~1 %)
        theo.append(float((1 + r_res * a_ta) / (1 + r_res * a_b)))
    S.data["sensitivity"] = {"rho_u": rhos, "measured": meas, "theory": theo, "a_ta": a_ta, "a_b": a_b}
    ok_rho = [r for r, m in zip(rhos, meas) if abs(m - 1) < 0.10]
    S.check("largest incoherent fraction meeting < 10 %", "measured on the bench", f"ρ_u ≤ {max(ok_rho) if ok_rho else 0:.2f}", None,
            f"theory (1+r·{a_ta:.2f})/(1+r·{a_b:.2f})")

    # 4. other roads
    roads = ["smooth", "typical", "rough"] if not quick else ["typical"]
    rr = {}
    for road in roads:
        c = run(0.0, "none", road=road, seed=0, dur=dur)[0]
        rr[road] = {m: ratio(run(cp, m, road=road, seed=0, dur=dur)[0], c) for m in ("none", "rls")}
    S.data["roads"] = rr
    for road, v in rr.items():
        S.check(f"index error on '{road}' road, RLS", "< 10 %", f"{abs(v['rls'] - 1) * 100:.1f} % (none: {abs(v['none'] - 1) * 100:.0f} %)",
                abs(v["rls"] - 1) < 0.10)

    # 5. real-time cost of the canceller (48 ch): wall time of the whole pipeline vs simulated time
    rt = float(np.mean(cost)) / (dur)
    S.check("whole pipeline + simulator, wall time per simulated second (48 ch)", "< 1 (real time)", f"{rt:.3f}", rt < 1.0)

    # figure
    P = plt()
    fig, ax = P.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(grid, [100 * (1 - x) for x in cal], marker="o", color=SERIES[0])
    ax[0].axhline(43, color="#666666", lw=1, ls="--")
    ax[0].annotate("prototype: 43 %", (grid[0], 43), xytext=(0, 4), textcoords="offset points", fontsize=8)
    ax[0].set_xlabel("electrode coupling σc (µV per m/s²)")
    ax[0].set_ylabel("index drop, no canceller (%)")
    ax[0].set_title("Calibration (simulated typical road)")
    ax[1].plot([100 * r for r in rhos], [100 * abs(m - 1) for m in meas], marker="o", color=SERIES[0], label="RLS, measured")
    ax[1].plot([100 * r for r in rhos], [100 * abs(t - 1) for t in theo], ls="--", color=SERIES[1], label="theory")
    ax[1].axhline(10, color="#ec4647", lw=1)
    ax[1].annotate("target 10 %", (0, 10), xytext=(0, 4), textcoords="offset points", fontsize=8)
    ax[1].set_xlabel("incoherent artefact fraction ρu (%)")
    ax[1].set_ylabel("index error after RLS (%)")
    ax[1].set_title("Residual error vs. what the IMU cannot see")
    ax[1].legend()
    savefig(fig, S.fig("vibration"))
    return S.save()


if __name__ == "__main__":
    main()
