"""S8 - Alert controller: closed-loop stability (Routh), margins, step response, settling, chatter. [ANALYSIS + SIM]"""
import numpy as np

from headrest.alerts import AlertController, bode_margins, closed_loop_poly, open_loop_step_level, settling_time
from headrest.config import AlertConfig, StateConfig
from headrest.filters import routh_stable

from ._common import SERIES, Study, plt, savefig


def main(quick=False):
    S = Study("S8", "Alert controller: stability and transient response", "ANALYSIS", quick)
    cfg, tau = AlertConfig(), StateConfig().smooth_tau_s
    worst = None
    for k_a in (0.1, 0.3, 1.0):
        for delay in (1.0, 3.0):
            poly, num, den = closed_loop_poly(cfg, tau_s=tau, window_s=2.0, k_a=k_a, tau_d=60.0, delay_s=delay)
            ok, ch = routh_stable(np.asarray(poly, float))
            poles = np.roots(poly)
            worst = max(worst or -1e9, float(np.max(poles.real)))
            if not ok:
                S.check(f"Routh, driver gain {k_a}, delay {delay} s", "stable", f"{ch} RHP roots", False)
    S.check("Routh: closed loop stable over driver gain 0.1-1, response delay 1-3 s", "all stable",
            f"max pole real part {worst:.4f} 1/s", worst < 0)
    _, num, den = closed_loop_poly(cfg, tau_s=tau, window_s=2.0, k_a=0.3, tau_d=60.0, delay_s=3.0)
    gm, pm = bode_margins(num, den)
    S.check("gain / phase margin (k_a 0.3, delay 3 s)", "GM > 6 dB, PM > 45°",
            f"{20 * np.log10(gm) if np.isfinite(gm) else float('inf'):.1f} dB / {pm:.0f}°",
            (not np.isfinite(gm) or 20 * np.log10(gm) > 6) and pm > 45)
    P = plt()
    fig, ax = P.subplots(figsize=(6, 3.2))
    for i, (p0, p1) in enumerate(((0.2, 0.75), (0.2, 0.95), (0.95, 0.2))):
        ts, lv, u = open_loop_step_level(cfg, tau, p0, p1, T=60.0)
        if p1 > p0:
            # severity level = what the proportional path alone demands for this step
            e = max(p1 - cfg.p_ref, 0.0) * cfg.kp
            sev = int(sum(e >= th for th in cfg.up))
            reach = ts[(ts >= 0) & (lv >= sev)]
            t_sev = float(reach[0]) if len(reach) else float("inf")
            S.check(f"time to severity level {sev}, drowsiness step {p0}->{p1}", "< 10 s", f"{t_sev:.1f} s", t_sev < 10.0)
            st = settling_time(ts, lv)
            S.check(f"final level after persistence escalation, step {p0}->{p1}", "by design (~1 level/min)",
                    f"level {lv[-1]} at {st:.0f} s", None)
        else:
            st = settling_time(ts, lv)
            S.check(f"de-escalation, step {p0}->{p1}", "slow by design (dwell 5 s + leak 120 s)",
                    f"{st:.0f} s to level {lv[-1]}", None)
        ax.step(ts, lv, where="post", color=SERIES[i], label=f"step {p0}→{p1}")
    # chatter: noisy probability around a threshold for 10 min
    rng = np.random.default_rng(0)
    ctl = AlertController(cfg)
    s, changes, prev = 0.52, 0, 0
    for k in range(int(600 / 0.2)):
        o = ctl.update(k * 0.2, float(np.clip(0.52 + 0.05 * rng.standard_normal(), 0, 1)), 1.0, True)
        changes += o.level != prev
        prev = o.level
    S.check("level changes in 10 min with p = 0.52 ± 0.05 noise (at the level-1 threshold)", "≤ 4 (no chatter)",
            f"{changes}", changes <= 4)
    ax.set_xlabel("time after step (s)")
    ax.set_ylabel("alert level")
    ax.set_yticks([0, 1, 2, 3])
    ax.legend()
    ax.set_title("Alert level after a step in drowsiness probability")
    savefig(fig, S.fig("step"))
    return S.save()
