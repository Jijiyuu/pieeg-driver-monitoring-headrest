"""S7 - Human verification v1 (blink in 1 s) vs v2 (randomised cues, 3 s window, capped-LLR SPRT). [ANALYSIS + SIM]"""
import numpy as np

from headrest.verification import DEFAULT_MODELS, SPRT, exgauss_tail, gauss_llr

from ._common import Study


def _mc(model, p_resp, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    models = model if isinstance(model, list) else [model]
    acc, trials = 0, []
    for _ in range(n):
        s = SPRT()
        while True:
            model = models[rng.integers(len(models))]
            mu0, sd0, mu1, sd1 = model
            hit = rng.random() < p_resp
            x = rng.normal(mu1, sd1) if hit else rng.normal(mu0, sd0)
            d = s.add(gauss_llr(x, model))
            if d != "continue":
                acc += d == "human"
                trials.append(len(s.trials))
                break
    return acc / n, float(np.mean(trials))


def main(quick=False):
    S = Study("S7", "Human verification v1 vs v2", "ANALYSIS", quick)
    n = 4000 if quick else 20000
    frr_v1 = exgauss_tail(1.0, 0.45, 0.08, 0.20)
    S.check("v1 false-reject, ex-Gaussian RT (mu .45, sigma .08, tau .2 s), 1 s window", "reproduce 7.5 %",
            f"{frr_v1 * 100:.1f} %", abs(frr_v1 - 0.075) < 0.01)
    slow = exgauss_tail(1.0, 0.60, 0.10, 0.50)
    S.check("v1 false-reject, slow responder (tau .5 s)", "reported", f"{slow * 100:.1f} %", None)
    for kind in ("clench", "eyes_closed"):
        m = DEFAULT_MODELS[kind]
        for label, tau, lapse in (("typical", 0.20, 0.02), ("slow", 0.50, 0.05)):
            q = lapse + (1 - lapse) * exgauss_tail(3.0, 0.60, 0.10, tau)
            acc, nt = _mc(m, 1 - q, n)
            theory = q**2 / (q**2 + (1 - q) ** 2)
            S.check(f"v2 false-reject, {kind}, {label} responder (miss {q * 100:.1f} %/trial)",
                    "< 1 %", f"{(1 - acc) * 100:.2f} % (theory {theory * 100:.2f} %, {nt:.1f} trials)", 1 - acc < 0.01)
        far, nt = _mc(m, 0.0, n, seed=1)
        S.check(f"v2 false-accept, {kind}, no response / replay off-cue", "< 1 %", f"{far * 100:.2f} % ({nt:.1f} trials)", far < 0.01)
    mixed = [DEFAULT_MODELS["clench"], DEFAULT_MODELS["eyes_closed"]]
    for label, tau, lapse in (("typical", 0.20, 0.02), ("slow", 0.50, 0.05)):
        q = lapse + (1 - lapse) * exgauss_tail(3.0, 0.60, 0.10, tau)
        acc, nt = _mc(mixed, 1 - q, n)
        S.check(f"v2 false-reject, randomised clench/eyes-closed (as deployed), {label} responder", "< 1 %",
                f"{(1 - acc) * 100:.2f} % ({nt:.1f} trials)", 1 - acc < 0.01)
    far, nt = _mc(mixed, 0.0, n, seed=2)
    S.check("v2 false-accept, randomised challenges, no response", "< 1 %", f"{far * 100:.2f} %", far < 0.01)
    S.data["note"] = ("Per-trial statistic models are calibrated in simulation (DEFAULT_MODELS); "
                      "re-calibrate on the bench before trusting the rates.")
    return S.save()
