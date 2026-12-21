"""S6 - Problem 2: does the published Octopus eyes-closed recording show an alpha increase? [REAL-PUBLIC]"""
from pathlib import Path

import numpy as np

from headrest.features import band_power, psd
from headrest.filters import FilterBank
from headrest.config import FilterConfig
from headrest.io.replay import load_table

from ._common import Study

DATA = Path("/home/user/pieeg-club/octopus_16/Dataset")


def _alpha(path):
    blk, info = load_table(path)
    x = FilterBank(FilterConfig(), blk.eeg.shape[1]).process(blk.eeg)[0][500:]
    f, p = psd(x, 250.0) if len(x) < 600 else _welch(x)
    al = band_power(f, p, (8.0, 13.0))
    tot = band_power(f, p, (1.0, 30.0))
    return al, al / tot, info


def _welch(x):
    from scipy import signal
    f, p = signal.welch(x, fs=250.0, nperseg=500, axis=0)
    return f, p


def main(quick=False):
    S = Study("S6", "Octopus public eyes-closed recording: alpha check", "REAL-PUBLIC", quick)
    closed, opened = DATA / "closed_eys_Pz.xlsx", DATA / "open_yeys_Pz.xlsx"
    if not closed.exists():
        S.check("dataset present", "files in pieeg-club/Octopus_16/Dataset", "missing", None)
        return S.save()
    ac, rc, _ = _alpha(closed)
    ao, ro, _ = _alpha(opened)
    ratio = float(np.median(ac) / np.median(ao))
    rel = float(np.median(rc) / np.median(ro))
    S.data.update({"alpha_closed_over_open": ratio, "rel_alpha_closed_over_open": rel})
    S.check("alpha power eyes-closed / eyes-open (median over 16 ch)", "> 1.5 expected (Berger effect)", f"{ratio:.2f}",
            ratio > 1.5, "no increase: labels swapped, eyes not closed, or poor contact; a 10 s file per condition")
    S.check("relative alpha closed / open", "> 1.2 expected", f"{rel:.2f}", rel > 1.2)
    return S.save()
