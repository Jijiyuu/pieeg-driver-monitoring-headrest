"""Driver profiles and soft identity matching (stored locally, never uploaded).

A profile holds only DERIVED features: the resting spectral template (median
log-PSD 3-30 Hz, z-normalised across frequency), the individual alpha frequency
and the baseline statistics of past trips. No raw EEG is stored in a profile.

Identity from resting EEG is a weak biometric: it can confirm "same person as
enrolled" with moderate reliability (study S13) but must not unlock or start a
car. It is reported as match / mismatch / unknown with a score.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .state import Baseline

F_LO, F_HI = 3.0, 30.0


def template_from_spectra(f: np.ndarray, spectra: list[np.ndarray]) -> np.ndarray:
    m = (f >= F_LO) & (f <= F_HI)
    s = np.median(np.vstack([sp[m] for sp in spectra]), axis=0)
    return (s - s.mean()) / (s.std() + 1e-9)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None or len(a) != len(b):
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


@dataclass
class DriverProfile:
    name: str
    template: list = field(default_factory=list)
    iaf: float = float("nan")
    baselines: list = field(default_factory=list)  # list of Baseline dicts, most recent last
    created: float = field(default_factory=time.time)

    def history_baseline(self) -> Baseline | None:
        if not self.baselines:
            return None
        bs = [Baseline.from_dict(b) for b in self.baselines[-10:]]
        keys = set.intersection(*[set(b.mean) for b in bs])
        out = Baseline(source="history")
        for k in keys:
            v = np.array([b.mean[k] for b in bs])
            sd_within = np.median([b.sd[k] for b in bs])
            out.mean[k] = float(np.median(v))
            out.sd[k] = float(max(sd_within, np.std(v)))
        out.n = sum(b.n for b in bs)
        out.iaf = float(np.nanmedian([b.iaf for b in bs]))
        return out


class ProfileStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def list(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.json"))

    def load(self, name: str) -> DriverProfile | None:
        p = self.root / f"{name}.json"
        if not p.exists():
            return None
        d = json.loads(p.read_text())
        return DriverProfile(**d)

    def save(self, prof: DriverProfile):
        (self.root / f"{prof.name}.json").write_text(json.dumps(prof.__dict__, indent=1))

    def delete(self, name: str):
        p = self.root / f"{name}.json"
        if p.exists():
            p.unlink()

    def identify(self, template: np.ndarray, threshold: float = 0.80) -> tuple[str | None, float, dict]:
        scores = {}
        for name in self.list():
            prof = self.load(name)
            if prof and prof.template:
                scores[name] = similarity(np.asarray(prof.template), template)
        if not scores:
            return None, float("nan"), scores
        best = max(scores, key=scores.get)
        return (best if scores[best] >= threshold else None), scores[best], scores
