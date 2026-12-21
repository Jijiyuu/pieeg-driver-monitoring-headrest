"""Shared helpers for the validation studies.

Every study writes ``results/<id>.json`` with the same shape so RESULTS.md and
the summary table can be generated from it:

    {"id": "S2", "title": ..., "tag": "SIM" | "REAL-PUBLIC" | "BENCH" | "ANALYSIS",
     "quick": bool, "checks": [{"name", "target", "result", "pass"}], "data": {...}}

Figures go to ``results/figures/<id>_<name>.png`` (static, light surface, one
axis per panel, the default categorical slots in fixed order).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"

# Reference palette, light mode (dataviz skill): categorical slots in fixed order + text inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
GOOD, WARN, CRIT = "#008a17", "#f2a600", "#ec4647"


class Study:
    def __init__(self, sid: str, title: str, tag: str, quick: bool):
        self.sid, self.title, self.tag, self.quick = sid, title, tag, quick
        self.checks: list[dict] = []
        self.data: dict = {}
        self.t0 = time.time()
        RESULTS.mkdir(exist_ok=True)
        FIGS.mkdir(exist_ok=True)
        print(f"[{sid}] {title}  ({tag}{', quick' if quick else ''})")

    def check(self, name: str, target: str, result, ok: bool | None, note: str = ""):
        """ok=None marks a reported number without a pass/fail target."""
        r = _clean(result)
        self.checks.append({"name": name, "target": target, "result": r,
                            "pass": None if ok is None else bool(ok), "note": note})
        flag = "    " if ok is None else ("PASS" if ok else "FAIL")
        print(f"  {flag}  {name}: {r}   (target {target}){'  - ' + note if note else ''}")

    def save(self):
        out = {"id": self.sid, "title": self.title, "tag": self.tag, "quick": self.quick,
               "runtime_s": round(time.time() - self.t0, 1), "checks": self.checks, "data": _clean(self.data)}
        p = RESULTS / f"{self.sid.lower()}.json"
        p.write_text(json.dumps(out, indent=1))
        n_pass = sum(1 for c in self.checks if c["pass"] is True)
        n_fail = sum(1 for c in self.checks if c["pass"] is False)
        print(f"[{self.sid}] {n_pass} pass, {n_fail} fail -> {p.relative_to(ROOT)}  ({out['runtime_s']} s)")
        return out

    def fig(self, name: str):
        return FIGS / f"{self.sid.lower()}_{name}.png"


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if not np.isfinite(v) else round(v, 5)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as _plt
    _plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "font.size": 9,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "lines.linewidth": 2.0, "legend.frameon": False, "legend.fontsize": 8,
        "axes.prop_cycle": _plt.cycler(color=SERIES),
    })
    return _plt


def savefig(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    import matplotlib.pyplot as _plt
    _plt.close(fig)
    print(f"  figure -> {path.relative_to(ROOT)}")


def label_end(ax, x, y, text, color, dy=0.0):
    """Direct label at the end of a line, in text ink with a colour key mark."""
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points", va="center",
                fontsize=8, color=TEXT)
