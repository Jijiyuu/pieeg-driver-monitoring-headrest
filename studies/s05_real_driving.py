"""S5 - Drowsiness thresholds on real driving EEG (problem 2). [REAL-PUBLIC]

Data: Cui et al. 2021, "EEG driver drowsiness dataset", figshare 10.6084/m9.figshare.14273687.v3
(dataset.mat, 181 MB, MD5 ead0e57bc91cc09630db55129dc98964), extracted from Cao et al. 2019,
"Multi-channel EEG recordings during a sustained-attention driving task" (Sci. Data 6:19).
2022 samples x 30 channels x 3 s at 128 Hz from 11 subjects in a lane-keeping
driving simulator, labelled alert / drowsy from the reaction time to lane
departures (balanced: 1011 / 1011). Already band-passed by the authors, so the
features are computed straight on the samples (the causal filter chain would
only add a start-up transient to a 3 s snippet).

Download (needs figshare in the network allow-list):
    curl -L -o dataset.mat https://ndownloader.figshare.com/files/30707285
and point PIEEG_CUI2021 at the file (default ~/.pieeg-headrest/datasets/cui2021/dataset.mat).

Channels: the headrest touches the back of the head, so the main set is O1 Oz O2;
"posterior" adds P3 Pz P4 T5 T6. Channel order follows Cao 2019 and was checked on
the data (O1/O2/Oz carry the most relative alpha).

Protocol - leave-one-subject-out (11 folds), the same features the pipeline uses
(features.FeatureExtractor + state.DrowsinessModel.featurize):
  * deployment-like baseline: 10 random ALERT samples of each subject (30 s, as
    in the fit-to-drive baseline) give the baseline median / MAD-sd; those samples
    are excluded from that subject's test set; 10 random draws per subject
  * label-free baseline: median / MAD over all of a subject's samples (no labels)
Models: prototype absolute index (no baseline), the provisional model shipped so
far, and logistic models refitted on the training subjects.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from headrest.config import FeatureConfig, StateConfig
from headrest.features import FeatureExtractor
from headrest.state import FEATS, BaselineRecorder, DrowsinessModel

from ._common import ROOT, SERIES, Study, plt, savefig

CH = "FP1 FP2 F7 F3 FZ F4 F8 FT7 FC3 FCZ FC4 FT8 T3 C3 CZ C4 T4 TP7 CP3 CPZ CP4 TP8 T5 P3 PZ P4 T6 O1 OZ O2".split()
SETS = {"headrest (O1 Oz O2)": ["O1", "OZ", "O2"],
        "posterior (+P3 Pz P4 T5 T6)": ["O1", "OZ", "O2", "P3", "PZ", "P4", "T5", "T6"],
        "Oz only": ["OZ"]}
MODEL_OUT = ROOT / "headrest" / "models" / "drowsiness_cui2021.json"
F3 = ("dlog_di", "theta_z", "alpha_z")
F6 = ("dlog_di", "theta_z", "alpha_z", "beta_z", "dlog_ta", "rel_alpha_z")


def data_path() -> Path:
    return Path(os.environ.get("PIEEG_CUI2021", Path.home() / ".pieeg-headrest/datasets/cui2021/dataset.mat"))


def load():
    from scipy import io
    m = io.loadmat(str(data_path()))
    return m["EEGsample"].astype(float), m["substate"].ravel().astype(int), m["subindex"].ravel().astype(int)


def frames(X, chans):
    fx = FeatureExtractor(FeatureConfig(), 128.0)
    idx = [CH.index(c) for c in chans]
    w, sel = np.ones(len(idx)), np.ones(len(idx), bool)
    return [fx.compute(0.0, x[idx].T, w, sel) for x in X]


def baseline(ffs):
    rec = BaselineRecorder()
    for f in ffs:
        rec.add(f)
    return rec.finish()


def featurize(ffs, base):
    m = DrowsinessModel()
    return [m.featurize(f, base) for f in ffs]


def matrix(rows, names):
    return np.array([[r[k] for k in names] for r in rows], float)


def auc(score, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, score))


def bal_acc(score, y, thr):
    p = score >= thr
    return float(0.5 * (np.mean(p[y == 1]) + np.mean(~p[y == 0])))


def build(ff, y, s, mode, rng):
    """Return per-subject (features dict rows, labels) under a baseline mode."""
    out = {}
    for sub in np.unique(s):
        ii = np.flatnonzero(s == sub)
        if mode == "label-free":
            base, test = baseline([ff[i] for i in ii]), ii
        else:
            alert = ii[y[ii] == 0]
            bi = rng.choice(alert, size=min(10, len(alert)), replace=False)
            base, test = baseline([ff[i] for i in bi]), np.setdiff1d(ii, bi)
        out[sub] = (featurize([ff[i] for i in test], base), y[test], np.array([ff[i].log_di for i in test]))
    return out


def loso(per_sub, names, C=1.0):
    """LOSO logistic regression; returns pooled scores/labels and per-subject AUCs."""
    from sklearn.linear_model import LogisticRegression
    subs = sorted(per_sub)
    scores, labels, per = [], [], {}
    for t in subs:
        Xtr = np.vstack([matrix(per_sub[k][0], names) for k in subs if k != t])
        ytr = np.concatenate([per_sub[k][1] for k in subs if k != t])
        clf = LogisticRegression(C=C, max_iter=1000).fit(Xtr, ytr)
        st = clf.decision_function(matrix(per_sub[t][0], names))
        scores.append(st)
        labels.append(per_sub[t][1])
        per[int(t)] = auc(st, per_sub[t][1]) if len(set(per_sub[t][1])) == 2 else float("nan")
    return np.concatenate(scores), np.concatenate(labels), per


def main(quick: bool = False):
    S = Study("S5", "Drowsiness model on real driving EEG (Cui 2021 / Cao 2019)", "REAL-PUBLIC", quick)
    if not data_path().exists():
        S.check("dataset present", "PIEEG_CUI2021 or ~/.pieeg-headrest/datasets/cui2021/dataset.mat", "missing", None,
                "see the download command in this file's docstring")
        return S.save()
    X, y, s = load()
    S.data["dataset"] = {"samples": len(y), "subjects": int(len(np.unique(s))), "alert": int(np.sum(y == 0)),
                         "drowsy": int(np.sum(y == 1)), "fs": 128, "window_s": 3}
    draws = 3 if quick else 10
    prov = DrowsinessModel.from_config(StateConfig())  # the provisional weights shipped before S5
    summary = {}
    for set_name, chans in SETS.items():
        ff = frames(X, chans)
        res = {}
        # prototype: absolute index, no baseline, threshold from training subjects (LOSO on 1 feature)
        di = np.array([f.log_di for f in ff])
        res["prototype absolute index"] = auc(di, y)
        # label-free normalisation
        lf = build(ff, y, s, "label-free", np.random.default_rng(0))
        sc, lb, _ = loso(lf, F3)
        res["label-free baseline, logistic 3 feat"] = auc(sc, lb)
        # deployment-like baseline, repeated draws
        a_prov, a_dli, a3, a6, b3, per_sub = [], [], [], [], [], []
        for d in range(draws):
            dep = build(ff, y, s, "alert-30s", np.random.default_rng(100 + d))
            rows = [r for k in dep for r in dep[k][0]]
            lab = np.concatenate([dep[k][1] for k in dep])
            a_prov.append(auc([prov.prob(r) for r in rows], lab))
            a_dli.append(auc(matrix(rows, ("dlog_di",))[:, 0], lab))
            sc3, lb3, per = loso(dep, F3)
            a3.append(auc(sc3, lb3))
            b3.append(bal_acc(sc3, lb3, 0.0))
            per_sub.append(per)
            sc6, lb6, _ = loso(dep, F6)
            a6.append(auc(sc6, lb6))
        res["30 s alert baseline, provisional model"] = float(np.mean(a_prov))
        res["30 s alert baseline, index change only"] = float(np.mean(a_dli))
        res["30 s alert baseline, logistic 3 feat (LOSO)"] = float(np.mean(a3))
        res["30 s alert baseline, logistic 6 feat (LOSO)"] = float(np.mean(a6))
        res["balanced accuracy, logistic 3 feat, p = 0.5"] = float(np.mean(b3))
        res["per-subject AUC (3 feat), min / median"] = (
            float(np.nanmin([np.nanmean([p[k] for p in per_sub]) for k in per_sub[0]])),
            float(np.nanmedian([np.nanmean([p[k] for p in per_sub]) for k in per_sub[0]])))
        # effect direction on the deployment-like features (first draw)
        dep = build(ff, y, s, "alert-30s", np.random.default_rng(100))
        rows = [r for k in dep for r in dep[k][0]]
        lab = np.concatenate([dep[k][1] for k in dep])
        M = matrix(rows, F6)
        res["mean drowsy - alert"] = {k: float(M[lab == 1, i].mean() - M[lab == 0, i].mean()) for i, k in enumerate(F6)}
        summary[set_name] = res
    S.data["results"] = summary

    hr = summary["headrest (O1 Oz O2)"]
    S.check("prototype absolute index (no baseline), headrest channels", "reported", f"AUC {hr['prototype absolute index']:.2f}", None,
            "between-person differences swamp the state effect")
    S.check("provisional model (shipped before S5), 30 s alert baseline", "reported",
            f"AUC {hr['30 s alert baseline, provisional model']:.2f}", None)
    S.check("refitted logistic (3 features), LOSO, headrest channels", "AUC ≥ 0.75",
            f"AUC {hr['30 s alert baseline, logistic 3 feat (LOSO)']:.2f}, balanced acc "
            f"{hr['balanced accuracy, logistic 3 feat, p = 0.5']:.2f}",
            hr["30 s alert baseline, logistic 3 feat (LOSO)"] >= 0.75)
    S.check("6 features vs 3 features (LOSO)", "reported", f"AUC {hr['30 s alert baseline, logistic 6 feat (LOSO)']:.2f}", None)
    S.check("label-free baseline (no alert labels at all)", "reported",
            f"AUC {hr['label-free baseline, logistic 3 feat']:.2f}", None)
    mn, md = hr["per-subject AUC (3 feat), min / median"]
    S.check("per-subject AUC, worst / median subject", "reported", f"{mn:.2f} / {md:.2f}", None)
    po = summary["posterior (+P3 Pz P4 T5 T6)"]["30 s alert baseline, logistic 3 feat (LOSO)"]
    S.check("posterior channels vs headrest channels (LOSO AUC)", "reported", f"{po:.2f} vs {hr['30 s alert baseline, logistic 3 feat (LOSO)']:.2f}", None)

    # freeze: fit on all subjects (headrest channels, deployment-like baseline, pooled draws)
    from sklearn.linear_model import LogisticRegression
    ff = frames(X, SETS["headrest (O1 Oz O2)"])
    Xs, ys = [], []
    for d in range(draws):
        dep = build(ff, y, s, "alert-30s", np.random.default_rng(100 + d))
        Xs.append(np.vstack([matrix(dep[k][0], F3) for k in dep]))
        ys.append(np.concatenate([dep[k][1] for k in dep]))
    clf = LogisticRegression(C=1.0, max_iter=1000).fit(np.vstack(Xs), np.concatenate(ys))
    model = {"features": list(F3), "weights": [round(float(w), 4) for w in clf.coef_[0]],
             "bias": round(float(clf.intercept_[0]), 4), "threshold": 0.5,
             "source": "S5: logistic fitted on Cui 2021 / Cao 2019 driving EEG, O1 Oz O2, 30 s alert baseline, 11 subjects",
             "metrics": {"loso_auc": round(hr["30 s alert baseline, logistic 3 feat (LOSO)"], 3),
                         "loso_balanced_accuracy": round(hr["balanced accuracy, logistic 3 feat, p = 0.5"], 3)},
             "caveats": "driving simulator, wet electrodes, 3 s windows, labels from lane-departure reaction time; "
                        "not yet validated on dry headrest electrodes in a car"}
    MODEL_OUT.parent.mkdir(exist_ok=True)
    MODEL_OUT.write_text(json.dumps(model, indent=1))
    S.data["frozen_model"] = model
    S.check("model frozen for the pipeline", "headrest/models/drowsiness_cui2021.json",
            f"weights {model['weights']}, bias {model['bias']}", None)

    # figure: LOSO AUC by method and channel set (one axis, grouped bars)
    P = plt()
    methods = ["prototype absolute index", "30 s alert baseline, provisional model",
               "30 s alert baseline, logistic 3 feat (LOSO)", "label-free baseline, logistic 3 feat"]
    short = ["prototype\n(absolute)", "provisional\nmodel", "refitted\n(30 s baseline)", "refitted\n(no labels)"]
    fig, ax = P.subplots(figsize=(7.5, 3.4))
    wbar = 0.26
    for j, set_name in enumerate(SETS):
        vals = [summary[set_name][m] for m in methods]
        xs = np.arange(len(methods)) + (j - 1) * (wbar + 0.02)
        ax.plot(xs, vals, "o", ms=8, color=SERIES[j], label=set_name, mec="white", mew=1.5)
        for xv, v in zip(xs, vals):
            ax.annotate(f"{v:.2f}", (xv, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7)
    ax.axhline(0.5, color="#666666", lw=1, ls="--")
    ax.annotate("chance", (len(methods) - 0.55, 0.5), xytext=(0, 3), textcoords="offset points", fontsize=7, color="#666666")
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(short)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("ROC AUC, alert vs drowsy")
    ax.set_title("Leave-one-subject-out, 11 drivers (Cao 2019 simulator data)")
    ax.legend(loc="upper left", fontsize=7)
    savefig(fig, S.fig("auc"))
    return S.save()


if __name__ == "__main__":
    main()
