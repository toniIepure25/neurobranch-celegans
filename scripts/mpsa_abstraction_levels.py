"""Abstraction levels for two prediction objectives.

1. Forecast dimension sweep: PCA-k of the 4 s history, k in {4, 8, 16, 32, 64}.
2. Decoding dimension sweep: PCA-k of tangent covariance features, k in
   {4, 8, 16, 32, 64}, cross-subject folds, shrinkage LDA.

The point is to compare the k that is best for predicting future dynamics with
the k that is best for predicting the current condition.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import mpsa_eeg_forecasting as F
from neurobranch.mpsa import features as FT
from neurobranch.mpsa import metrics as M
from neurobranch.mpsa.data import bandpass, load_manifest, read_run
from neurobranch.mpsa.models import shrinkage_lda
from neurobranch.mpsa.pipeline import (
    concat_subjects,
    grouped_folds,
    outer_split,
    select_and_fit_ridge,
    target_variance,
)

LABELS = {"T1": 0, "T2": 1}
RUNS = ("R03", "R04")
KS = (4, 8, 16, 32, 64)


def forecast_sweep(series, horizon):
    xs, ys, _ = F.build_arrays(series, horizon)
    raw = xs["A2c_4s"]
    subjects = sorted(ys)
    folds = grouped_folds(subjects, k=5, seed=20261207)
    out = {k: {} for k in KS}
    for fold in range(5):
        train, test = outer_split(folds, fold)
        train = [s for s in train if s in ys]
        test = [s for s in test if s in ys]
        ref_var = target_variance(ys, train)
        for k in KS:
            pca = FT.PCATransform(min(k, raw[train[0]].shape[1])).fit(concat_subjects(raw, train))
            xtr = {s: pca.transform(raw[s]) for s in train}
            xte = {s: pca.transform(raw[s]) for s in test}
            _, pred = select_and_fit_ridge({**xtr, **xte}, ys, train, test, alphas=(0.01, 0.1, 1.0, 10.0, 100.0))
            off = 0
            for s in test:
                n = len(ys[s])
                out[k].setdefault(s, []).append(M.normalized_mse(ys[s], pred[off : off + n], ref_var))
                off += n
    return {
        str(k): {
            "mean_nmse": float(np.mean([np.mean(v) for v in per.values()])),
            "ci95": list(M.bootstrap_ci(np.array([np.mean(v) for v in per.values()]))),
            "n_subjects": len(per),
        }
        for k, per in out.items()
    }


def decoding_sweep(root: Path, manifest: dict):
    feats, labels, sids = [], [], []
    for e in manifest["entries"]:
        s, run = e["subject"], e["run"]
        if run not in RUNS:
            continue
        path = root / s / f"{s}{run}.edf"
        if not path.exists():
            continue
        r = read_run(path)
        epochs, y = r.epochs(0.5, 2.5, LABELS)
        epochs = np.stack([bandpass(ep, r.sfreq, 8.0, 30.0, causal=False) for ep in epochs])
        feats.append(FT.tangent_vectors(FT.covariance_epochs(epochs)))
        labels.append(y)
        sids.append(np.full(len(y), s))
    x = np.concatenate(feats)
    y = np.concatenate(labels)
    sid = np.concatenate(sids)
    subjects = sorted(set(sid))
    folds = grouped_folds(subjects, k=5, seed=20261207)
    out = {k: [] for k in KS}
    per_subject = {k: {} for k in KS}
    for fold in range(5):
        train, test = outer_split(folds, fold)
        tr = np.isin(sid, train)
        te = np.isin(sid, test)
        pca = FT.PCATransform(min(max(KS), x[tr].shape[1])).fit(x[tr])
        z = pca.transform(x)
        for k in KS:
            ztr = z[tr][:, :k]
            zte = z[te][:, :k]
            model = shrinkage_lda().fit(ztr, y[tr])
            pred = model.predict(zte)
            out[k].append(M.balanced_accuracy(y[te], pred))
            for s in test:
                m = sid[te] == s
                if m.any():
                    per_subject[k].setdefault(s, []).append(M.balanced_accuracy(y[te][m], pred[m]))
    return {
        str(k): {
            "pooled_balanced_accuracy": float(np.mean(v)),
            "subject_mean": float(np.mean([np.mean(v) for v in per_subject[k].values()])),
            "ci95": list(M.bootstrap_ci(np.array([np.mean(v) for v in per_subject[k].values()]))),
            "n_subjects": len(per_subject[k]),
        }
        for k, v in out.items()
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    manifest = load_manifest(Path(args.manifest))
    subjects = sorted({e["subject"] for e in manifest["entries"]})
    root = Path(args.data)
    series = {}
    for s in subjects:
        for run in F.RUNS:
            if (root / s / f"{s}{run}.edf").exists():
                series[(s, run)] = F.subject_series(root, s, run, 0.5, 0.25)
    record = {"dataset": "physionet-eegmmidb", "version": "1.0.0", "dimensions": list(KS)}
    record["forecast_h2"] = forecast_sweep(series, F.HORIZONS["h2_0.5s"])
    print("forecast done")
    record["decoding"] = decoding_sweep(root, manifest)
    print("decoding done")
    Path(args.out).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in record.items() if k != "dimensions"}, indent=1)[:1500])


if __name__ == "__main__":
    main()
