"""Unsupervised Riemannian alignment for cross-subject EEG decoding.

Compares frozen transfer (tangent features as they are) with Euclidean
alignment (EA): each subject's covariance matrices are whitened by their own
mean covariance, R' = A R A^T with A = mean(R)^(-1/2). EA uses no labels, so it
is an unsupervised adaptation baseline, not supervised alignment.

Task: two-class motor execution (left vs right fist, runs R03/R04), 2 s epochs,
8-30 Hz, shrinkage covariance, tangent space, shrinkage LDA, subject-disjoint
5-fold cross-validation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import fractional_matrix_power

import mpsa_eeg_forecasting as F
from neurobranch.mpsa import features as FT
from neurobranch.mpsa import metrics as M
from neurobranch.mpsa.data import bandpass, load_manifest, read_run
from neurobranch.mpsa.models import shrinkage_lda
from neurobranch.mpsa.pipeline import grouped_folds, outer_split

LABELS = {"T1": 0, "T2": 1}
RUNS = ("R03", "R04")


def covariances(root: Path, manifest: dict):
    covs, labels, sids = [], [], []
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
        covs.append(FT.covariance_epochs(epochs))
        labels.append(y)
        sids.append(np.full(len(y), s))
    return np.concatenate(covs), np.concatenate(labels), np.concatenate(sids)


def euclidean_align(covs: np.ndarray, sid: np.ndarray) -> np.ndarray:
    out = np.empty_like(covs)
    for s in np.unique(sid):
        m = sid == s
        mean = covs[m].mean(axis=0)
        a = fractional_matrix_power(mean, -0.5)
        out[m] = a @ covs[m] @ a.T
    return out


def evaluate(x, y, sid, seed=20261207):
    subjects = sorted(set(sid))
    folds = grouped_folds(subjects, k=5, seed=seed)
    per_subject = {}
    pooled = []
    for fold in range(5):
        train, test = outer_split(folds, fold)
        tr, te = np.isin(sid, train), np.isin(sid, test)
        model = shrinkage_lda().fit(x[tr], y[tr])
        pred = model.predict(x[te])
        pooled.append(M.balanced_accuracy(y[te], pred))
        for s in test:
            m = sid[te] == s
            if m.any():
                per_subject.setdefault(s, []).append(M.balanced_accuracy(y[te][m], pred[m]))
    vals = np.array([np.mean(v) for v in per_subject.values()])
    return {
        "pooled": float(np.mean(pooled)),
        "subject_mean": float(vals.mean()),
        "ci95": list(M.bootstrap_ci(vals)),
        "n_subjects": int(len(vals)),
        "per_subject": {k: float(np.mean(v)) for k, v in per_subject.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    manifest = load_manifest(Path(args.manifest))
    covs, y, sid = covariances(Path(args.data), manifest)
    print("covariances", covs.shape)
    frozen = evaluate(FT.tangent_vectors(covs), y, sid)
    print("frozen", round(frozen["subject_mean"], 4))
    aligned_covs = euclidean_align(covs, sid)
    aligned = evaluate(FT.tangent_vectors(aligned_covs), y, sid)
    print("EA", round(aligned["subject_mean"], 4))
    diff = np.array([aligned["per_subject"][s] - frozen["per_subject"][s] for s in sorted(frozen["per_subject"])])
    record = {
        "task": "left vs right fist execution, runs R03/R04, 2 s epochs, 8-30 Hz",
        "alignment": "Euclidean alignment (unsupervised, per-subject mean covariance whitening)",
        "frozen": frozen,
        "aligned": aligned,
        "paired_difference": {
            "mean": float(diff.mean()),
            "ci95": list(M.bootstrap_ci(diff)),
            "n_better": int(np.sum(diff > 0)),
            "n_subjects": int(len(diff)),
        },
    }
    Path(args.out).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("diff", record["paired_difference"])


if __name__ == "__main__":
    main()
