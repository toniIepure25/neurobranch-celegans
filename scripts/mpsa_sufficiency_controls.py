"""Controls that separate information, compression and cross-subject scaling.

Two additions to the forecasting experiment, run separately so the primary
record stays untouched:

1. Per-subject standardisation (label-free, transductive): each subject's own
   band-power mean and scale are removed before the global PCA/ridge model.
2. Target-aware reduced-rank projection: a supervised rank-k projection of the
   4 s history, to test whether the PCA compression loss is specific to
   unsupervised PCA.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import mpsa_eeg_forecasting as F
from neurobranch.mpsa import features as FT
from neurobranch.mpsa import metrics as M
from neurobranch.mpsa.data import load_manifest
from neurobranch.mpsa.models import Ridge, select_alpha
from neurobranch.mpsa.pipeline import (
    concat_subjects,
    grouped_folds,
    outer_split,
    select_and_fit_ridge,
    target_variance,
)


def subject_standardise(x_by_subject: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {}
    for s, x in x_by_subject.items():
        mu = x.mean(axis=0)
        sd = x.std(axis=0)
        sd = np.where(sd > 1e-8, sd, 1.0)
        out[s] = ((x - mu) / sd).astype(np.float32)
    return out


def supervised_rank(x_train: np.ndarray, y_train: np.ndarray, k: int) -> np.ndarray:
    """Top-k directions of X that covary with Y (reduced-rank regression)."""
    xm = x_train.mean(axis=0)
    ym = y_train.mean(axis=0)
    xc = x_train - xm
    yc = y_train - ym
    cross = xc.T @ yc  # d x p
    u, _, _ = np.linalg.svd(cross, full_matrices=False)
    return u[:, :k], xm, ym


def run_horizon(series, horizon, folds=None):
    xs, ys, pers = F.build_arrays(series, horizon)
    subjects = sorted(ys)
    folds = folds or grouped_folds(subjects, k=5, seed=20261207)
    results = {}
    sup_results = {}
    for fold in range(5):
        train, test = outer_split(folds, fold)
        train = [s for s in train if s in ys]
        test = [s for s in test if s in ys]
        ref_var = target_variance(ys, train)

        # 1. Per-subject standardisation on identical configurations.
        for name in ("A0_current", "A2c_4s", "A4_multiscale"):
            x_by_subject = subject_standardise(xs[name])
            pca = FT.PCATransform(F.K_LATENT).fit(concat_subjects(x_by_subject, train))
            xtr = {s: pca.transform(x_by_subject[s]) for s in train}
            xte = {s: pca.transform(x_by_subject[s]) for s in test}
            alpha, pred = select_and_fit_ridge({**xtr, **xte}, ys, train, test, alphas=(0.01, 0.1, 1.0, 10.0, 100.0))
            off = 0
            for s in test:
                n = len(ys[s])
                results.setdefault(f"subjstd_{name}", {}).setdefault(s, []).append(
                    {"nmse": M.normalized_mse(ys[s], pred[off : off + n], ref_var), "alpha": alpha}
                )
                off += n

        # 2. Supervised reduced-rank projection of the 4 s history.
        raw = {s: xs["A2c_4s"][s] for s in subjects}
        xtr_all = np.concatenate([raw[s] for s in train])
        ytr_all = np.concatenate([ys[s] for s in train])
        for k in (12, 32):
            basis, xm, ym = supervised_rank(xtr_all, ytr_all, k)
            ztr = {s: (raw[s] - xm) @ basis for s in train}
            zte = {s: (raw[s] - xm) @ basis for s in test}
            alpha, pred = select_and_fit_ridge({**ztr, **zte}, ys, train, test, alphas=(0.01, 0.1, 1.0, 10.0, 100.0))
            off = 0
            for s in test:
                n = len(ys[s])
                sup_results.setdefault(f"sup_L16_k{k}", {}).setdefault(s, []).append(
                    {"nmse": M.normalized_mse(ys[s], pred[off : off + n], ref_var), "alpha": alpha}
                )
                off += n
    out = {}
    for tag, per in {**results, **sup_results}.items():
        vals = np.array([np.mean([r["nmse"] for r in rows]) for rows in per.values()])
        out[tag] = {
            "mean_nmse": float(vals.mean()),
            "ci95": list(M.bootstrap_ci(vals)),
            "n_subjects": int(len(vals)),
            "per_subject": {s: float(np.mean([r["nmse"] for r in rows])) for s, rows in per.items()},
        }
    return out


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
    print(f"series for {len(series)} subject-runs")
    record = {"dataset": "physionet-eegmmidb", "version": "1.0.0", "horizons": {}}
    for hname, h in F.HORIZONS.items():
        record["horizons"][hname] = run_horizon(series, h)
        print(f"done {hname}")
    Path(args.out).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    for h, block in record["horizons"].items():
        for k, v in block.items():
            print(f"{h:10s} {k:22s} {v['mean_nmse']:.4f} [{v['ci95'][0]:.4f},{v['ci95'][1]:.4f}]")


if __name__ == "__main__":
    main()
