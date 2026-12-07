"""Distributional predictive metrics for compressed history (EEG, h = 0.5 s).

Three representations are compared with matched predictors (ridge on a 16-dim
PCA of the representation):
  A0  current window only (no history)
  H   the 4 s band-power history
  MS  multiscale history (4 s stack + current window + log current window)

Each predictor is turned into a diagonal Gaussian predictive distribution by
estimating residual variances on the training subjects only. Metrics: CRPS
(closed form), joint NLL, 90% interval coverage, PIT KS statistic, sharpness.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import kstest, norm

import mpsa_eeg_forecasting as F
from neurobranch.mpsa import features as FT
from neurobranch.mpsa import metrics as M
from neurobranch.mpsa.data import load_manifest
from neurobranch.mpsa.models import Ridge
from neurobranch.mpsa.pipeline import concat_subjects, grouped_folds, outer_split, select_and_fit_ridge

REPS = ("A0_current", "H_4s_pca16", "MS_multiscale")
Z90 = 1.6448536269514722
KEYS = ("crps", "nll", "coverage90", "pit_ks", "sharpness")


def crps_gaussian(y, mu, sigma):
    z = (y - mu) / sigma
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def build(series, horizon=2):
    out = {}
    for (subject, _run), P in series.items():
        idx = np.arange(1, P.shape[0] - horizon)
        if len(idx) < 10:
            continue
        y = P[idx + horizon]
        reps = {
            "A0_current": P[idx],
            "H_4s_pca16": FT.history_stack(P, idx, 16),
            "MS_multiscale": np.concatenate([FT.history_stack(P, idx, 16), P[idx], np.log1p(np.abs(P[idx]))], axis=1),
        }
        for k, v in reps.items():
            out.setdefault(k, {}).setdefault(subject, []).append((v.astype(np.float32), y))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    manifest = load_manifest(Path(args.manifest))
    root = Path(args.data)
    subjects = sorted({e["subject"] for e in manifest["entries"]})
    series = {}
    for s in subjects:
        for run in F.RUNS:
            if (root / s / f"{s}{run}.edf").exists():
                series[(s, run)] = F.subject_series(root, s, run, 0.5, 0.25)
    raw = build(series)
    xs = {k: {s: np.concatenate([a for a, _ in v]) for s, v in d.items()} for k, d in raw.items()}
    ys = {k: {s: np.concatenate([b for _, b in v]) for s, v in d.items()} for k, d in raw.items()}
    folds = grouped_folds(subjects, k=5, seed=20261207)
    per_dim = {name: {} for name in REPS}
    for name in REPS:
        for fold in range(5):
            train, test = outer_split(folds, fold)
            train = [s for s in train if s in ys[name]]
            test = [s for s in test if s in ys[name]]
            x, y = xs[name], ys[name]
            pca = FT.PCATransform(16).fit(concat_subjects(x, train))
            xtr = {s: pca.transform(x[s]) for s in train}
            xte = {s: pca.transform(x[s]) for s in test}
            alpha, _ = select_and_fit_ridge({**xtr, **xte}, y, train, test, alphas=(0.01, 0.1, 1.0, 10.0, 100.0))
            model = Ridge(alpha=alpha).fit(concat_subjects(xtr, train), concat_subjects(y, train))
            res = np.concatenate([y[s] - model.predict(xtr[s]) for s in train], axis=0)
            sigma = np.sqrt((res**2).mean(axis=0)) + 1e-8
            for s in test:
                mu = model.predict(xte[s])
                yy = y[s]
                sig = np.broadcast_to(sigma, mu.shape)
                per_dim[name].setdefault(s, []).append(
                    {
                        "crps": float(crps_gaussian(yy, mu, sig).mean()),
                        "nll": float((-norm.logpdf(yy, mu, sig)).mean()),
                        "coverage90": float((np.abs(yy - mu) <= Z90 * sig).mean()),
                        "pit_ks": float(kstest(norm.cdf((yy - mu) / sig).ravel(), "uniform").statistic),
                        "sharpness": float(sig.mean()),
                    }
                )
    arrays = {name: {k: np.array([np.mean([r[k] for r in rows]) for rows in per_dim[name].values()]) for k in KEYS} for name in REPS}
    results = {
        name: {k: {"mean": float(v.mean()), "ci95": list(M.bootstrap_ci(v))} for k, v in arrays[name].items()} for name in REPS
    }
    for name in REPS:
        results[name]["n_subjects"] = int(len(arrays[name]["crps"]))
    comparisons = {}
    for name in ("H_4s_pca16", "MS_multiscale"):
        comparisons[f"{name}_minus_A0"] = {}
        for k in KEYS:
            diff = arrays[name][k] - arrays["A0_current"][k]
            comparisons[f"{name}_minus_A0"][k] = {
                "mean": float(diff.mean()),
                "ci95": list(M.bootstrap_ci(diff)),
                "n_better": int(np.sum(diff < 0)) if k != "coverage90" else int(np.sum(np.abs(diff) < 0.02)),
            }
    record = {"horizon": "h = 0.5 s", "distribution": "diagonal Gaussian with training residual variance", "results": results, "comparisons": comparisons}
    Path(args.out).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name in REPS:
        print(name, {k: round(results[name][k]["mean"], 4) for k in KEYS})
    for cname, c in comparisons.items():
        print(cname, {k: (round(v["mean"], 4), v["n_better"]) for k, v in c.items()})


if __name__ == "__main__":
    main()
