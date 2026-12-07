"""Locked check of the adaptive-memory effect (PROTOCOL_V2_ADAPTIVE_MEMORY.md).

Development: S001-S030. Locked test: S031-S045. The pipeline is the frozen one
from the development analysis; nothing is tuned on the locked subjects.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

import mpsa_eeg_forecasting as F
from neurobranch.mpsa import features as FT
from neurobranch.mpsa import metrics as M
from neurobranch.mpsa.data import load_manifest
from neurobranch.mpsa.pipeline import concat_subjects, select_and_fit_ridge, target_variance

CONTEXTS = {"1w": 1, "2w": 2, "4w": 4, "8w": 8, "16w": 16}
HORIZONS = {"h1_0.25s": 1, "h2_0.5s": 2, "h4_1.0s": 4}
WINDOW = 8


def build(series, horizon, length=16):
    xs, ys = {}, {}
    for (subject, _run), P in series.items():
        idx = np.arange(length - 1, P.shape[0] - horizon)
        if len(idx) < 10:
            continue
        x = FT.history_stack(P, idx, length).astype(np.float32)
        y = P[idx + horizon]
        if subject in ys:
            xs[subject] = np.concatenate([xs[subject], x])
            ys[subject] = np.concatenate([ys[subject], y])
        else:
            xs[subject] = x
            ys[subject] = y
    return xs, ys


def load_series(root: Path, subjects):
    series = {}
    for s in subjects:
        for run in F.RUNS:
            path = root / s / f"{s}{run}.edf"
            if path.exists():
                series[(s, run)] = F.subject_series(root, s, run, 0.5, 0.25)
    return series


def evaluate(matrix, train_subjects, test_subjects, ys, ref_var):
    span = None
    preds = {}
    for name, length in CONTEXTS.items():
        drop = 16 - length
        sl = None if drop == 0 else slice(drop * 320, None)
        xs_c = matrix if sl is None else {s: x[:, sl] for s, x in matrix.items()}
        pca = FT.PCATransform(F.K_LATENT).fit(concat_subjects(xs_c, train_subjects))
        xtr = {s: pca.transform(xs_c[s]) for s in train_subjects}
        xte = {s: pca.transform(xs_c[s]) for s in test_subjects}
        _, pred = select_and_fit_ridge({**xtr, **xte}, ys, train_subjects, test_subjects, alphas=(0.01, 0.1, 1.0, 10.0, 100.0))
        preds[name] = pred
    offsets, off = {}, 0
    for s in test_subjects:
        offsets[s] = (off, off + len(ys[s]))
        off += len(ys[s])
    fixed = {k: {} for k in CONTEXTS}
    adaptive = {}
    for s in test_subjects:
        a, b = offsets[s]
        y = ys[s]
        for name in CONTEXTS:
            fixed[name][s] = M.normalized_mse(y, preds[name][a:b], ref_var)
        errs = np.stack([((preds[name][a:b] - y) ** 2).mean(axis=1) for name in CONTEXTS], axis=0)
        sel = np.stack([preds[name][a:b] for name in CONTEXTS], axis=0)
        chosen = np.full(len(y), len(CONTEXTS) - 1, dtype=int)
        yhat = np.empty_like(y)
        for t in range(len(y)):
            start = max(0, t - WINDOW)
            if t - start >= 2:
                chosen[t] = int(np.argmin(errs[:, start:t].mean(axis=1)))
            yhat[t] = sel[chosen[t], t]
        adaptive[s] = M.normalized_mse(y, yhat, ref_var)
    return fixed, adaptive


def compare(fixed, adaptive, base):
    a = np.array([adaptive[s] for s in sorted(adaptive)])
    b = np.array([fixed[base][s] for s in sorted(adaptive)])
    diff = a - b
    lo, hi = M.bootstrap_ci(diff)
    n_better = int(np.sum(diff < 0))
    p = binomtest(n_better, len(diff), 0.5, alternative="greater").pvalue
    return {
        "adaptive_mean": float(a.mean()),
        "base_mean": float(b.mean()),
        "base": base,
        "mean_difference": float(diff.mean()),
        "ci95_difference": [float(lo), float(hi)],
        "n_better": n_better,
        "n_subjects": int(len(diff)),
        "sign_test_p": float(p),
        "per_subject": {s: {"adaptive": float(adaptive[s]), "base": float(fixed[base][s])} for s in sorted(adaptive)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dev-manifest", required=True)
    ap.add_argument("--locked-manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.data)
    dev = sorted({e["subject"] for e in load_manifest(Path(args.dev_manifest))["entries"]})
    locked = sorted({e["subject"] for e in load_manifest(Path(args.locked_manifest))["entries"]})
    print(f"development {len(dev)} subjects, locked {len(locked)} subjects")
    assert not set(dev) & set(locked), "subject overlap between partitions"
    series = load_series(root, dev + locked)
    record = {
        "protocol": "PROTOCOL_V2_ADAPTIVE_MEMORY.md",
        "development_subjects": dev,
        "locked_subjects": locked,
        "horizons": {},
    }
    for hname, horizon in HORIZONS.items():
        matrix, ys = build(series, horizon)
        ref_var = target_variance({s: ys[s] for s in dev}, dev)
        fixed, adaptive = evaluate(matrix, dev, locked, ys, ref_var)
        best = min(CONTEXTS, key=lambda k: np.mean(list(fixed[k].values())))
        block = {
            "fixed": {k: {"mean": float(np.mean(list(v.values())))} for k, v in fixed.items()},
            "adaptive_vs_best_fixed_locked": compare(fixed, adaptive, best),
            "adaptive_vs_8w": compare(fixed, adaptive, "8w"),
            "adaptive_vs_16w": compare(fixed, adaptive, "16w"),
        }
        record["horizons"][hname] = block
        print(hname, json.dumps({k: v for k, v in block.items() if k != "fixed"})[:400])
    Path(args.out).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    primary = record["horizons"]["h2_0.5s"]["adaptive_vs_8w"]
    confirmed = (
        primary["mean_difference"] < 0
        and primary["ci95_difference"][1] < 0
        and primary["n_better"] >= 10
        and primary["sign_test_p"] < 0.05
    )
    record["primary_decision"] = {
        "hypothesis": "H-A6-1: at h = 0.5 s adaptive < 8w",
        "confirmed": bool(confirmed),
        "criteria": {
            "mean_difference_negative": primary["mean_difference"] < 0,
            "ci_upper_below_zero": primary["ci95_difference"][1] < 0,
            "at_least_10_of_15_better": primary["n_better"] >= 10,
            "sign_test_p_below_0.05": primary["sign_test_p"] < 0.05,
        },
    }
    Path(args.out).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("PRIMARY", json.dumps(record["primary_decision"]))


if __name__ == "__main__":
    main()
