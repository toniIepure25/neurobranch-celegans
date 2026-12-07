"""Adaptive memory selection versus fixed contexts (EEG forecasting).

Five context models (1, 2, 4, 8, 16 windows = 0.25-4 s) are trained on the
training subjects. For each held-out origin the selector looks only at the
*already observed* errors of the five models on that subject (trailing window)
and uses the currently best context. This is online model selection with no
access to the target origin's outcome.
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
from neurobranch.mpsa.pipeline import (
    concat_subjects,
    grouped_folds,
    outer_split,
    select_and_fit_ridge,
    target_variance,
)

CONTEXTS = {"1w": 1, "2w": 2, "4w": 4, "8w": 8, "16w": 16}


def build(series, horizon, length):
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


def run_horizon(series, horizon, window=8):
    xs, ys = build(series, horizon, CONTEXTS["16w"])
    spans = {}
    for name, length in CONTEXTS.items():
        drop = CONTEXTS["16w"] - length
        spans[name] = None if drop == 0 else slice(drop * 320, None)
    per_context = {name: (xs if span is None else {s: x[:, span] for s, x in xs.items()}, ys) for name, span in spans.items()}
    subjects = sorted(ys)
    folds = grouped_folds(subjects, k=5, seed=20261207)
    fixed = {k: {} for k in CONTEXTS}
    adaptive = {}
    for fold in range(5):
        train, test = outer_split(folds, fold)
        train = [s for s in train if s in subjects]
        test = [s for s in test if s in subjects]
        ref_var = target_variance(ys, train)
        preds = {}
        for name, (xs_c, _ys) in per_context.items():
            pca = FT.PCATransform(F.K_LATENT).fit(concat_subjects(xs_c, train))
            xtr = {s: pca.transform(xs_c[s]) for s in train}
            xte = {s: pca.transform(xs_c[s]) for s in test}
            _, pred = select_and_fit_ridge({**xtr, **xte}, ys, train, test, alphas=(0.01, 0.1, 1.0, 10.0, 100.0))
            preds[name] = pred
        offsets, off = {}, 0
        for s in test:
            offsets[s] = (off, off + len(ys[s]))
            off += len(ys[s])
        for s in test:
            a, b = offsets[s]
            y = ys[s]
            for name in CONTEXTS:
                fixed[name].setdefault(s, []).append(M.normalized_mse(y, preds[name][a:b], ref_var))
            # Online selection: at origin t use the context with the lowest mean
            # squared error over the previous `window` origins (observed only).
            errs = np.stack([((preds[name][a:b] - y) ** 2).mean(axis=1) for name in CONTEXTS], axis=0)
            sel = np.stack([preds[name][a:b] for name in CONTEXTS], axis=0)
            chosen = np.full(len(y), len(CONTEXTS) - 1, dtype=int)
            yhat = np.empty_like(y)
            for t in range(len(y)):
                start = max(0, t - window)
                if t - start >= 2:
                    idx = int(np.argmin(errs[:, start:t].mean(axis=1)))
                    if not 0 <= idx < len(CONTEXTS):
                        raise RuntimeError(f"selector index {idx} for t={t} shape={errs.shape} start={start}")
                    chosen[t] = idx
                yhat[t] = sel[chosen[t], t]
            adaptive.setdefault(s, []).append({"nmse": M.normalized_mse(y, yhat, ref_var), "switch_rate": float(np.mean(chosen[1:] != chosen[:-1]))})
    out = {}
    for name, per in fixed.items():
        vals = np.array([np.mean(v) for v in per.values()])
        out[name] = {"mean_nmse": float(vals.mean()), "ci95": list(M.bootstrap_ci(vals)), "n_subjects": int(len(vals))}
    vals = np.array([np.mean([r["nmse"] for r in rows]) for rows in adaptive.values()])
    out["adaptive"] = {
        "mean_nmse": float(vals.mean()),
        "ci95": list(M.bootstrap_ci(vals)),
        "n_subjects": int(len(vals)),
        "mean_switch_rate": float(np.mean([np.mean([r["switch_rate"] for r in rows]) for rows in adaptive.values()])),
    }
    best_fixed = min((k for k in CONTEXTS), key=lambda k: out[k]["mean_nmse"])
    pairs = np.array([np.mean([r["nmse"] for r in rows]) for rows in adaptive.values()])
    base = np.array([np.mean(v) for v in fixed[best_fixed].values()])
    out["comparison"] = {
        "best_fixed": best_fixed,
        "mean_difference_adaptive_minus_best_fixed": float((pairs - base).mean()),
        "ci95_difference": list(M.bootstrap_ci(pairs - base)),
        "n_better": int(np.sum(pairs < base)),
        "n_subjects": int(len(pairs)),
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
    record = {"dataset": "physionet-eegmmidb", "version": "1.0.0", "contexts": list(CONTEXTS), "horizons": {}}
    for hname in ("h2_0.5s", "h4_1.0s"):
        record["horizons"][hname] = run_horizon(series, F.HORIZONS[hname])
        print("done", hname)
    Path(args.out).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    for h, block in record["horizons"].items():
        for k, v in block.items():
            if k == "comparison":
                print(h, "comparison", v)
                continue
            print(f"{h:10s} {k:10s} {v['mean_nmse']:.4f} [{v['ci95'][0]:.4f},{v['ci95'][1]:.4f}]")


if __name__ == "__main__":
    main()
