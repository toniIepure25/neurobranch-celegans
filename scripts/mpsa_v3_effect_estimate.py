"""V3 effect-size estimation for adaptive memory (PROTOCOL_V3_EFFECT_ESTIMATION.md).

Development S001-S030; estimation sample S046-S075. Same frozen pipeline as v2.
Reports a paired estimate with a precision criterion and a descriptive
inverse-variance pooling with the v2 estimate.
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
    out = {}
    for s in subjects:
        for run in F.RUNS:
            path = root / s / f"{s}{run}.edf"
            if path.exists():
                out[(s, run)] = F.subject_series(root, s, run, 0.5, 0.25)
    return out


def evaluate(matrix, train_subjects, test_subjects, ys, ref_var):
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


def estimate(fixed, adaptive, base):
    ss = sorted(adaptive)
    a = np.array([adaptive[s] for s in ss])
    b = np.array([fixed[base][s] for s in ss])
    diff = a - b
    rng = np.random.default_rng(20261207)
    draws = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(10_000)])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    half = (hi - lo) / 2
    if half <= 0.005:
        if hi < 0:
            verdict = "positive_and_bounded_away_from_zero"
        elif lo > 0:
            verdict = "negative"
        else:
            verdict = "not_distinguishable_from_zero"
    else:
        verdict = "inconclusive_precision_not_reached"
    return {
        "base": base,
        "adaptive_mean": float(a.mean()),
        "base_mean": float(b.mean()),
        "mean_difference": float(diff.mean()),
        "ci95_difference": [float(lo), float(hi)],
        "ci_half_width": float(half),
        "n_better": int(np.sum(diff < 0)),
        "n_subjects": int(len(diff)),
        "sd_difference": float(diff.std(ddof=1)),
        "verdict": verdict,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dev-manifest", required=True)
    ap.add_argument("--v3-manifest", required=True)
    ap.add_argument("--v2-result", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.data)
    dev = sorted({e["subject"] for e in load_manifest(Path(args.dev_manifest))["entries"]})
    test = sorted({e["subject"] for e in load_manifest(Path(args.v3_manifest))["entries"]})
    print(f"development {len(dev)}, estimation {len(test)}")
    series = load_series(root, dev + test)
    record = {"protocol": "PROTOCOL_V3_EFFECT_ESTIMATION.md", "development": dev, "estimation": test, "horizons": {}}
    for hname, horizon in HORIZONS.items():
        matrix, ys = build(series, horizon)
        ref_var = target_variance({s: ys[s] for s in dev}, dev)
        fixed, adaptive = evaluate(matrix, dev, test, ys, ref_var)
        best = min(CONTEXTS, key=lambda k: np.mean(list(fixed[k].values())))
        record["horizons"][hname] = {
            "fixed": {k: {"mean": float(np.mean(list(v.values())))} for k, v in fixed.items()},
            "adaptive": float(np.mean(list(adaptive.values()))),
            "vs_best_fixed": estimate(fixed, adaptive, best),
            "vs_8w": estimate(fixed, adaptive, "8w"),
            "vs_16w": estimate(fixed, adaptive, "16w"),
        }
        print(hname, "vs8w", json.dumps(record["horizons"][hname]["vs_8w"])[:220])

    # Descriptive pooling with the v2 estimate (inverse variance, no confirmation language).
    v2 = json.loads(Path(args.v2_result).read_text(encoding="utf-8"))
    p = v2["horizons"]["h2_0.5s"]["adaptive_vs_8w"]
    v2_est = p["mean_difference"]
    v2_se = (p["ci95_difference"][1] - p["ci95_difference"][0]) / (2 * 1.959964)
    v3 = record["horizons"]["h2_0.5s"]["vs_8w"]
    v3_est = v3["mean_difference"]
    v3_se = v3["sd_difference"] / np.sqrt(v3["n_subjects"])
    w2, w3 = 1 / v2_se**2, 1 / v3_se**2
    pooled = (w2 * v2_est + w3 * v3_est) / (w2 + w3)
    pooled_se = np.sqrt(1 / (w2 + w3))
    record["pooled_v2_v3_h2"] = {
        "v2": {"estimate": v2_est, "se": float(v2_se), "n": p["n_subjects"]},
        "v3": {"estimate": v3_est, "se": float(v3_se), "n": v3["n_subjects"]},
        "pooled_estimate": float(pooled),
        "pooled_ci95": [float(pooled - 1.959964 * pooled_se), float(pooled + 1.959964 * pooled_se)],
        "note": "descriptive inverse-variance summary; not a confirmation",
    }
    record["primary_verdict"] = record["horizons"]["h2_0.5s"]["vs_8w"]["verdict"]
    Path(args.out).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("PRIMARY VERDICT", record["primary_verdict"])
    print("POOLED", json.dumps(record["pooled_v2_v3_h2"]))


if __name__ == "__main__":
    main()
