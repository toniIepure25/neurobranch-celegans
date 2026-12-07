"""Delay-coordinate embedding and observation-corruption robustness.

Delay features: the observation at lags {1, 2, 4, 8} windows (0.25 s steps),
i.e. a sparse delay-coordinate vector compared with the contiguous stack.
Corruptions: channel dropout and additive feature noise applied to the test
subject only (train clean), for the current window and the 4 s context.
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

DELAYS = (1, 2, 4, 8)
N_CH = 64
N_BANDS = 5


def build(series, horizon):
    xs, ys = {}, {}
    for (subject, _run), P in series.items():
        idx = np.arange(F.LMAX - 1, P.shape[0] - horizon)
        if len(idx) < 10:
            continue
        blocks = {
            "A0_current": P[idx],
            "A2c_4s": FT.history_stack(P, idx, 16),
            "A3_delays": np.concatenate([P[idx - (d - 1)] for d in DELAYS], axis=1),
        }
        y = P[idx + horizon]
        if subject in ys:
            ys[subject] = np.concatenate([ys[subject], y])
            for k, v in blocks.items():
                xs[k][subject] = np.concatenate([xs[k][subject], v.astype(np.float32)])
        else:
            ys[subject] = y
            xs[subject] = None  # placeholder to keep structure explicit
            del xs[subject]
            for k, v in blocks.items():
                xs.setdefault(k, {})[subject] = v.astype(np.float32)
    return xs, ys


def channel_mask(rng, frac):
    keep = max(1, int(round(N_CH * (1 - frac))))
    chans = rng.choice(N_CH, keep, replace=False)
    mask = np.zeros(N_CH * N_BANDS, dtype=bool)
    for b in range(N_BANDS):
        mask[b * N_CH + chans] = True
    return mask


def corrupt(x, mask=None, noise_sd=None, seed=0):
    x = x.copy()
    if mask is not None:
        x = x[:, mask]
    if noise_sd:
        rng = np.random.default_rng(seed)
        x = x + rng.normal(scale=noise_sd, size=x.shape) * x.std(axis=0, keepdims=True)
    return x


def run_horizon(series, horizon, seeds=(0, 1, 2)):
    xs, ys = build(series, horizon)
    subjects = sorted(ys)
    folds = grouped_folds(subjects, k=5, seed=20261207)
    clean = {}
    corrupted = {}
    delay = {}
    for fold in range(5):
        train, test = outer_split(folds, fold)
        train = [s for s in train if s in ys]
        test = [s for s in test if s in ys]
        ref_var = target_variance(ys, train)
        for name, x_by_subject in xs.items():
            pca = FT.PCATransform(F.K_LATENT).fit(concat_subjects(x_by_subject, train))
            xtr = {s: pca.transform(x_by_subject[s]) for s in train}
            xte = {s: pca.transform(x_by_subject[s]) for s in test}
            alpha, pred = select_and_fit_ridge({**xtr, **xte}, ys, train, test, alphas=(0.01, 0.1, 1.0, 10.0, 100.0))
            off = 0
            for s in test:
                n = len(ys[s])
                nmse = M.normalized_mse(ys[s], pred[off : off + n], ref_var)
                (delay if name == "A3_delays" else clean).setdefault(name, {}).setdefault(s, []).append(nmse)
                off += n
            if name in ("A0_current", "A2c_4s"):
                # Corruptions applied to the test subject's *raw* features before projection.
                for label, kwargs in (
                    ("drop25", {"drop": 0.25}),
                    ("drop50", {"drop": 0.50}),
                    ("noise10", {"noise": 0.10}),
                    ("noise30", {"noise": 0.30}),
                ):
                    preds_by_seed = []
                    for seed in seeds:
                        rng = np.random.default_rng(1000 + seed)
                        mask = channel_mask(rng, kwargs["drop"]) if "drop" in kwargs else None

                        def apply(x, sd_seed):
                            if mask is not None:
                                idx_mask = mask if x.shape[1] == mask.size else np.tile(mask, x.shape[1] // mask.size)
                                x = x[:, idx_mask]
                            if "noise" in kwargs:
                                x = corrupt(x, noise_sd=kwargs["noise"], seed=sd_seed)
                            return x

                        xtr_c = {s: apply(x_by_subject[s], seed + 100) for s in train}
                        xte_c = {s: apply(x_by_subject[s], seed) for s in test}
                        pca_c = FT.PCATransform(F.K_LATENT).fit(concat_subjects(xtr_c, train))
                        ztr = {s: pca_c.transform(xtr_c[s]) for s in train}
                        zte = {s: pca_c.transform(xte_c[s]) for s in test}
                        _, p = select_and_fit_ridge({**ztr, **zte}, ys, train, test, alphas=(0.01, 0.1, 1.0, 10.0, 100.0))
                        preds_by_seed.append(p)
                    pred = np.mean(preds_by_seed, axis=0)
                    off = 0
                    for s in test:
                        n = len(ys[s])
                        nmse = M.normalized_mse(ys[s], pred[off : off + n], ref_var)
                        corrupted.setdefault(f"{name}_{label}", {}).setdefault(s, []).append(nmse)
                        off += n
    out = {}
    for tag, per in {**clean, **delay, **corrupted}.items():
        vals = np.array([np.mean(v) for v in per.values()])
        out[tag] = {
            "mean_nmse": float(vals.mean()),
            "ci95": list(M.bootstrap_ci(vals)),
            "n_subjects": int(len(vals)),
            "per_subject": {s: float(np.mean(v)) for s, v in per.items()},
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
    record = {"dataset": "physionet-eegmmidb", "version": "1.0.0", "delays_windows": list(DELAYS), "horizons": {}}
    for hname in ("h2_0.5s", "h4_1.0s"):
        record["horizons"][hname] = run_horizon(series, F.HORIZONS[hname])
        print(f"done {hname}")
    Path(args.out).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    for h, block in record["horizons"].items():
        for k, v in block.items():
            print(f"{h:10s} {k:22s} {v['mean_nmse']:.4f} [{v['ci95'][0]:.4f},{v['ci95'][1]:.4f}]")


if __name__ == "__main__":
    main()
