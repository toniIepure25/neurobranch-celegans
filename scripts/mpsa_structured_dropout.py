"""Structured observation loss: contiguous channel blocks and all-but-one band.

Random dropout barely moved the error in the previous round. This script asks
where the insensitivity breaks by removing anatomically contiguous channel
blocks, and by removing four of the five frequency bands entirely.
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

N_CH = 64
N_BANDS = 5
BLOCKS = {"frontal_0_15": list(range(0, 16)), "central_16_31": list(range(16, 32)), "parietal_32_47": list(range(32, 48)), "occipital_48_63": list(range(48, 64))}


def mask_from_channels(channels):
    keep = np.zeros(N_CH * N_BANDS, dtype=bool)
    for b in range(N_BANDS):
        for c in range(N_CH):
            if c not in channels:
                keep[b * N_CH + c] = True
    return keep


def mask_from_bands(keep_bands):
    m = np.zeros(N_CH * N_BANDS, dtype=bool)
    for b in keep_bands:
        m[b * N_CH : (b + 1) * N_CH] = True
    return m


def run_horizon(series, horizon):
    xs, ys, _pers = F.build_arrays(series, horizon)
    subjects = sorted(ys)
    folds = grouped_folds(subjects, k=5, seed=20261207)
    results = {}
    for fold in range(5):
        train, test = outer_split(folds, fold)
        train = [s for s in train if s in ys]
        test = [s for s in test if s in ys]
        ref_var = target_variance(ys, train)
        for name in ("A0_current", "A2c_4s"):
            raw = xs[name]
            conditions = {"clean": None}
            for label, chans in BLOCKS.items():
                conditions[f"drop_{label}"] = mask_from_channels(chans)
            for b, (band_name, _band) in enumerate(FT.BANDS.items()):
                conditions[f"band_only_{band_name}"] = mask_from_bands([b])
            for label, mask in conditions.items():
                width = raw[train[0]].shape[1]
                full = None if mask is None else np.tile(mask, width // mask.size)
                xtr = {s: raw[s] if full is None else raw[s][:, full] for s in train}
                xte = {s: raw[s] if full is None else raw[s][:, full] for s in test}
                pca = FT.PCATransform(min(F.K_LATENT, next(iter(xtr.values())).shape[1])).fit(concat_subjects(xtr, train))
                ztr = {s: pca.transform(xtr[s]) for s in train}
                zte = {s: pca.transform(xte[s]) for s in test}
                _, pred = select_and_fit_ridge({**ztr, **zte}, ys, train, test, alphas=(0.01, 0.1, 1.0, 10.0, 100.0))
                off = 0
                for s in test:
                    n = len(ys[s])
                    results.setdefault(f"{name}|{label}", {}).setdefault(s, []).append(
                        M.normalized_mse(ys[s], pred[off : off + n], ref_var)
                    )
                    off += n
    out = {}
    for tag, per in results.items():
        vals = np.array([np.mean(v) for v in per.values()])
        out[tag] = {"mean_nmse": float(vals.mean()), "ci95": list(M.bootstrap_ci(vals)), "n_subjects": int(len(vals))}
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
    record = {"dataset": "physionet-eegmmidb", "version": "1.0.0", "horizons": {}}
    for hname in ("h2_0.5s", "h4_1.0s"):
        record["horizons"][hname] = run_horizon(series, F.HORIZONS[hname])
        print("done", hname)
    Path(args.out).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    for h, block in record["horizons"].items():
        for k, v in sorted(block.items(), key=lambda kv: kv[1]["mean_nmse"]):
            print(f"{h:10s} {k:34s} {v['mean_nmse']:.4f}")


if __name__ == "__main__":
    main()
