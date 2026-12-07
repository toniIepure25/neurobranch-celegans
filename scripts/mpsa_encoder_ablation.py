"""Nonlinear encoder ablation at matched-ish capacity on the 4 s EEG history.

The target-aware linear projection matched PCA-64 in the previous round. This
script asks whether a small MLP on the same PCA-64 input representation can do
better than a linear read-out of that representation, i.e. whether there is
nonlinear structure the linear encoder misses.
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


def fit_mlp(xtr, ytr, xva, yva, seed=0, hidden=64, epochs=80):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(xtr.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, ytr.shape[1]))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    xt = torch.tensor(xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    xv = torch.tensor(xva, dtype=torch.float32)
    yv = torch.tensor(yva, dtype=torch.float32)
    best, best_state, patience = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 256):
            idx = perm[i : i + 256]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = float(loss_fn(model(xv), yv))
        if val < best - 1e-6:
            best, best_state, patience = val, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 10:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(xva, dtype=torch.float32)).numpy(), model


def run_horizon(series, horizon, n_components=64):
    xs, ys, _pers = F.build_arrays(series, horizon)
    raw = xs["A2c_4s"]
    subjects = sorted(ys)
    folds = grouped_folds(subjects, k=5, seed=20261207)
    out = {"linear_pca64": {}, "mlp_pca64": {}, "linear_sup32": {}}
    for fold in range(5):
        train, test = outer_split(folds, fold)
        train = [s for s in train if s in ys]
        test = [s for s in test if s in ys]
        ref_var = target_variance(ys, train)
        pca = FT.PCATransform(min(n_components, raw[train[0]].shape[1])).fit(concat_subjects(raw, train))
        x = {s: pca.transform(raw[s]) for s in subjects}

        mu = np.concatenate([x[s] for s in train]).mean(axis=0)
        sd = np.concatenate([x[s] for s in train]).std(axis=0) + 1e-8
        ym = np.concatenate([ys[s] for s in train]).mean(axis=0)
        ysd = np.concatenate([ys[s] for s in train]).std(axis=0) + 1e-8

        alpha, pred = select_and_fit_ridge(
            {s: x[s] for s in subjects}, ys, train, test, alphas=(0.01, 0.1, 1.0, 10.0, 100.0)
        )
        off = 0
        for s in test:
            n = len(ys[s])
            out["linear_pca64"].setdefault(s, []).append(M.normalized_mse(ys[s], pred[off : off + n], ref_var))
            off += n

        # Inner validation split by subject (last 20% of training subjects).
        inner_test = train[-max(2, len(train) // 5) :]
        inner_train = [s for s in train if s not in inner_test]
        xtr = np.concatenate([(x[s] - mu) / sd for s in inner_train])
        ytr = np.concatenate([(ys[s] - ym) / ysd for s in inner_train])
        xva = np.concatenate([(x[s] - mu) / sd for s in inner_test])
        yva = np.concatenate([(ys[s] - ym) / ysd for s in inner_test])
        pv, _model = fit_mlp(xtr, ytr, xva, yva)
        rmse_val = float(np.sqrt(np.mean((pv - yva) ** 2)))

        xtr_full = np.concatenate([(x[s] - mu) / sd for s in train])
        ytr_full = np.concatenate([(ys[s] - ym) / ysd for s in train])
        _, model_full = fit_mlp(xtr_full, ytr_full, xva, yva)
        preds = []
        off = 0
        for s in test:
            z = (x[s] - mu) / sd
            import torch

            with torch.no_grad():
                p = model_full(torch.tensor(z, dtype=torch.float32)).numpy()
            preds.append(p * ysd + ym)
            n = len(ys[s])
            out["mlp_pca64"].setdefault(s, []).append(M.normalized_mse(ys[s], preds[-1], ref_var))
            off += n
        out.setdefault("mlp_val_rmse", []).append(rmse_val)

        # Supervised rank-32 for reference, on the same PCA-64 input.
        xtr_all = np.concatenate([x[s] for s in train])
        ytr_all = np.concatenate([ys[s] for s in train])
        xm, ymean = xtr_all.mean(0), ytr_all.mean(0)
        u, _, _ = np.linalg.svd((xtr_all - xm).T @ (ytr_all - ymean), full_matrices=False)
        basis = u[:, :32]
        ztr = {s: (x[s] - xm) @ basis for s in train}
        zte = {s: (x[s] - xm) @ basis for s in test}
        _, pred2 = select_and_fit_ridge({**ztr, **zte}, ys, train, test, alphas=(0.01, 0.1, 1.0, 10.0, 100.0))
        off = 0
        for s in test:
            n = len(ys[s])
            out["linear_sup32"].setdefault(s, []).append(M.normalized_mse(ys[s], pred2[off : off + n], ref_var))
            off += n
    summary = {}
    for k, per in out.items():
        if k == "mlp_val_rmse":
            summary[k] = float(np.mean(per))
            continue
        vals = np.array([np.mean(v) for v in per.values()])
        summary[k] = {
            "mean_nmse": float(vals.mean()),
            "ci95": list(M.bootstrap_ci(vals)),
            "n_subjects": int(len(vals)),
            "per_subject": {s: float(np.mean(v)) for s, v in per.items()},
        }
    return summary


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
    record = {"dataset": "physionet-eegmmidb", "version": "1.0.0", "input": "PCA-64 of 4 s history", "horizons": {}}
    for hname in ("h2_0.5s", "h4_1.0s"):
        record["horizons"][hname] = run_horizon(series, F.HORIZONS[hname])
        print(f"done {hname}")
    Path(args.out).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    for h, block in record["horizons"].items():
        for k, v in block.items():
            if isinstance(v, dict):
                print(f"{h:10s} {k:16s} {v['mean_nmse']:.4f} [{v['ci95'][0]:.4f},{v['ci95'][1]:.4f}]")
            else:
                print(f"{h:10s} {k:16s} {v:.4f}")


if __name__ == "__main__":
    main()
