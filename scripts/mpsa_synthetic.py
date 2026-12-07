"""Synthetic ground-truth validation for context length and Markov diagnostics.

Three cohorts share one evaluation protocol:

* ``linear``  - partially observed linear Gaussian SSM (p > d, noise),
* ``switching`` - two hidden regimes with different dynamics,
* ``markov``  - fully observed linear system (negative control: current
  observation is sufficient, so extra history should not help).

For each cohort and horizon we compare contexts of 1..32 steps compressed to a
matched latent dimension, estimate latent-state recovery from the same context
features, and compute an oracle prediction from the true hidden state.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from neurobranch.mpsa import metrics as M
from neurobranch.mpsa.models import Ridge
from neurobranch.mpsa.pipeline import grouped_folds, inner_folds, outer_split
from neurobranch.mpsa.synthetic import cohort

CONTEXTS = [1, 2, 4, 8, 16, 32]
HORIZONS = [1, 4]
K = 12
T = 1200
N_SUBJECTS = 30


def history_stack(y: np.ndarray, idx: np.ndarray, length: int) -> np.ndarray:
    offsets = np.arange(length - 1, -1, -1)
    return y[idx[:, None] - offsets[None, :], :].reshape(len(idx), -1)


def fit_pca(x: np.ndarray, k: int) -> PCA:
    if len(x) > 20000:
        rng = np.random.default_rng(0)
        x = x[rng.choice(len(x), 20000, replace=False)]
    return PCA(n_components=k, svd_solver="randomized", random_state=0).fit(x)


def select_alpha(xtr, ytr, alphas=(0.01, 0.1, 1.0, 10.0)) -> float:
    """Pick alpha on a contiguous 75/25 split of the *training* subjects only."""
    cut = max(1, int(0.75 * len(xtr)))
    best, best_score = alphas[0], np.inf
    for a in alphas:
        model = Ridge(alpha=a).fit(xtr[:cut], ytr[:cut])
        s = float(np.mean((model.predict(xtr[cut:]) - ytr[cut:]) ** 2))
        if s < best_score:
            best, best_score = a, s
    return best


def run_cohort(systems: list[dict], horizon: int, out: dict, kind: str) -> None:
    units = [s["subject"] for s in systems]
    folds = grouped_folds(units, k=5, seed=20261207)
    k_eff = min(K, systems[0]["y"].shape[1])
    idx_by_subject, x_by_subject = {}, {}
    for s in systems:
        y = s["y"]
        idx = np.arange(32, y.shape[0] - horizon)
        idx_by_subject[s["subject"]] = idx
        x_by_subject[s["subject"]] = y
    results = {f"L{L}": {} for L in CONTEXTS}
    recovery = {"L1": {}, "L32": {}, "raw_L32": {}}
    oracle = {}
    for fold in range(5):
        train, test = outer_split(folds, fold)
        ref_var = float(np.mean([np.var(systems[units.index(s)]["y"], axis=0).mean() for s in train]))
        for L in CONTEXTS:
            raw = {s: history_stack(x_by_subject[s], idx_by_subject[s], L) for s in units}
            pca = fit_pca(np.concatenate([raw[s] for s in train]), k_eff)
            z = {s: pca.transform(raw[s]) for s in units}
            ztr = np.concatenate([z[s] for s in train])
            ytr = np.concatenate([x_by_subject[s][idx_by_subject[s] + horizon] for s in train])
            alpha = select_alpha(ztr, ytr)
            model = Ridge(alpha=alpha).fit(ztr, ytr)
            for s in test:
                pred = model.predict(z[s])
                target = x_by_subject[s][idx_by_subject[s] + horizon]
                results[f"L{L}"].setdefault(s, []).append(M.normalized_mse(target, pred, ref_var))
        # Capacity controls: raw (uncompressed) contexts and a larger latent for L=32.
        for tag, L in (("raw_L1", 1), ("raw_L32", 32)):
            raw = {s: history_stack(x_by_subject[s], idx_by_subject[s], L) for s in units}
            xtr = {s: raw[s] for s in train}
            ytr_all = {s: x_by_subject[s][idx_by_subject[s] + horizon] for s in train}
            cut = max(1, int(0.75 * len(train)))
            best_alpha, best_score = 0.1, np.inf
            for a in (0.1, 1.0, 10.0, 100.0):
                model = Ridge(alpha=a).fit(
                    np.concatenate([xtr[s] for s in train[:cut]]),
                    np.concatenate([ytr_all[s] for s in train[:cut]]),
                )
                score = float(np.mean((model.predict(np.concatenate([xtr[s] for s in train[cut:]]))
                                       - np.concatenate([ytr_all[s] for s in train[cut:]])) ** 2))
                if score < best_score:
                    best_alpha, best_score = a, score
            model = Ridge(alpha=best_alpha).fit(
                np.concatenate([xtr[s] for s in train]), np.concatenate([ytr_all[s] for s in train])
            )
            for s in test:
                pred = model.predict(raw[s])
                target = x_by_subject[s][idx_by_subject[s] + horizon]
                results.setdefault(tag, {}).setdefault(s, []).append(M.normalized_mse(target, pred, ref_var))
        pca32 = fit_pca(np.concatenate([history_stack(x_by_subject[s], idx_by_subject[s], 32) for s in train]), 32)
        z32 = {s: pca32.transform(history_stack(x_by_subject[s], idx_by_subject[s], 32)) for s in units}
        ztr = np.concatenate([z32[s] for s in train])
        ytr = np.concatenate([x_by_subject[s][idx_by_subject[s] + horizon] for s in train])
        model = Ridge(alpha=select_alpha(ztr, ytr)).fit(ztr, ytr)
        for s in test:
            pred = model.predict(z32[s])
            target = x_by_subject[s][idx_by_subject[s] + horizon]
            results.setdefault("pca32_L32", {}).setdefault(s, []).append(M.normalized_mse(target, pred, ref_var))
        # Latent recovery: predict x_t (not x_{t+h}) from contexts of length 1 and 32,
        # including an uncompressed control that shows whether information is present
        # or lost by the PCA compression itself.
        for tag, L in (("L1", 1), ("L32", 32), ("raw_L32", 32)):
            raw = {s: history_stack(x_by_subject[s], idx_by_subject[s], L) for s in units}
            if tag.startswith("raw"):
                z = raw
            else:
                pca = fit_pca(np.concatenate([raw[s] for s in train]), k_eff)
                z = {s: pca.transform(raw[s]) for s in units}
            latent = {s: systems[units.index(s)]["x"][idx_by_subject[s]] for s in units}
            model = Ridge(alpha=1.0).fit(np.concatenate([z[s] for s in train]), np.concatenate([latent[s] for s in train]))
            for s in test:
                pred = model.predict(z[s])
                truth = latent[s]
                ss_res = np.sum((truth - pred) ** 2)
                ss_tot = np.sum((truth - truth.mean(axis=0)) ** 2)
                recovery[tag].setdefault(s, []).append(float(1 - ss_res / ss_tot))
        # Oracle: predict E[y_{t+h} | x_t] using the true system matrices.
        for s in test:
            sysm = systems[units.index(s)]
            a_pow = np.linalg.matrix_power(sysm["A"], horizon) if sysm["A"].ndim == 2 else None
            if a_pow is None:
                continue
            pred = sysm["x"][idx_by_subject[s]] @ (a_pow.T @ sysm["C"].T)
            target = x_by_subject[s][idx_by_subject[s] + horizon]
            oracle.setdefault(s, []).append(M.normalized_mse(target, pred, ref_var))
    out[kind][f"h{horizon}"] = {
        name: {
            "mean_nmse": float(np.mean([np.mean(v) for v in per.values()])),
            "ci95": list(M.bootstrap_ci(np.array([np.mean(v) for v in per.values()]))),
            "n_subjects": len(per),
            "per_subject": {s: float(np.mean(v)) for s, v in per.items()},
        }
        for name, per in results.items()
    }
    out[kind][f"h{horizon}"]["latent_recovery"] = {
        tag: {
            "mean_r2": float(np.mean([np.mean(v) for v in per.values()])),
            "ci95": list(M.bootstrap_ci(np.array([np.mean(v) for v in per.values()]))),
        }
        for tag, per in recovery.items()
    }
    if oracle:
        out[kind][f"h{horizon}"]["oracle"] = {
            "mean_nmse": float(np.mean([np.mean(v) for v in oracle.values()])),
            "n_subjects": len(oracle),
        }
    else:
        out[kind][f"h{horizon}"]["oracle"] = {"mean_nmse": None, "note": "regime-switching system has no single A"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--subjects", type=int, default=N_SUBJECTS)
    ap.add_argument("--steps", type=int, default=T)
    args = ap.parse_args()

    out: dict = {"k_latent": K, "contexts": CONTEXTS, "horizons": HORIZONS, "n_steps": args.steps}
    for kind in ("linear", "switching", "markov"):
        systems = cohort(kind, args.subjects, args.steps, seed=20261207)
        out[kind] = {"n_subjects": len(systems)}
        for h in HORIZONS:
            run_cohort(systems, h, out, kind)
            print(f"done {kind} h{h}")

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
