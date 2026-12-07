"""Frozen-artifact reconstruction for the V13-A audit.

Only the V12 *data loader* and frozen parameter arrays are used.  No production
metric, simulator or model class is imported.  The EC simulator is an independent
re-expression of the declared LGSSM sampling law.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

RAW = Path(r"D:\ComputaCenter\NeuroBranch\.research\neurobranch-v13\raw")


def load_split():
    from neurobranch.v12.data import load_baskoylu

    recs, audit = load_baskoylu()
    by = {r.recording_id: r for r in recs}
    ids = sorted(by)
    rng = np.random.default_rng(2027)
    perm = rng.permutation(len(ids))
    return by, {
        "train": sorted(ids[i] for i in perm[:16]),
        "val": sorted(ids[i] for i in perm[16:21]),
        "test": sorted(ids[i] for i in perm[21:27]),
    }, audit


def load_params(model_id: str = "M4") -> dict:
    z = np.load(RAW / "fitted_parameters.npz")
    return {
        "A": z[f"{model_id}_A"].copy(),
        "G": z[f"{model_id}_G"].copy(),
        "Q": z[f"{model_id}_Q"].copy(),
        "H": z[f"{model_id}_H"].copy(),
        "R": z[f"{model_id}_R"].copy(),
        "offset": z[f"{model_id}_offset"].copy(),
    }


def ec_initial_state(prefix: np.ndarray) -> np.ndarray:
    y = np.asarray(prefix, float)
    return np.r_[y[-1], y[-1] - y[-2], 1.0]


def simulate_ec(params: dict, prefix: np.ndarray, horizon: int, n: int, seed: int) -> np.ndarray:
    """Independent re-expression of the declared EC simulator, exact RNG order."""
    A = np.asarray(params["A"], float)
    G = np.asarray(params["G"], float)
    Q = np.asarray(params["Q"], float)
    H = np.asarray(params["H"], float)
    R = np.asarray(params["R"], float)
    offset = np.asarray(params["offset"], float).reshape(-1)
    q_state = G @ Q @ G.T
    rng = np.random.default_rng(seed)
    x0 = ec_initial_state(prefix)
    X = np.tile(x0[None, :], (n, 1))
    X[:, -1] = 1.0

    def draw(cov: np.ndarray) -> np.ndarray:
        ev, V = np.linalg.eigh(0.5 * (cov + cov.T))
        L = V * np.sqrt(np.maximum(ev, 0.0))[None, :]
        return rng.normal(size=(n, cov.shape[0])) @ L.T

    out = np.empty((n, horizon, H.shape[0]))
    for k in range(horizon):
        X = X @ A.T
        X = X + draw(q_state)
        X[:, -1] = 1.0
        y = X @ H.T + offset
        if np.any(R):
            y = y + draw(R)
        out[:, k, :] = y
    return out

