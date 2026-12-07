"""V10 predictive covariance calibration."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CovarianceCalibrator:
    base: object
    alphas: list
    L: int = 8
    name: str = 'C1_calibrated'
    meta: dict = field(default_factory=dict)

    def predict(self, Y, U, t, K, L=None):
        out = self.base.predict(Y, U, t, K, L)
        covs = [float(self.alphas[min(k, len(self.alphas) - 1)]) * np.asarray(c) for k, c in enumerate(out['cov'])]
        return {'mean': out['mean'], 'cov': np.array(covs)}


def fit_alphas(base, Y, U, K=5, L=8, bounds=(0.8, 1.25), grid=None):
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), -1)
    L = getattr(base, 'L', L)
    rows = range(L - 1, len(Y) - K - 1)
    errs = [[] for _ in range(K)]; covs = [[] for _ in range(K)]
    for t in rows:
        out = base.predict(Y, U, t, K, L)
        for k in range(K):
            errs[k].append(out['mean'][k] - Y[t + k + 1])
            covs[k].append(np.asarray(out['cov'][k]))
    grid = np.linspace(*bounds, 46) if grid is None else np.asarray(grid)
    alphas = []
    for k in range(K):
        E = np.array(errs[k]); S = np.array(covs[k]); m = E.shape[1]
        best = (np.inf, 1.0)
        for a in grid:
            nll = 0.0
            for e, s in zip(E, S):
                C = a * s + 1e-10 * np.eye(m)
                sign, logdet = np.linalg.slogdet(C)
                nll += 0.5 * (m * np.log(2 * np.pi) + logdet + e @ np.linalg.solve(C, e))
            if nll < best[0]:
                best = (nll, float(a))
        alphas.append(best[1])
    return CovarianceCalibrator(base, alphas, L=L, meta={'alphas': alphas, 'bounds': bounds})
