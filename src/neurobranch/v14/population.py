"""Population-information mechanism probe with matched-capacity negative controls.

This is an independent linear probe, not an official POCO reproduction.  It is
designed to isolate aligned cross-neuron history from capacity and marginal
feature statistics.
"""

from __future__ import annotations

import numpy as np

from .data import Windows


def _fit_predict(X, Y, Xt, alpha=10.0):
    X = np.asarray(X, float); Y = np.asarray(Y, float); Xt = np.asarray(Xt, float)
    xm, xs = X.mean(0), X.std(0) + 1e-8
    ym = Y.mean(0)
    Xs = (X - xm) / xs
    Xts = (Xt - xm) / xs
    W = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(Xs.shape[1]), Xs.T @ (Y - ym))
    return Xts @ W + ym, W


class LocalLinear:
    """P0: target-neuron history only, one model per target neuron."""
    name = "P0 local target history"
    def __init__(self, alpha=10.0):
        self.alpha = alpha; self.models = []
    def fit(self, train: Windows):
        self.models = []
        C = train.x.shape[1]
        for n in range(train.x.shape[2]):
            X = train.x[:, :, n].reshape(len(train.x), C)
            Y = train.y[:, :, n]
            _, W = _fit_predict(X, Y, X, self.alpha)
            self.models.append((W, X.mean(0), X.std(0) + 1e-8, Y.mean(0)))
        self.params = int(train.x.shape[2] * (C * train.y.shape[1] + train.y.shape[1]))
        return self
    def predict(self, test: Windows):
        H, N = test.y.shape[1], test.y.shape[2]
        out = np.empty((len(test.x), H, N))
        for n, (W, xm, xs, ym) in enumerate(self.models):
            X = (test.x[:, :, n] - xm) / xs
            out[:, :, n] = X @ W + ym
        return out


class SharedLocal:
    """P1: shared local coefficients across neurons."""
    name = "P1 shared local"
    def __init__(self, alpha=10.0):
        self.alpha = alpha; self.s = None
    def fit(self, train: Windows):
        C, N = train.x.shape[1], train.x.shape[2]
        X = np.concatenate([train.x[:, :, n].reshape(len(train.x), C) for n in range(N)])
        Y = np.concatenate([train.y[:, :, n] for n in range(N)])
        _, self.W = _fit_predict(X, Y, X, self.alpha)
        self.s = (X.mean(0), X.std(0) + 1e-8, Y.mean(0))
        self.params = int(X.shape[1] * Y.shape[1] + Y.shape[1])
        return self
    def predict(self, test: Windows):
        H, N = test.y.shape[1], test.y.shape[2]
        W, xm, xs, ym = self.W, *self.s
        out = np.empty((len(test.x), H, N))
        for n in range(N):
            out[:, :, n] = ((test.x[:, :, n] - xm) / xs) @ W + ym
        return out


class PopulationLinear:
    """P2/P3/P4: population context + target identity -> target future.

    Parameters: (C*N + N_target) * H + H; matched to P0's total local capacity.
    """
    name = "P2 aligned population"
    def __init__(self, mode="aligned", alpha=10.0, seed=20261206):
        self.mode = mode; self.alpha = alpha; self.seed = seed
        self.name = {"aligned": "P2 aligned population", "misaligned": "P3 misaligned population",
                     "noise": "P4 capacity-matched noise"}[mode]
        self.s = None; self.W = None
    def _features(self, w: Windows, train: bool):
        n, C, N = w.x.shape
        target = w.x  # [n,C,N]
        if self.mode == "aligned" or train and self.mode == "aligned":
            other = target
        elif self.mode == "misaligned":
            rng = np.random.default_rng(self.seed + (0 if train else 1))
            perm = rng.permutation(n)
            other = target[perm].copy()
        elif self.mode == "noise":
            rng = np.random.default_rng(self.seed + (100 if train else 101))
            other = rng.normal(size=target.shape)
            if train:
                self.noise_stats = (other.mean((0, 1)), other.std((0, 1)) + 1e-8)
            other = other * self.noise_stats[1] + self.noise_stats[0]
        else:
            other = target
        # Keep target neuron's own history intact in all modes.
        rows, ys, tids = [], [], []
        for k in range(N):
            f = other.reshape(n, C * N).copy()
            f[:, k * C:(k + 1) * C] = target[:, :, k]
            oh = np.zeros((n, N)); oh[:, k] = 1.0
            rows.append(np.concatenate([f, oh], axis=1))
            ys.append(w.y[:, :, k])
            tids.extend([k] * n)
        return rows, ys, np.asarray(tids)
    def fit(self, train: Windows):
        rows, ys, _ = self._features(train, True)
        X = np.vstack(rows); Y = np.vstack(ys)
        self.W = _fit_predict(X, Y, X, self.alpha)[1]
        self.s = (X.mean(0), X.std(0) + 1e-8, Y.mean(0))
        self.params = int(X.shape[1] * Y.shape[1] + Y.shape[1])
        return self
    def predict(self, test: Windows):
        rows, _, _ = self._features(test, False)
        W, xm, xs, ym = self.W, *self.s
        n = len(test.x); H = test.y.shape[1]; N = test.x.shape[2]
        out = np.empty((n, H, N))
        for k, row in enumerate(rows):
            out[:, :, k] = ((row - xm) / xs) @ W + ym
        return out
