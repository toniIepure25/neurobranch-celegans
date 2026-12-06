"""Small, inspectable V15 local forecasters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from neurobranch.v14.data import Split, segment as v14_segment
from neurobranch.v14.models import AR3, RidgeNLinear, TorchMLP
from neurobranch.v15.data import Windows, v14_full_windows
from neurobranch.v15.features import feature_tensor


def _ridge(X, Y, alpha: float):
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    xm, xs = X.mean(0), X.std(0) + 1e-8
    ym = Y.mean(0)
    Xs = (X - xm) / xs
    A = Xs.T @ Xs + float(alpha) * np.eye(Xs.shape[1])
    W = np.linalg.solve(A, Xs.T @ (Y - ym))
    return W, xm, xs, ym


class Persistence:
    name = "A0 persistence"
    params = 0
    def fit(self, train: Windows, split: Split | None = None):
        return self
    def predict(self, test: Windows) -> np.ndarray:
        return np.repeat(test.x[:, -1:, :], test.y.shape[1], axis=1)


class FrozenNLinear:
    """V14 E1 coefficients; exact replay from the frozen archive."""
    name = "A4 frozen V14 NLinear"
    def __init__(self, path: str | Path):
        self.path = Path(path); self.params = 784
    def fit(self, train: Windows, split: Split | None = None):
        z = np.load(self.path)
        m = RidgeNLinear()
        m.W = z["e1_W"]; m.xm = z["e1_xm"]; m.xs = z["e1_xs"]; m.ym = z["e1_ym"]
        self.m = m
        return self
    def predict(self, test: Windows):
        if test.y.shape[1] != 16:
            raise ValueError("frozen V14 NLinear has H=16 coefficients")
        return self.m.predict(test)


class FrozenAR3:
    name = "A1 frozen V14 AR(3)"
    params = 92
    def __init__(self, path: str | Path):
        self.path = Path(path)
    def fit(self, train: Windows, split: Split | None = None):
        z = np.load(self.path)
        self.m = AR3()
        self.m.models = [(z["ar_coef"][i], z["ar_mu"][i], z["ar_sd"][i], z["ar_bias"][i])
                         for i in range(len(z["ar_coef"]))]
        return self
    def predict(self, test: Windows):
        return self.m.predict(test)


class DirectRidge:
    """Direct multi-horizon linear map from causal features to future differences.

    modes:
      shared          one W across all 23 neurons (own-neuron history only)
      per_neuron      independent W_i
      shared_intercept shared W plus per-neuron H-vector intercept
      partial         shared W plus per-neuron ridge deviation
    """
    def __init__(self, mode: str = "shared", feature: str = "raw", alpha: float = 1.0,
                 partial_lam: float = 10.0):
        self.mode = mode; self.feature = feature; self.alpha = alpha; self.partial_lam = partial_lam
        self.params = 0; self.name = f"Direct[{mode},{feature}]"
    def fit(self, train: Windows, split: Split | None = None):
        F = feature_tensor(train.x, self.feature)          # [n,F,N]
        last = train.x[:, -1:, :]
        Y = (train.y - last).transpose(0, 2, 1).reshape(-1, train.y.shape[1])  # [n*N,H]
        n, f, N = F.shape
        X = F.transpose(0, 2, 1).reshape(-1, f)
        if self.mode in ("shared", "shared_intercept", "partial"):
            self.W, self.xm, self.xs, self.ym = _ridge(X, Y, self.alpha)
            self.params = f * Y.shape[1] + Y.shape[1]
            self.b = None
            if self.mode == "shared_intercept":
                pred = ((X - self.xm) / self.xs) @ self.W + self.ym
                r = Y - pred
                self.b = r.reshape(n, N, -1).mean(0)       # [N,H]
                self.params += N * Y.shape[1]
            elif self.mode == "partial":
                self.Ws = []
                self.xms = []; self.xss = []; self.yms = []
                for k in range(N):
                    Xk = ((X.reshape(n, N, f)[:, k, :] - self.xm) / self.xs)
                    Yk = Y.reshape(n, N, -1)[:, k, :]
                    shared = Xk @ self.W + self.ym
                    delta_y = Yk - shared
                    A = Xk.T @ Xk + self.partial_lam * np.eye(f)
                    D = np.linalg.solve(A, Xk.T @ delta_y)
                    self.Ws.append(self.W + D)
                    self.xms.append(self.xm); self.xss.append(self.xs); self.yms.append(self.ym)
                self.params += N * f * Y.shape[1]
        elif self.mode == "per_neuron":
            self.models = []
            for k in range(N):
                Xk = F[:, :, k]
                Yk = (train.y[:, :, k] - last[:, 0, k:k + 1])
                W, xm, xs, ym = _ridge(Xk, Yk, self.alpha)
                self.models.append((W, xm, xs, ym))
            self.params = N * (f * Y.shape[1] + Y.shape[1])
        else:
            raise ValueError(self.mode)
        return self
    def predict(self, test: Windows):
        F = feature_tensor(test.x, self.feature)
        last = test.x[:, -1:, :]
        n, f, N = F.shape
        X = F.transpose(0, 2, 1).reshape(-1, f)
        H = test.y.shape[1]
        if self.mode in ("shared", "shared_intercept"):
            D = ((X - self.xm) / self.xs) @ self.W + self.ym
            D = D.reshape(n, N, H).transpose(0, 2, 1)
            if self.b is not None:
                D = D + self.b.T[None, :, :]
        elif self.mode == "partial":
            D = np.empty((n, H, N))
            for k in range(N):
                Xk = ((F[:, :, k] - self.xms[k]) / self.xss[k])
                D[:, :, k] = Xk @ self.Ws[k] + self.yms[k]
        elif self.mode == "per_neuron":
            D = np.empty((n, H, N))
            for k, (W, xm, xs, ym) in enumerate(self.models):
                D[:, :, k] = ((F[:, :, k] - xm) / xs) @ W + ym
        return D + last


class RecursiveAR:
    """Regularized per-neuron one-step AR(p), recursive H-step rollout."""
    def __init__(self, p: int = 24, alpha: float = 10.0):
        self.p = p; self.alpha = alpha; self.models = []
        self.params = 0; self.name = f"A2 recursive AR({p})"
    def fit(self, train: Windows, split: Split | None = None):
        if split is None:
            raise ValueError("RecursiveAR requires the split for one-step transitions")
        N = train.x.shape[2]
        Xs, Ys = [], []
        for rec in sorted(set(train.recordings)):
            Yr = v14_segment(split, rec)
            Xs.append(np.stack([Yr[t - self.p:t] for t in range(self.p, len(Yr))]))
            Ys.append(Yr[self.p:])
        X = np.concatenate(Xs, axis=0)   # [n,p,N]
        Y = np.concatenate(Ys, axis=0)   # [n,N]
        self.models = []
        for k in range(N):
            W, xm, xs, ym = _ridge(X[:, :, k], Y[:, k:k + 1], self.alpha)
            self.models.append((W[:, 0], xm, xs, ym[0]))
        self.params = int(N * (self.p + 1))
        return self
    def predict(self, test: Windows):
        H = test.y.shape[1]; N = test.x.shape[2]
        out = np.empty((len(test.x), H, N))
        for i, x in enumerate(test.x):
            hist = [x[-self.p:, k].copy() for k in range(N)]
            for h in range(H):
                nxt = np.empty(N)
                for k, (w, xm, xs, ym) in enumerate(self.models):
                    nxt[k] = ym + float(((hist[k] - xm) / xs) @ w)
                out[i, h] = nxt
                for k in range(N):
                    hist[k] = np.r_[hist[k][1:], nxt[k]]
        return out


class FrozenMLP:
    """Reconstructed V14 E2: frozen checkpoint weights, V14 training normalisation."""
    name = "A6 reconstructed V14 MLP"
    def __init__(self, checkpoint: str | Path):
        self.checkpoint = Path(checkpoint); self.params = 4176
    def fit(self, train: Windows, split: Split | None = None):
        if split is None:
            raise ValueError("FrozenMLP requires split for V14 training normalisation")
        full = v14_full_windows(split, split.train, 48, 16, stride=16)
        m = TorchMLP(hidden=64, epochs=50, seed=20261206).fit(full)
        import torch
        m.net.load_state_dict(torch.load(self.checkpoint))
        self.m = m
        return self
    def predict(self, test: Windows):
        if test.y.shape[1] != 16:
            raise ValueError("frozen V14 MLP has H=16 output")
        return self.m.predict(test)


__all__ = ["Persistence", "FrozenNLinear", "FrozenAR3", "DirectRidge", "RecursiveAR", "FrozenMLP"]
