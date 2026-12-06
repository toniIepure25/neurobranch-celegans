"""Deterministic V14 forecasters with explicit, inspectable definitions."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .data import Split, Windows, segment


def _ridge(X: np.ndarray, Y: np.ndarray, Xt: np.ndarray, alpha: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Ridge with intercept; returns predictions and coefficient matrix."""
    X = np.asarray(X, float); Y = np.asarray(Y, float); Xt = np.asarray(Xt, float)
    xm, xs = X.mean(0), X.std(0) + 1e-8
    ym = Y.mean(0)
    Xs = (X - xm) / xs
    Xts = (Xt - xm) / xs
    A = Xs.T @ Xs + alpha * np.eye(Xs.shape[1])
    W = np.linalg.solve(A, Xs.T @ (Y - ym))
    return Xts @ W + ym, W


class Persistence:
    name = "E0/N0 persistence"
    information = "last observed frame repeated"
    def fit(self, train: Windows):
        return self
    def predict(self, test: Windows) -> np.ndarray:
        return np.repeat(test.x[:, -1:, :], test.y.shape[1], axis=1)


class RidgeNLinear:
    """Shared normalization-linear map: context difference -> horizon difference."""
    name = "E1 NLinear"
    information = "target history only; shared channel parameters"
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha; self.W = None; self.params = 0
    def fit(self, train: Windows):
        C, N = train.x.shape[1], train.x.shape[2]; H = train.y.shape[1]
        last = train.x[:, -1:, :]
        X = (train.x - last).transpose(0, 2, 1).reshape(-1, C)
        # Rows are window x neuron; targets are that neuron's H future values.
        Y = (train.y - last).transpose(0, 2, 1).reshape(-1, H)
        _, self.W = _ridge(X, Y, X, self.alpha)
        self.xm, self.xs, self.ym = X.mean(0), X.std(0) + 1e-8, Y.mean(0)
        self.params = int(C * H + H)
        return self
    def predict(self, test: Windows) -> np.ndarray:
        C, H, N = test.x.shape[1], test.y.shape[1], test.x.shape[2]
        last = test.x[:, -1:, :]
        X = (test.x - last).transpose(0, 2, 1).reshape(-1, C)
        P = ((X - self.xm) / self.xs) @ self.W + self.ym
        return P.reshape(len(test.x), N, H).transpose(0, 2, 1) + last


class TorchMLP:
    """Small shared MLP baseline: 48 -> 64 -> horizon, one hidden layer."""
    name = "E2 MLP"
    information = "target history only; shared channel parameters"
    def __init__(self, hidden: int = 64, epochs: int = 30, seed: int = 20261206, lr: float = 1e-3):
        self.hidden = hidden; self.epochs = epochs; self.seed = seed; self.lr = lr
        self.xm = self.xs = self.ym = self.ys = None; self.net = None; self.params = 0
    def fit(self, train: Windows):
        import torch
        torch.manual_seed(self.seed)
        C, H, N = train.x.shape[1], train.y.shape[1], train.x.shape[2]
        last = train.x[:, -1:, :]
        X = (train.x - last).transpose(0, 2, 1).reshape(-1, C)
        Y = (train.y - last).transpose(0, 2, 1).reshape(-1, H)
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-8
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-8
        Xs = torch.tensor((X - self.xm) / self.xs, dtype=torch.float32)
        Ys = torch.tensor((Y - self.ym) / self.ys, dtype=torch.float32)
        self.net = torch.nn.Sequential(torch.nn.Linear(C, self.hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(self.hidden, H))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        lossf = torch.nn.MSELoss()
        n = len(Xs); rng = np.random.default_rng(self.seed)
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, 512):
                idx = torch.tensor(order[start:start + 512], dtype=torch.long)
                opt.zero_grad()
                loss = lossf(self.net(Xs[idx]), Ys[idx])
                loss.backward(); opt.step()
        self.params = int(C * self.hidden + self.hidden + self.hidden * H + H)
        return self
    def predict(self, test: Windows) -> np.ndarray:
        import torch
        C, H, N = test.x.shape[1], test.y.shape[1], test.x.shape[2]
        last = test.x[:, -1:, :]
        X = ((test.x - last).transpose(0, 2, 1).reshape(-1, C) - self.xm) / self.xs
        with torch.no_grad():
            P = self.net(torch.tensor(X, dtype=torch.float32)).numpy()
        return (P * self.ys + self.ym).reshape(len(test.x), N, H).transpose(0, 2, 1) + last


class AR3:
    """Shared per-neuron AR(3), fitted on one-step transitions, recursive rollout."""
    name = "N1 local AR(3)"
    information = "target history only; per-neuron coefficients; recursive"
    def __init__(self, alpha: float = 100.0):
        self.alpha = alpha; self.models = []; self.params = 0
    def fit(self, train: Windows, split: Split):
        self.models = []
        for n in range(train.x.shape[2]):
            X, Y = [], []
            for rec in train.recordings:
                Yr = segment(split, rec)
                for t in range(3, len(Yr)):
                    X.append([Yr[t - 1, n], Yr[t - 2, n], Yr[t - 3, n]])
                    Y.append([Yr[t, n]])
            X = np.asarray(X); Y = np.asarray(Y)
            _, W = _ridge(X, Y, X, self.alpha)
            self.models.append((W[:, 0], X.mean(0), X.std(0) + 1e-8, Y.mean(0)))
        self.params = int(train.x.shape[2] * 4)
        return self
    def predict(self, test: Windows) -> np.ndarray:
        H, N = test.y.shape[1], test.y.shape[2]
        out = np.empty((len(test.x), H, N))
        for i, x in enumerate(test.x):
            hist = [x[-3].copy(), x[-2].copy(), x[-1].copy()]
            for k in range(H):
                nxt = np.array([
                    self.models[n][3][0]
                    + self.models[n][0][0] * ((hist[-1][n] - self.models[n][1][0]) / self.models[n][2][0])
                    + self.models[n][0][1] * ((hist[-2][n] - self.models[n][1][1]) / self.models[n][2][1])
                    + self.models[n][0][2] * ((hist[-3][n] - self.models[n][1][2]) / self.models[n][2][2])
                    for n in range(N)
                ])
                out[i, k] = nxt
                hist = [hist[1], hist[2], nxt]
        return out


class VAR1:
    """Regularized population VAR(1), recursive rollout."""
    name = "N3 population VAR(1)"
    information = "all-neuron current state; recursive"
    def __init__(self, alpha: float = 1000.0):
        self.alpha = alpha; self.W = None; self.params = 0
    def fit(self, train: Windows, split: Split):
        X, Y = [], []
        for rec in train.recordings:
            Yr = segment(split, rec)
            X.append(Yr[:-1]); Y.append(Yr[1:])
        X = np.vstack(X); Y = np.vstack(Y)
        _, self.W = _ridge(X, Y, X, self.alpha)
        self.xm = X.mean(0); self.xs = X.std(0) + 1e-8
        rho = float(np.max(np.abs(np.linalg.eigvals(self.W))))
        if rho >= 0.99:
            self.W = self.W * (0.98 / rho)
        self.ym = Y.mean(0)
        self.params = int(X.shape[1] * Y.shape[1] + Y.shape[1])
        return self
    def predict(self, test: Windows) -> np.ndarray:
        H = test.y.shape[1]
        out = np.empty((len(test.x), H, test.x.shape[2]))
        for i, x in enumerate(test.x):
            cur = x[-1].copy()
            for k in range(H):
                cur = self.ym + self.W.T @ ((cur - self.xm) / self.xs)
                out[i, k] = cur
        return out


class M4Law:
    """V13 M4/M5 conditional mean from frozen fitted parameters; EC prefix state."""
    name = "N6 M4"
    information = "EC prefix (last 2 frames); frozen global parameters; causal"
    def __init__(self, model_id: str = "M4"):
        self.model_id = model_id; self.name = f"N{6 if model_id == 'M4' else 7} {model_id}"
        self.p = None; self.params = 0
    def fit(self, train: Windows):
        from neurobranch.metric_audit.reconstruct import load_params
        self.p = load_params(self.model_id)
        self.params = int(sum(np.asarray(self.p[k]).size for k in ("A", "G", "Q", "H", "R", "offset")))
        return self
    def predict(self, test: Windows, split: Split) -> np.ndarray:
        from neurobranch.metric_audit.reference import joint_law
        H = test.y.shape[1]
        out = np.empty((len(test.x), H, test.x.shape[2]))
        for i, (rec, origin) in enumerate(zip(test.recordings, test.origins)):
            Y = segment(split, rec)
            t = int(origin)
            law = joint_law(self.p["A"], self.p["G"], self.p["Q"], np.zeros((47, 47)), self.p["H"],
                            self.p["R"], self.p["offset"], np.r_[Y[t - 1], Y[t - 1] - Y[t - 2], 1.0], H)
            out[i] = law.means
        return out
