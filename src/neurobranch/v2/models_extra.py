"""Additional V2 model family: M12-M18.

Kept in a separate module so that the original twelve registered models and their
already-reported numbers stay bit-identical. `models.build` imports this module lazily.

* M12 mixture-of-experts VAR (switching linear dynamics, soft responsibilities from a
  Gaussian gate on the observed state) - targets the S3 switching system.
* M13 Koopman-lifted linear dynamics (MLP lift, linear transition, linear decoder).
* M14 temporal-convolution direct multi-horizon head.
* M15 deep ensemble of the reduced HSD core (mixture-of-Gaussians predictive moments).
* M16 per-neuron AR(2) with no cross-neuron coupling.
* M17 latent switching linear dynamics (rSLDS-lite) in a PCA latent space.
* M18 kernel ridge regression with an RBF kernel, direct multi-horizon heads.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from neurobranch.v2.models import (
    Forecaster,
    _HSDWrapper,
    _TorchBase,
    _ridge,
    torch_zero,
)


def _torch():
    import torch

    return torch


# --------------------------------------------------------------------------------------
# M12: switching linear dynamics with a Gaussian gate
# --------------------------------------------------------------------------------------


@dataclass
class MixtureOfExpertsVAR(Forecaster):
    """Soft switching between K VAR(1) experts; the gate is a Gaussian on the state."""

    name: str = "M12"
    family: str = "linear-switching"
    task: str = "recursive"
    n_experts: int = 3
    em_iters: int = 6
    ridge: float = 1.0
    lookback: int = 16
    config: dict = field(default_factory=dict)

    def fit(self, sequences, horizons, seed=0):
        n = sequences[0].shape[1]
        self._n = n
        xs, ys = [], []
        for arr in sequences:
            xs.append(arr[:-1])
            ys.append(arr[1:])
        x = np.concatenate(xs).astype(np.float64)
        y = np.concatenate(ys).astype(np.float64)
        k = int(self.n_experts)
        rng = np.random.default_rng(seed)
        resp = rng.random((x.shape[0], k)) + 0.1
        resp /= resp.sum(axis=1, keepdims=True)
        aug = np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)
        self._W = []
        self._centroids = []
        for _ in range(max(int(self.em_iters), 1)):
            weights = resp
            experts, centroids = [], []
            for j in range(k):
                w = weights[:, j : j + 1]
                sw = np.sqrt(w)
                experts.append(_ridge(aug * sw, y * sw, self.ridge))
                centroids.append((x * w).sum(0) / max(w.sum(), 1e-9))
            self._W = experts
            self._centroids = np.stack(centroids)
            # gate: softmax over -||x - c_j||^2 / (2 sigma^2), sigma from the data scale
            d2 = ((x[:, None, :] - self._centroids[None, :, :]) ** 2).sum(-1)
            sigma2 = max(float(np.median(d2)), 1e-6)
            logits = -d2 / (2.0 * sigma2)
            logits -= logits.max(axis=1, keepdims=True)
            resp = np.exp(logits)
            resp /= resp.sum(axis=1, keepdims=True)
        self._fit_variance(sequences, horizons)
        return self

    def _responsibilities(self, state: np.ndarray) -> np.ndarray:
        d2 = ((state[:, None, :] - self._centroids[None, :, :]) ** 2).sum(-1)
        sigma2 = max(float(np.median(d2)), 1e-6)
        logits = -d2 / (2.0 * sigma2)
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        return w / w.sum(axis=1, keepdims=True)

    def _rollout(self, last: np.ndarray, steps: int) -> np.ndarray:
        out = np.empty((last.shape[0], steps, last.shape[1]), dtype=np.float64)
        state = np.array(last, dtype=np.float64, copy=True)
        for t in range(steps):
            w = self._responsibilities(state)  # [B, K]
            aug = np.concatenate([state, np.ones((state.shape[0], 1))], axis=1)
            preds = np.stack([aug @ Wj for Wj in self._W], axis=1)  # [B, K, N]
            state = (w[..., None] * preds).sum(axis=1)
            out[:, t] = state
        return out

    def predict(self, past, horizon):
        last = np.asarray(past[:, -1, :], dtype=np.float64)
        mean = self._rollout(last, int(horizon))[:, -1]
        return mean.astype(np.float32), np.full_like(mean, self._sigma_[horizon], dtype=np.float32)

    def _fit_variance(self, sequences, horizons):
        self._sigma_ = {}
        for h in horizons:
            resid = []
            for arr in sequences:
                arr = np.asarray(arr, dtype=np.float64)
                t = int(h)
                while t < arr.shape[0]:
                    if t >= 1:
                        pred = self._rollout(arr[max(0, t - 1) : t], int(h))[:, -1]
                        resid.append(arr[t] - pred[0])
                    t += max(int(h), 1) + 1
            r = np.concatenate(resid) if resid else np.zeros(self._n)
            self._sigma_[h] = float(np.sqrt(np.mean(r**2)) + 1e-6)

    def n_parameters(self) -> int:
        if not hasattr(self, "_W"):
            return 0
        return int(len(self._W) * (self._n + 1) * self._n + np.size(self._centroids))


# --------------------------------------------------------------------------------------
# M13: Koopman lift with linear dynamics
# --------------------------------------------------------------------------------------


@dataclass
class KoopmanLift(_TorchBase):
    name: str = "M13"
    family: str = "neural"
    task: str = "recursive"
    lift_dim: int = 32
    config: dict = field(default_factory=dict)

    def _build(self):
        torch = _torch()
        from torch import nn

        n, hidden, d = self._n, self.hidden, self.lift_dim

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(n, hidden, batch_first=True)
                self.lift = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, d))
                self.trans = nn.Linear(d, d)
                self.dec = nn.Linear(d, n)

            def forward(self, x, steps):
                _, h = self.gru(x)
                z = self.lift(h[-1])
                zs = []
                for _ in range(steps):
                    z = self.trans(z)
                    zs.append(z)
                zs = torch.stack(zs, dim=1)
                return self.dec(zs), zs

        return Net(), self._head(self.lift_dim)

    def _forward(self, model, head, x, steps):
        dec, zs = model(x, steps)
        mean, log_var = {}, {}
        for i, h in enumerate(tuple(self._horizons)):
            mean[h] = dec[:, i]
            log_var[h] = head(zs[:, i]).clamp(-8, 4)
        return mean, log_var, torch_zero()


# --------------------------------------------------------------------------------------
# M14: temporal convolution, direct multi-horizon
# --------------------------------------------------------------------------------------


@dataclass
class TemporalConvDirect(_TorchBase):
    name: str = "M14"
    family: str = "neural"
    task: str = "direct"
    config: dict = field(default_factory=dict)

    def _build(self):
        torch = _torch()
        from torch import nn

        n, hidden = self._n, self.hidden
        n_h = len(tuple(self._horizons))

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Sequential(
                    nn.Conv1d(n, hidden, kernel_size=3, padding=2, dilation=1),
                    nn.SiLU(),
                    nn.Conv1d(hidden, hidden, kernel_size=3, padding=4, dilation=2),
                    nn.SiLU(),
                    nn.Conv1d(hidden, hidden, kernel_size=3, padding=8, dilation=4),
                    nn.SiLU(),
                )
                self.mu = nn.Linear(hidden * 2, n * n_h)
                self.lv = nn.Linear(hidden * 2, n * n_h)

            def forward(self, x, steps):
                h = self.conv(x.transpose(1, 2))
                pooled = torch.cat([h[:, :, -1], h.mean(dim=2)], dim=1)
                mu = self.mu(pooled).view(-1, n_h, n)
                lv = self.lv(pooled).view(-1, n_h, n).clamp(-8, 4)
                return mu, lv

        return Net(), nn.Identity()

    def _forward(self, model, head, x, steps):
        mu, lv = model(x, steps)
        hs = tuple(self._horizons)
        return {h: mu[:, i] for i, h in enumerate(hs)}, {h: lv[:, i] for i, h in enumerate(hs)}, torch_zero()


# --------------------------------------------------------------------------------------
# M15: deep ensemble of the reduced HSD core
# --------------------------------------------------------------------------------------


class DeepEnsemble(Forecaster):
    """Mixture-of-Gaussians predictive distribution over independently seeded members."""

    name = "M15"
    family = "neural-ensemble"
    task = "recursive"
    lookback = 16

    def __init__(self, model_id: str = "M09", n_neurons: int = 0, config: dict | None = None):
        self.config = dict(config or {})
        self.n_members = int(self.config.get("n_members", 3))
        self.base_id = model_id
        self.n_neurons = n_neurons

    def fit(self, sequences, horizons, seed=0):
        self._members = []
        for m in range(self.n_members):
            member = _HSDWrapper(self.base_id, self.n_neurons, self.config)
            member.fit(sequences, horizons, seed=seed * 100 + m)
            self._members.append(member)
        self.loss_trace_ = self._members[0].loss_trace_
        return self

    def predict(self, past, horizon):
        means, vars_ = [], []
        for member in self._members:
            mu, sd = member.predict(past, horizon)
            means.append(mu.astype(np.float64))
            vars_.append(sd.astype(np.float64) ** 2)
        means = np.stack(means)
        vars_ = np.stack(vars_)
        mix_mean = means.mean(axis=0)
        mix_var = (vars_ + means**2).mean(axis=0) - mix_mean**2
        return mix_mean.astype(np.float32), np.sqrt(np.maximum(mix_var, 1e-8)).astype(np.float32)

    def n_parameters(self) -> int:
        return int(sum(m.n_parameters() for m in getattr(self, "_members", [])))


# --------------------------------------------------------------------------------------
# M16: per-neuron AR(2), no cross-neuron coupling
# --------------------------------------------------------------------------------------


@dataclass
class PerNeuronAR2(Forecaster):
    """Independent AR(2) per neuron: the null hypothesis "coupling does not matter"."""

    name: str = "M16"
    family: str = "linear-univariate"
    task: str = "recursive"
    ridge: float = 1.0
    config: dict = field(default_factory=dict)

    def fit(self, sequences, horizons, seed=0):
        n = sequences[0].shape[1]
        self._n = n
        design, target = [], []
        for arr in sequences:
            arr = np.asarray(arr, dtype=np.float64)
            design.append(np.stack([arr[1:-1], arr[:-2]], axis=-1).reshape(-1, 2 * n))
            target.append(arr[2:])
        x = np.concatenate(design)
        y = np.concatenate(target)
        self._coef = np.zeros((n, 2))
        for j in range(n):
            cols = [2 * j, 2 * j + 1]
            a = x[:, cols]
            self._coef[j] = np.linalg.solve(a.T @ a + self.ridge * np.eye(2), a.T @ y[:, j])
        self._sigma = {}
        for h in horizons:
            resid = []
            for arr in sequences:
                arr = np.asarray(arr, dtype=np.float64)
                t = 3
                while t + int(h) < arr.shape[0]:
                    pred = self._rollout(arr[t - 2 : t][None, ...], int(h))[:, -1]
                    resid.append(arr[t - 1 + int(h)] - pred[0])
                    t += max(int(h), 1) + 1
            r = np.concatenate(resid) if resid else np.zeros(n)
            self._sigma[h] = float(np.sqrt(np.mean(r**2)) + 1e-6)
        return self

    def _rollout(self, last2: np.ndarray, steps: int) -> np.ndarray:
        out = np.empty((last2.shape[0], steps, self._n), dtype=np.float64)
        x1 = np.array(last2[:, 1, :], dtype=np.float64)
        x2 = np.array(last2[:, 0, :], dtype=np.float64)
        for t in range(steps):
            nxt = x1 * self._coef[:, 0] + x2 * self._coef[:, 1]
            out[:, t] = nxt
            x2, x1 = x1, nxt
        return out

    def predict(self, past, horizon):
        mean = self._rollout(np.asarray(past[:, -2:, :], dtype=np.float64), int(horizon))[:, -1]
        return mean.astype(np.float32), np.full_like(mean, self._sigma[horizon], dtype=np.float32)

    def n_parameters(self) -> int:
        return int(2 * self._n)


# --------------------------------------------------------------------------------------
# M17: latent switching linear dynamics (rSLDS-lite)
# --------------------------------------------------------------------------------------


@dataclass
class LatentSwitching(Forecaster):
    """PCA latent + K Gaussian-gated VAR(1) modes fitted by soft EM, recursive decode."""

    name: str = "M17"
    family: str = "latent-switching"
    task: str = "recursive"
    latent_dim: int = 6
    n_modes: int = 2
    em_iters: int = 6
    ridge: float = 1.0
    config: dict = field(default_factory=dict)

    def fit(self, sequences, horizons, seed=0):
        n = sequences[0].shape[1]
        self._n = n
        stacked = np.concatenate([np.asarray(a, dtype=np.float64) for a in sequences])
        self._mean = stacked.mean(axis=0)
        centred = stacked - self._mean
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        d = min(int(self.latent_dim), vt.shape[0])
        self._basis = vt[:d].T  # [N, d]
        lat = [(np.asarray(a, dtype=np.float64) - self._mean) @ self._basis for a in sequences]

        x = np.concatenate([z[:-1] for z in lat])
        y = np.concatenate([z[1:] for z in lat])
        k = int(self.n_modes)
        rng = np.random.default_rng(seed)
        resp = rng.random((x.shape[0], k)) + 0.1
        resp /= resp.sum(axis=1, keepdims=True)
        aug = np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)
        for _ in range(max(int(self.em_iters), 1)):
            experts, centres = [], []
            for j in range(k):
                w = np.sqrt(resp[:, j : j + 1])
                experts.append(_ridge(aug * w, y * w, self.ridge))
                centres.append((x * resp[:, j : j + 1]).sum(0) / max(resp[:, j].sum(), 1e-9))
            self._W = experts
            self._centres = np.stack(centres)
            d2 = ((x[:, None, :] - self._centres[None, :, :]) ** 2).sum(-1)
            sigma2 = max(float(np.median(d2)), 1e-6)
            logits = -d2 / (2.0 * sigma2)
            logits -= logits.max(axis=1, keepdims=True)
            resp = np.exp(logits)
            resp /= resp.sum(axis=1, keepdims=True)

        self._sigma = {}
        for h in horizons:
            resid = []
            for arr in sequences:
                arr = np.asarray(arr, dtype=np.float64)
                z = (arr - self._mean) @ self._basis
                t = 1
                while t + int(h) < z.shape[0]:
                    pred = self._rollout_latent(z[t - 1 : t], int(h))[:, -1]
                    resid.append(arr[t - 1 + int(h)] - (pred[0] @ self._basis.T + self._mean))
                    t += max(int(h), 1) + 1
            r = np.concatenate(resid) if resid else np.zeros(n)
            self._sigma[h] = float(np.sqrt(np.mean(r**2)) + 1e-6)
        return self

    def _gates(self, z: np.ndarray) -> np.ndarray:
        d2 = ((z[:, None, :] - self._centres[None, :, :]) ** 2).sum(-1)
        sigma2 = max(float(np.median(d2)), 1e-6)
        logits = -d2 / (2.0 * sigma2)
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        return w / w.sum(axis=1, keepdims=True)

    def _rollout_latent(self, last: np.ndarray, steps: int) -> np.ndarray:
        out = np.empty((last.shape[0], steps, self._basis.shape[1]), dtype=np.float64)
        z = np.array(last, dtype=np.float64, copy=True)
        for t in range(steps):
            w = self._gates(z)
            aug = np.concatenate([z, np.ones((z.shape[0], 1))], axis=1)
            preds = np.stack([aug @ Wj for Wj in self._W], axis=1)
            z = (w[..., None] * preds).sum(axis=1)
            out[:, t] = z
        return out

    def predict(self, past, horizon):
        last = (np.asarray(past[:, -1, :], dtype=np.float64) - self._mean) @ self._basis
        z = self._rollout_latent(last, int(horizon))[:, -1]
        mean = z @ self._basis.T + self._mean
        return mean.astype(np.float32), np.full_like(mean, self._sigma[horizon], dtype=np.float32)

    def n_parameters(self) -> int:
        if not hasattr(self, "_W"):
            return 0
        d = self._basis.shape[1]
        return int(self._n * d + len(self._W) * (d + 1) * d + np.size(self._centres))


# --------------------------------------------------------------------------------------
# M18: kernel ridge (RBF) on the lagged window, direct heads
# --------------------------------------------------------------------------------------


@dataclass
class KernelRidgeDirect(Forecaster):
    """Nonparametric nonlinear forecaster: RBF kernel ridge with one head per horizon."""

    name: str = "M18"
    family: str = "kernel"
    task: str = "direct"
    lookback: int = 16
    ridge: float = 1.0
    max_samples: int = 1800
    config: dict = field(default_factory=dict)

    def _design(self, seqs, horizon: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
        """Window features and the *change* from the last observation to t-1+horizon."""
        xs, ys = [], []
        L = int(self.lookback)
        for arr in seqs:
            arr = np.asarray(arr, dtype=np.float64)
            for t in range(L, arr.shape[0] - int(horizon) + 1, stride):
                xs.append(arr[t - L : t].reshape(-1))
                ys.append(arr[t - 1 + int(horizon)] - arr[t - 1])
        return np.stack(xs), np.stack(ys)

    def fit(self, sequences, horizons, seed=0):
        n = sequences[0].shape[1]
        self._n = n
        L = int(self.lookback)
        stride = 4
        x, _ = self._design(sequences, max(horizons), stride)
        while x.shape[0] > self.max_samples and stride < 64:
            stride *= 2
            x, _ = self._design(sequences, max(horizons), stride)
        self._mu = x.mean(axis=0)
        self._sd = x.std(axis=0) + 1e-6
        xs = (x - self._mu) / self._sd
        self._x = xs
        d = xs.shape[1]
        sq = (xs**2).sum(1)
        d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * xs @ xs.T, 0.0)
        gamma = 1.0 / max(float(np.median(d2)), 1e-6)
        self._gamma = gamma
        base = np.exp(-gamma * d2)
        # internal validation block for the penalty and the noise scale
        n_rows = xs.shape[0]
        cut = max(int(0.8 * n_rows), 1)
        tr, va = np.arange(cut), np.arange(cut, n_rows)
        targets = {}
        for h in horizons:
            _, y = self._design(sequences, h, stride)
            targets[h] = y[:n_rows]

        def _holdout(candidate: float) -> tuple[float, dict]:
            k_tt = base[np.ix_(tr, tr)] + candidate * np.eye(tr.size)
            k_vt = base[np.ix_(va, tr)]
            total, sigmas = 0.0, {}
            for h in horizons:
                w = np.linalg.solve(k_tt, targets[h][tr])
                pred = k_vt @ w
                resid = targets[h][va] - pred
                sigma = float(np.sqrt(np.mean(resid**2)) + 1e-6)
                sigmas[h] = sigma
                z = resid / sigma
                # Gaussian CRPS up to a constant: sigma * (z*(2Phi(z)-1) + 2phi(z) - 1/sqrt(pi))
                from math import erf, exp, pi, sqrt

                phi = np.exp(-0.5 * z**2) / sqrt(2 * pi)
                Phi = 0.5 * (1.0 + np.vectorize(erf)(z / sqrt(2)))
                total += float(np.mean(sigma * (z * (2 * Phi - 1) + 2 * phi - 1 / sqrt(pi))))
            return total, sigmas

        best = (float("inf"), float(self.ridge), {})
        for candidate in (0.01, 0.1, 1.0, 10.0):
            try:
                score, sigmas = _holdout(candidate)
            except np.linalg.LinAlgError:
                continue
            if score < best[0]:
                best = (score, candidate, sigmas)
        self.ridge = best[1]
        self._sigma = dict(best[2])
        kernel = base + self.ridge * np.eye(n_rows)
        self._alpha = {}
        for h in horizons:
            self._alpha[h] = np.linalg.solve(kernel, targets[h])
        return self

    def predict(self, past, horizon):
        L = int(self.lookback)
        past = np.asarray(past, dtype=np.float64)
        if past.shape[1] < L:  # pad on the left with the first available frame
            pad = np.repeat(past[:, :1, :], L - past.shape[1], axis=1)
            past = np.concatenate([pad, past], axis=1)
        x = past[:, -L:, :].reshape(past.shape[0], -1)
        xs = (x - self._mu) / self._sd
        sq1 = (xs**2).sum(1)
        sq2 = (self._x**2).sum(1)
        d2 = np.maximum(sq1[:, None] + sq2[None, :] - 2 * xs @ self._x.T, 0.0)
        delta = np.exp(-self._gamma * d2) @ self._alpha[horizon]
        mean = past[:, -1, :] + delta
        return mean.astype(np.float32), np.full_like(mean, self._sigma[horizon], dtype=np.float32)

    def n_parameters(self) -> int:
        if not hasattr(self, "_alpha"):
            return 0
        return int(sum(a.size for a in self._alpha.values()))
