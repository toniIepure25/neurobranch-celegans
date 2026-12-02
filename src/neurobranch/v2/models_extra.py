"""Additional V2 model family: M12-M15.

Kept in a separate module so that the original twelve registered models and their
already-reported numbers stay bit-identical. `models.build` imports this module lazily.

* M12 mixture-of-experts VAR (switching linear dynamics, soft responsibilities from a
  Gaussian gate on the observed state) - targets the S3 switching system.
* M13 Koopman-lifted linear dynamics (MLP lift, linear transition, linear decoder).
* M14 temporal-convolution direct multi-horizon head.
* M15 deep ensemble of the reduced HSD core (mixture-of-Gaussians predictive moments).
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
