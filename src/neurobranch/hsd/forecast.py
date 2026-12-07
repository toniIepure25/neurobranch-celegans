"""Multi-horizon forecasters and scoring used by the minimum decisive experiment.

Every model exposes the same interface::

    model.fit(train_animals)                 # list of [T, N] arrays
    pred = model.predict(past)               # past: [B, L, N]
    pred[h]  ->  (mean [B, N], std [B, N])

The protocol is fixed in the dossier (section 06.2): horizons 1/5/10, causal inputs
only, Gaussian predictive distributions scored with CRPS and interval coverage, R^2
reported for comparability.  Nothing here may consume frames after the forecast
origin -- the window builder returns the past window and the future targets, and the
models only ever see the former.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "HORIZONS",
    "Windows",
    "make_windows",
    "PersistenceForecaster",
    "RidgeVARForecaster",
    "PCAVARForecaster",
    "HSDForecaster",
    "crps_gaussian",
    "energy_score_gaussian",
    "interval_coverage",
    "r2_score",
    "paired_bootstrap_delta",
]

HORIZONS = (1, 5, 10)


# --------------------------------------------------------------------------------------
# windows
# --------------------------------------------------------------------------------------


@dataclass
class Windows:
    past: np.ndarray  # [B, L, N]
    future: dict[int, np.ndarray]  # h -> [B, N]
    animal: np.ndarray  # [B] index of the source animal
    origin: np.ndarray  # [B] frame index of the forecast origin


def make_windows(animals: list[np.ndarray], *, length: int = 16, horizons=HORIZONS, stride: int = 8) -> Windows:
    """Sliding windows over a list of animal sequences (no overlap across animals)."""

    if length < 1:
        raise ValueError("length must be >= 1")
    max_h = max(horizons)
    pasts, animal_idx, origins = [], [], []
    futures: dict[int, list[np.ndarray]] = {}
    for aidx, arr in enumerate(animals):
        if arr.ndim != 2:
            raise ValueError("each animal must be [T, N]")
        t_max = arr.shape[0] - max_h
        starts = np.arange(length, t_max + 1, stride)
        if starts.size == 0:
            continue
        for t in starts:
            window = arr[t - length : t]
            if not np.isfinite(window).all():
                continue
            pasts.append(window)
            for h in horizons:
                futures.setdefault(h, []).append(arr[t + h - 1])
            animal_idx.append(aidx)
            origins.append(t)
    if not pasts:
        raise ValueError("no valid windows")
    return Windows(
        past=np.stack(pasts).astype(np.float32),
        future={h: np.stack(v).astype(np.float32) for h, v in futures.items()},
        animal=np.asarray(animal_idx, dtype=np.int64),
        origin=np.asarray(origins, dtype=np.int64),
    )


# --------------------------------------------------------------------------------------
# linear baselines
# --------------------------------------------------------------------------------------


@dataclass
class PersistenceForecaster:
    """Predict the last observed value; variance from training deltas per horizon."""

    horizons: tuple[int, ...] = HORIZONS
    ridge: float = 0.0
    name: str = "persistence"
    _var: dict[int, np.ndarray] = field(default_factory=dict, repr=False)

    def fit(self, animals: list[np.ndarray]) -> "PersistenceForecaster":
        for h in self.horizons:
            deltas = np.concatenate([arr[h:] - arr[:-h] for arr in animals if len(arr) > h], axis=0)
            self._var[h] = np.maximum(deltas.var(axis=0), 1e-6)
        return self

    def predict(self, past: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        last = past[:, -1, :]
        return {h: (last.copy(), np.sqrt(self._var[h])[None, :].repeat(last.shape[0], 0)) for h in self.horizons}

    def n_parameters(self) -> int:
        return int(sum(v.size for v in self._var.values()))


def _ridge_solve(x: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    n = x.shape[1]
    gram = x.T @ x + ridge * np.eye(n, dtype=x.dtype)
    return np.linalg.solve(gram, x.T @ y)


@dataclass
class RidgeVARForecaster:
    """Full VAR(1) with an intercept, rolled forward recursively."""

    horizons: tuple[int, ...] = HORIZONS
    ridge: float = 1.0
    name: str = "full_var"
    _A: np.ndarray | None = field(default=None, repr=False)
    _b: np.ndarray | None = field(default=None, repr=False)
    _var: dict[int, np.ndarray] = field(default_factory=dict, repr=False)

    def fit(self, animals: list[np.ndarray]) -> "RidgeVARForecaster":
        x = np.concatenate([arr[:-1] for arr in animals], axis=0)
        y = np.concatenate([arr[1:] for arr in animals], axis=0)
        design = np.concatenate([x, np.ones((x.shape[0], 1), dtype=x.dtype)], axis=1)
        coef = _ridge_solve(design, y, self.ridge)
        self._A, self._b = coef[:-1].T, coef[-1]
        # one-step residual variance, propagated through |A|^2 for multi-step horizons
        resid = y - design @ coef
        base = np.maximum(resid.var(axis=0), 1e-6)
        var_h = base.copy()
        for step in range(1, max(self.horizons) + 1):
            if step > 1:
                var_h = (self._A**2) @ var_h + base
            if step in self.horizons:
                self._var[step] = np.maximum(var_h, 1e-6)
        return self

    def predict(self, past: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        state = past[:, -1, :]
        out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for step in range(1, max(self.horizons) + 1):
            state = state @ self._A + self._b
            if step in self.horizons:
                std = np.sqrt(self._var[step])[None, :].repeat(state.shape[0], 0)
                out[step] = (state.copy(), std)
        return out

    def n_parameters(self) -> int:
        return int(self._A.size + self._b.size)


@dataclass
class PCAVARForecaster:
    """PCA(k) projection followed by a VAR(1) in the latent space (the plan's B5)."""

    horizons: tuple[int, ...] = HORIZONS
    n_components: int = 10
    ridge: float = 1.0
    name: str = "pca_var"
    _mean: np.ndarray | None = field(default=None, repr=False)
    _components: np.ndarray | None = field(default=None, repr=False)
    _A: np.ndarray | None = field(default=None, repr=False)
    _b: np.ndarray | None = field(default=None, repr=False)
    _var: dict[int, np.ndarray] = field(default_factory=dict, repr=False)

    def fit(self, animals: list[np.ndarray]) -> "PCAVARForecaster":
        stacked = np.concatenate(animals, axis=0)
        self._mean = stacked.mean(axis=0)
        centred = stacked - self._mean
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        k = min(self.n_components, vt.shape[0])
        self._components = vt[:k].T  # [N, k]
        z = {i: (arr - self._mean) @ self._components for i, arr in enumerate(animals)}
        x = np.concatenate([lat[:-1] for lat in z.values()], axis=0)
        y = np.concatenate([lat[1:] for lat in z.values()], axis=0)
        design = np.concatenate([x, np.ones((x.shape[0], 1), dtype=x.dtype)], axis=1)
        coef = _ridge_solve(design, y, self.ridge)
        self._A, self._b = coef[:-1].T, coef[-1]
        resid = y - design @ coef
        base_latent = np.maximum(resid.var(axis=0), 1e-6)
        var_lat = base_latent.copy()
        for step in range(1, max(self.horizons) + 1):
            if step > 1:
                var_lat = (self._A**2) @ var_lat + base_latent
            if step in self.horizons:
                self._var[step] = np.maximum((self._components**2) @ var_lat, 1e-6)
        return self

    def predict(self, past: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        assert self._mean is not None and self._components is not None
        lat = (past[:, -1, :] - self._mean) @ self._components
        out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for step in range(1, max(self.horizons) + 1):
            lat = lat @ self._A + self._b
            if step in self.horizons:
                mean = lat @ self._components.T + self._mean
                std = np.sqrt(self._var[step])[None, :].repeat(mean.shape[0], 0)
                out[step] = (mean, std)
        return out

    def n_parameters(self) -> int:
        return int(self._A.size + self._b.size + self._components.size + self._mean.size)


# --------------------------------------------------------------------------------------
# HSD forecaster
# --------------------------------------------------------------------------------------


class HSDForecaster:
    """Reduced-core HSD with a calibrated Gaussian head, trained by multi-horizon NLL."""

    name = "hsd"

    def __init__(
        self,
        n_neurons: int,
        *,
        dz: int = 8,
        n_bases: int = 3,
        hidden: int = 64,
        context_dependent: bool = True,
        nonlinear_residual: bool = True,
        horizons: tuple[int, ...] = HORIZONS,
        length: int = 16,
        epochs: int = 60,
        batch_size: int = 128,
        lr: float = 3e-3,
        kl_weight: float = 1e-3,
        seed: int = 0,
        label: str | None = None,
        max_windows: int = 1200,
        train_stride: int = 12,
    ) -> None:
        self.n_neurons = int(n_neurons)
        self.dz = int(dz)
        self.n_bases = int(n_bases)
        self.hidden = int(hidden)
        self.context_dependent = bool(context_dependent)
        self.nonlinear_residual = bool(nonlinear_residual)
        self.horizons = tuple(horizons)
        self.length = int(length)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.kl_weight = float(kl_weight)
        self.seed = int(seed)
        self.max_windows = int(max_windows)
        self.train_stride = int(train_stride)
        self.loss_trace: list[float] = []
        self.name = label or ("hsd_ctx" if context_dependent else "hsd_noctx")
        self._model = None
        self._head = None

    # -- construction ------------------------------------------------------------------
    def _build(self):
        import torch
        from torch import nn

        from .model import HSDModel

        model = HSDModel(
            self.n_neurons,
            dz=self.dz,
            n_bases=self.n_bases,
            hidden=self.hidden,
            context_dependent=self.context_dependent,
            nonlinear_residual=self.nonlinear_residual,
        )
        head = nn.Sequential(nn.Linear(self.dz + self.n_neurons, self.hidden), nn.SiLU(), nn.Linear(self.hidden, self.n_neurons))
        nn.init.zeros_(head[-1].weight)
        nn.init.constant_(head[-1].bias, -1.0)  # start near unit variance in z-scored units
        self._model, self._head = model, head
        return model, head

    # -- training ----------------------------------------------------------------------
    def fit(self, animals: list[np.ndarray]) -> "HSDForecaster":
        import torch

        torch.set_num_threads(1)  # one core per fold process; folds run in parallel
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        model, head = self._build()
        params = list(model.parameters()) + list(head.parameters())
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=1e-4)
        windows = make_windows(animals, length=self.length, horizons=self.horizons, stride=self.train_stride)
        past = torch.from_numpy(windows.past)
        targets = {h: torch.from_numpy(v) for h, v in windows.future.items()}
        n = past.shape[0]
        generator = torch.Generator().manual_seed(self.seed)
        model.train()
        for epoch in range(self.epochs):
            n_use = min(n, self.max_windows) if self.max_windows > 0 else n
            order = torch.randperm(n, generator=generator)[:n_use]
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, n_use, self.batch_size):
                idx = order[start : start + self.batch_size]
                x_past = past[idx]
                encoded = model.encode(x_past)
                z0, r0 = encoded["z"][:, -1], encoded["r"][:, -1]
                z_mean, z_logvar = model.prior_params(z0)
                kl = (-0.5 * (1 + z_logvar - z_mean.pow(2) - z_logvar.exp())).sum(dim=1).mean()
                roll = model.rollout_from_state(z0, r0, max(self.horizons), sample=False)
                z_seq, r_seq = roll["z"], roll["r"]
                loss = torch.zeros(())
                for h in self.horizons:
                    feats = torch.cat((z_seq[:, h - 1], r_seq[:, h - 1]), dim=1)
                    log_var = head(feats).clamp(-8.0, 4.0)
                    resid = targets[h][idx] - model.decode(z_seq[:, h - 1], r_seq[:, h - 1])
                    loss = loss + (0.5 * (resid.pow(2) * torch.exp(-log_var) + log_var)).mean()
                loss = loss / len(self.horizons) + self.kl_weight * kl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                epoch_loss += float(loss.detach())
                n_batches += 1
            self.loss_trace.append(epoch_loss / max(n_batches, 1))
        model.eval()
        return self

    # -- prediction --------------------------------------------------------------------
    def predict(self, past: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        import torch

        model, head = self._model, self._head
        assert model is not None and head is not None
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(past.astype(np.float32)))
            encoded = model.encode(x)
            z0, r0 = encoded["z"][:, -1], encoded["r"][:, -1]
            roll = model.rollout_from_state(z0, r0, max(self.horizons), sample=False)
            out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for h in self.horizons:
                z_h, r_h = roll["z"][:, h - 1], roll["r"][:, h - 1]
                mean = model.decode(z_h, r_h)
                log_var = head(torch.cat((z_h, r_h), dim=1)).clamp(-8.0, 4.0)
                out[h] = (mean.numpy(), torch.exp(0.5 * log_var).numpy())
        return out

    def n_parameters(self) -> int:
        if self._model is None:
            return 0
        return int(sum(p.numel() for p in self._model.parameters()) + sum(p.numel() for p in self._head.parameters()))


# --------------------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------------------


def crps_gaussian(y: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    """Mean CRPS for independent Gaussian predictive distributions."""

    sigma = np.maximum(std, 1e-9)
    z = (y - mean) / sigma
    from math import erf, exp, pi, sqrt

    def _phi(t):
        return exp(-0.5 * t * t) / sqrt(2 * pi)

    def _Phi(t):
        return 0.5 * (1.0 + erf(t / sqrt(2.0)))

    vec = np.vectorize(lambda t: t * (2 * _Phi(t) - 1) + 2 * _phi(t) - 1.0 / sqrt(pi), otypes=[float])
    return float(np.mean(sigma * vec(z)))


def energy_score_gaussian(y: np.ndarray, mean: np.ndarray, std: np.ndarray, *, n_samples: int = 64, seed: int = 0) -> float:
    """Energy score estimated from Gaussian samples (lower is better)."""

    rng = np.random.default_rng(seed)
    eps = rng.standard_normal((n_samples,) + mean.shape).astype(np.float32)
    samples = mean[None] + std[None] * eps
    d1 = np.linalg.norm(samples - y[None], axis=-1).mean(axis=0)
    d2 = np.linalg.norm(samples[:, None] - samples[None, :], axis=-1).mean(axis=(0, 1))
    return float(np.mean(d1 - 0.5 * d2))


def interval_coverage(y: np.ndarray, mean: np.ndarray, std: np.ndarray, level: float) -> float:
    from statistics import NormalDist

    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    lo, hi = mean - z * std, mean + z * std
    return float(np.mean((y >= lo) & (y <= hi)))


def r2_score(y: np.ndarray, mean: np.ndarray) -> float:
    ss_res = float(np.sum((y - mean) ** 2))
    ss_tot = float(np.sum((y - y.mean(axis=0, keepdims=True)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def paired_bootstrap_delta(
    a: np.ndarray, b: np.ndarray, *, n_boot: int = 2000, seed: int = 0, cluster: np.ndarray | None = None
) -> dict[str, float]:
    """Bootstrap the mean of ``a - b``; clusters by animal when ``cluster`` is given."""

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("paired arrays must have equal shape")
    diff = a - b
    rng = np.random.default_rng(seed)
    if cluster is not None:
        cluster = np.asarray(cluster)
        ids = np.unique(cluster)
        means = np.array([diff[cluster == i].mean() for i in ids])
        picks = rng.integers(0, len(ids), size=(n_boot, len(ids)))
        boot = means[picks].mean(axis=1)
    else:
        picks = rng.integers(0, diff.size, size=(n_boot, diff.size))
        boot = diff[picks].mean(axis=1)
    return {
        "delta": float(diff.mean()),
        "ci_low": float(np.percentile(boot, 2.5)),
        "ci_high": float(np.percentile(boot, 97.5)),
        "p_two_sided": float(2 * min((boot <= 0).mean(), (boot >= 0).mean())),
    }
