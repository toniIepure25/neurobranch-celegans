"""Model suite for NeuroBranch V2.

Every model implements the same minimal interface::

    m = build("M04", n_neurons=N, config={...})
    m.fit(train_sequences, horizons=(1, 5, 10), seed=0)
    mean, std = m.predict(past_windows, horizon=5)
    m.n_parameters

Design rules that the V1 benchmark violated and this one enforces:

* predictive variances are estimated from **training-set rollout residuals** for every
  linear model, rather than propagated analytically, because the analytic propagation
  in V1 produced 0.52--0.71 coverage at a nominal 0.90;
* every model exposes a parameter count so the runner can report matched-budget
  comparisons as well as raw ones;
* fits are deterministic given ``seed`` where the model is convex, and seeded otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .metrics import crps_gaussian

__all__ = ["build", "MODEL_IDS", "Forecaster", "MODEL_NOTES"]

MODEL_IDS = (
    "M00",  # persistence (direct)
    "M01",  # direct ridge window -> horizon
    "M01r",  # recursive ridge VAR(p)
    "M02",  # sparse VAR (recursive)
    "M03",  # reduced-rank VAR (recursive)
    "M04",  # direct PCA-window ridge
    "M04r",  # recursive PCA-VAR
    "M05",  # linear Gaussian state-space (Kalman, EM)
    "M06",  # dynamic factor model (factor VAR + idiosyncratic AR)
    "M07",  # GRU direct multi-horizon
    "M08",  # nonlinear latent dynamics (VAE-lite)
    "M09",  # HSD no-context (V1 reduced core)
    "M10",  # HSD full (V1)
    "M11",  # adaptive common state with gated residual
    "M12",  # mixture-of-experts VAR (soft switching)
    "M13",  # Koopman lift with linear dynamics
    "M14",  # temporal convolution, direct multi-horizon
    "M15",  # deep ensemble of the reduced HSD core
    "M16",  # per-neuron AR(2), no coupling
    "M17",  # latent switching linear dynamics (rSLDS-lite)
    "M18",  # kernel ridge (RBF), direct heads
)

MODEL_NOTES = {
    "M00": "persistence: last observation, per-neuron training delta variance",
    "M01": "ridge VAR(p) on the direct multi-step recursion, empirical rollout variance",
    "M02": "VAR(1) with row-wise hard thresholding of the operator, refit intercept",
    "M03": "VAR(1) with the operator truncated to rank r",
    "M04": "PCA(d) projection, VAR(1) in latent space, empirical rollout variance",
    "M05": "linear Gaussian SSM fitted by EM (Kalman smoother), h-step filter prediction",
    "M06": "factor model: PCA factors with VAR(1) dynamics plus idiosyncratic AR(1)",
    "M07": "GRU encoder over the causal window, Gaussian head per horizon",
    "M08": "nonlinear latent dynamics: GRU encoder, linear+MLP transition, linear decoder",
    "M09": "HSD reduced core (no operator bank, no residual MLP)",
    "M10": "HSD full V1 architecture (operator bank + residual MLP)",
    "M11": "adaptive common state: operator bank + gated (near-zero init) residual MLP",
    "M12": "soft switching between K VAR(1) experts, Gaussian gate on the observed state",
    "M13": "MLP lift to a lifted space with a single linear transition, linear decoder",
    "M14": "dilated temporal convolution over the window, direct Gaussian head per horizon",
    "M15": "deep ensemble (3 members) of the reduced HSD core, mixture predictive moments",
    "M16": "independent per-neuron AR(2): the no-coupling null",
    "M17": "PCA latent with K Gaussian-gated VAR(1) modes (rSLDS-lite), recursive decode",
    "M18": "RBF kernel ridge on the lagged window with direct multi-horizon heads",
}


class Forecaster:
    name = "base"
    family = "linear"
    config: dict = {}

    def fit(self, sequences: list[np.ndarray], horizons: tuple[int, ...], seed: int = 0) -> "Forecaster":
        raise NotImplementedError

    def predict(self, past: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def n_parameters(self) -> int:
        raise NotImplementedError

    # helpers -------------------------------------------------------------------------
    @staticmethod
    def _windows(sequences: list[np.ndarray], lookback: int, horizons: tuple[int, ...], stride: int) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        pasts, futures = [], {h: [] for h in horizons}
        max_h = max(horizons)
        for arr in sequences:
            last = arr.shape[0] - max_h
            for t in range(lookback, last + 1, stride):
                pasts.append(arr[t - lookback : t])
                for h in horizons:
                    futures[h].append(arr[t + h - 1])
        return np.stack(pasts).astype(np.float32), {h: np.stack(v).astype(np.float32) for h, v in futures.items()}


def _ridge(x: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.nan_to_num(np.asarray(y, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    gram = x.T @ x + max(ridge, 1e-6) * np.eye(x.shape[1], dtype=np.float64)
    rhs = x.T @ y
    try:
        return np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(gram, rhs, rcond=None)[0]


class _LinearBase(Forecaster):
    """Shared machinery: mean by recursive rollout, variance from training residuals."""

    family = "linear"
    lookback = 16
    train_stride = 4

    def _rollout(self, last: np.ndarray, steps: int) -> np.ndarray:
        raise NotImplementedError

    def _fit_variance(self, sequences: list[np.ndarray], horizons: tuple[int, ...]) -> None:
        """Per-neuron, per-horizon residual variance of the model's own rollout on train."""

        max_h = max(horizons)
        resids: dict[int, list[np.ndarray]] = {h: [] for h in horizons}
        for arr in sequences:
            last = arr.shape[0] - max_h
            origins = list(range(self.lookback, last + 1, 16))
            if not origins:
                continue
            for t in origins:
                context = arr[max(0, t - self.lookback) : t]
                for step in range(1, max_h + 1):
                    pred = self._rollout(context[None], step)[0]
                    if step in horizons:
                        resids[step].append(arr[t + step - 1] - pred)
        self.var_ = {}
        for h in horizons:
            stacked = np.stack(resids[h]) if resids[h] else np.zeros((1, self._n))
            self.var_[h] = np.maximum(stacked.var(axis=0), 1e-6)

    def predict(self, past: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
        mean = self._rollout(past, horizon)
        std = np.sqrt(self.var_[horizon])[None, :].repeat(mean.shape[0], axis=0)
        return mean, std


# --------------------------------------------------------------------------------------
# M00 persistence
# --------------------------------------------------------------------------------------


@dataclass
class Persistence(Forecaster):
    task = "direct"
    n_neurons: int = 0
    name: str = "M00"
    family: str = "baseline"
    config: dict = field(default_factory=dict)

    def fit(self, sequences, horizons, seed=0):
        self._n = sequences[0].shape[1]
        self.var_ = {}
        for h in horizons:
            deltas = np.concatenate([a[h:] - a[:-h] for a in sequences if len(a) > h], axis=0)
            self.var_[h] = np.maximum(deltas.var(axis=0), 1e-6)
        return self

    def predict(self, past, horizon):
        last = past[:, -1, :]
        std = np.sqrt(self.var_[horizon])[None, :].repeat(last.shape[0], axis=0)
        return last.copy(), std

    def n_parameters(self):
        return int(sum(v.size for v in self.var_.values()))


# --------------------------------------------------------------------------------------
# M01 ridge VAR(p)
# --------------------------------------------------------------------------------------


@dataclass
class RidgeVAR(_LinearBase):
    task = "recursive"
    order: int = 1
    ridge: float = 1.0
    name: str = "M01"
    config: dict = field(default_factory=dict)

    def fit(self, sequences, horizons, seed=0):
        self._n = sequences[0].shape[1]
        p = self.order
        xs, ys = [], []
        for arr in sequences:
            for t in range(p, arr.shape[0]):
                xs.append(arr[t - p : t][::-1].reshape(-1))
                ys.append(arr[t])
        x = np.stack(xs).astype(np.float64)
        y = np.stack(ys).astype(np.float64)
        design = np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)
        coef = _ridge(design, y, self.ridge)
        self.A_ = coef[:-1].T.reshape(self._n, p, self._n)  # [n, p, n]
        self.b_ = coef[-1]
        self._fit_variance(sequences, horizons)
        return self

    def _rollout(self, history: np.ndarray, steps: int) -> np.ndarray:
        """``history``: [B, L, N] with L >= order, most-recent-last."""

        p = self.order
        hist = np.array(history[:, -p:, :], dtype=np.float64, copy=True)
        for _ in range(steps):
            nxt = hist[:, -1, :] @ self.A_[:, 0, :].T
            for lag in range(1, p):
                nxt = nxt + hist[:, -1 - lag, :] @ self.A_[:, lag, :].T
            nxt = nxt + self.b_
            hist = np.concatenate([hist[:, 1:, :], nxt[:, None, :]], axis=1)
        return hist[:, -1, :]

    def predict(self, past, horizon):
        mean = self._rollout(past, horizon)
        std = np.sqrt(self.var_[horizon])[None, :].repeat(mean.shape[0], axis=0)
        return mean, std

    def n_parameters(self):
        return int(self.A_.size + self.b_.size)


# --------------------------------------------------------------------------------------
# M02 sparse VAR, M03 reduced-rank VAR
# --------------------------------------------------------------------------------------


@dataclass
class SparseVAR(RidgeVAR):
    keep_per_row: int = 8
    name: str = "M02"

    def fit(self, sequences, horizons, seed=0):
        super().fit(sequences, horizons, seed)
        A = self.A_[:, 0, :].copy()
        for row in range(self._n):
            idx = np.argsort(np.abs(A[row]))[::-1][self.keep_per_row :]
            A[row, idx] = 0.0
        self.A_ = A[:, None, :]
        self.n_nonzero_ = int((A != 0).sum())
        return self

    def n_parameters(self):
        return int(self.n_nonzero_ + self.b_.size)


@dataclass
class ReducedRankVAR(RidgeVAR):
    rank: int = 5
    name: str = "M03"

    def fit(self, sequences, horizons, seed=0):
        super().fit(sequences, horizons, seed)
        A = self.A_[:, 0, :]
        u, s, vt = np.linalg.svd(A, full_matrices=False)
        r = min(self.rank, s.size)
        self.A_ = ((u[:, :r] * s[:r]) @ vt[:r])[:, None, :]
        return self


# --------------------------------------------------------------------------------------
# M04 PCA-VAR
# --------------------------------------------------------------------------------------


@dataclass
class PCAVAR(_LinearBase):
    task = "recursive"
    n_components: int = 10
    ridge: float = 1.0
    name: str = "M04"
    config: dict = field(default_factory=dict)

    def fit(self, sequences, horizons, seed=0):
        self._n = sequences[0].shape[1]
        stacked = np.concatenate(sequences, axis=0).astype(np.float64)
        self.mean_ = stacked.mean(axis=0)
        _, _, vt = np.linalg.svd(stacked - self.mean_, full_matrices=False)
        k = min(self.n_components, vt.shape[0])
        self.components_ = vt[:k].T  # [N, k]
        xs, ys = [], []
        for arr in sequences:
            lat = (arr - self.mean_) @ self.components_
            xs.append(lat[:-1])
            ys.append(lat[1:])
        x = np.concatenate(xs)
        y = np.concatenate(ys)
        design = np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)
        coef = _ridge(design, y, self.ridge)
        self.A_, self.b_ = coef[:-1].T, coef[-1]
        self._fit_variance(sequences, horizons)
        return self

    def _rollout(self, history: np.ndarray, steps: int) -> np.ndarray:
        lat = (np.asarray(history)[:, -1, :] - self.mean_) @ self.components_
        for _ in range(steps):
            lat = lat @ self.A_ + self.b_
        return lat @ self.components_.T + self.mean_

    def n_parameters(self):
        return int(self.A_.size + self.b_.size + self.components_.size + self.mean_.size)


# --------------------------------------------------------------------------------------
# M05 linear Gaussian SSM (Kalman + EM)
# --------------------------------------------------------------------------------------


@dataclass
class LinearGaussianSSM(_LinearBase):
    task = "recursive"
    latent_dim: int = 8
    em_iters: int = 12
    name: str = "M05"
    config: dict = field(default_factory=dict)

    def fit(self, sequences, horizons, seed=0):
        rng = np.random.default_rng(seed)
        self._n = sequences[0].shape[1]
        k = self.latent_dim
        data = np.concatenate(sequences, axis=0).astype(np.float64)
        enc = rng.standard_normal((self._n, k)) / np.sqrt(self._n)
        dec = rng.standard_normal((self._n, k)) / np.sqrt(k)
        A = np.eye(k) * 0.9 + 0.01 * rng.standard_normal((k, k))
        Q = np.eye(k) * 0.1
        R = np.eye(self._n) * 0.5
        mu0 = np.zeros(k)
        P0 = np.eye(k)
        for _ in range(self.em_iters):
            # E-step: Kalman filter + RTS smoother per animal
            sums = {key: 0.0 for key in ("xx", "xx1", "x", "yx", "yy", "n")}
            for arr in sequences:
                xs, Ps, xp, Pp = self._filter(arr.astype(np.float64), A, Q, R, mu0, P0, dec)
                sm, sm_cov = self._smooth(xs, Ps, xp, Pp, A)
                sums["x"] += sm.sum(axis=0)
                sums["xx"] += (sm.T @ sm) + sum(sm_cov)
                sums["xx1"] += sm[1:].T @ sm[:-1] + sum(c[1] for c in sm_cov[1:]) * 0  # lag-1 approx below
                sums["yx"] += arr.T @ sm
                sums["yy"] += arr.T @ arr
                sums["n"] += arr.shape[0]
            # M-step (closed form, diagonal noises)
            N = sums["n"]
            mu0 = sums["x"] / N
            A = sums["xx1"] @ np.linalg.pinv(sums["xx"])
            dec = sums["yx"] @ np.linalg.pinv(sums["xx"])
            Q = np.diag(np.maximum(np.diag(sums["xx"] - A @ sums["xx1"].T) / N, 1e-4))
            R = np.diag(np.maximum(np.diag(sums["yy"] - dec @ sums["yx"].T) / N, 1e-4))
            P0 = np.eye(k) * 0.5
            if not np.isfinite(A).all():
                break
        self.A_, self.Q_, self.R_, self.dec_, self.mu0_, self.P0_ = A, Q, R, dec, mu0, P0
        self._fit_variance(sequences, horizons)
        return self

    def _filter(self, y, A, Q, R, mu0, P0, C):
        T, n = y.shape
        k = A.shape[0]
        xs = np.zeros((T, k))
        Ps = np.zeros((T, k, k))
        xp = np.zeros((T, k))
        Pp = np.zeros((T, k, k))
        m, P = mu0.copy(), P0.copy()
        Ri = np.linalg.inv(R)
        for t in range(T):
            if t > 0:
                m = A @ m
                P = A @ P @ A.T + Q
            xp[t], Pp[t] = m, P
            S = C @ P @ C.T + R
            K = P @ C.T @ np.linalg.inv(S)
            m = m + K @ (y[t] - C @ m)
            P = (np.eye(k) - K @ C) @ P
            xs[t], Ps[t] = m, P
            _ = Ri
        return xs, Ps, xp, Pp

    def _smooth(self, xs, Ps, xp, Pp, A):
        T, k = xs.shape
        sm = xs.copy()
        cov = Ps.copy()
        for t in range(T - 2, -1, -1):
            J = Ps[t] @ A.T @ np.linalg.pinv(Pp[t + 1])
            sm[t] = xs[t] + J @ (sm[t + 1] - xp[t + 1])
            cov[t] = Ps[t] + J @ (cov[t + 1] - Pp[t + 1]) @ J.T
        return sm, cov

    def _encode_last(self, history: np.ndarray) -> np.ndarray:
        y = np.asarray(history, dtype=np.float64)[:, :, :]
        if y.ndim == 3:
            y = y[0]
        xs, _, _, _ = self._filter(y, self.A_, self.Q_, self.R_, self.mu0_, self.P0_, self.dec_)
        return xs[-1]

    def _rollout(self, history: np.ndarray, steps: int) -> np.ndarray:
        hist = np.asarray(history, dtype=np.float64)
        outs = []
        for i in range(hist.shape[0]):
            m = self._encode_last(hist[i : i + 1, -self.lookback :, :])
            for _ in range(steps):
                m = self.A_ @ m
            outs.append(m @ self.dec_.T)
        return np.stack(outs)

    def n_parameters(self):
        k, n = self.latent_dim, self._n
        return int(k * k + k + k * n + n + n + 2 * k + 2 * n)


# --------------------------------------------------------------------------------------
# M06 dynamic factor model: factor VAR + idiosyncratic AR(1)
# --------------------------------------------------------------------------------------


@dataclass
class DynamicFactorModel(_LinearBase):
    task = "recursive"
    n_factors: int = 10
    ridge: float = 1.0
    name: str = "M06"
    config: dict = field(default_factory=dict)

    def fit(self, sequences, horizons, seed=0):
        self._n = sequences[0].shape[1]
        stacked = np.concatenate(sequences, axis=0).astype(np.float64)
        self.mean_ = stacked.mean(axis=0)
        _, _, vt = np.linalg.svd(stacked - self.mean_, full_matrices=False)
        k = min(self.n_factors, vt.shape[0])
        self.loadings_ = vt[:k].T
        xs, ys, resid = [], [], []
        for arr in sequences:
            lat = (arr - self.mean_) @ self.loadings_
            rec = lat @ self.loadings_.T + self.mean_
            resid.append(arr - rec)
            xs.append(lat[:-1])
            ys.append(lat[1:])
        x, y = np.concatenate(xs), np.concatenate(ys)
        design = np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)
        coef = _ridge(design, y, self.ridge)
        self.A_, self.b_ = coef[:-1].T, coef[-1]
        r = np.concatenate(resid, axis=0)
        r0, r1 = r[:-1], r[1:]
        denom = (r0 * r0).sum(axis=0) + 1e-8
        self.phi_ = (r0 * r1).sum(axis=0) / denom
        self.phi_ = np.clip(self.phi_, -0.999, 0.999)
        self._fit_variance(sequences, horizons)
        return self

    def _rollout(self, history: np.ndarray, steps: int) -> np.ndarray:
        arr = np.asarray(history)[:, -1, :]
        lat = (arr - self.mean_) @ self.loadings_
        rec = lat @ self.loadings_.T + self.mean_
        r = arr - rec
        for _ in range(steps):
            lat = lat @ self.A_ + self.b_
            r = r * self.phi_
        return lat @ self.loadings_.T + self.mean_ + r

    def n_parameters(self):
        return int(self.A_.size + self.b_.size + self.loadings_.size + self.mean_.size + self.phi_.size)


# --------------------------------------------------------------------------------------
# neural models M07, M08, M11
# --------------------------------------------------------------------------------------


def _torch():
    import torch

    return torch


@dataclass
class _TorchBase(Forecaster):
    family = "neural"
    task = "recursive"
    hidden: int = 64
    epochs: int = 40
    batch: int = 128
    lr: float = 3e-3
    max_windows: int = 1200
    train_stride: int = 8
    lookback: int = 16
    kl_weight: float = 1e-3

    def _head(self, z_dim: int):
        torch = _torch()
        from torch import nn

        return nn.Sequential(nn.Linear(z_dim, self.hidden), nn.SiLU(), nn.Linear(self.hidden, self._n))

    def fit(self, sequences, horizons, seed=0):
        torch = _torch()
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self._n = sequences[0].shape[1]
        self._horizons = tuple(horizons)
        model, head = self._build()
        params = list(model.parameters()) + list(head.parameters())
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=1e-4)
        past, futures = self._windows(sequences, self.lookback, self._horizons, self.train_stride)
        if past.shape[0] > self.max_windows:
            idx = np.random.default_rng(seed).choice(past.shape[0], self.max_windows, replace=False)
            past = past[idx]
            futures = {h: v[idx] for h, v in futures.items()}
        x = torch.from_numpy(past)
        y = {h: torch.from_numpy(v) for h, v in futures.items()}
        gen = torch.Generator().manual_seed(seed)
        self.loss_trace_ = []
        for _ in range(self.epochs):
            order = torch.randperm(x.shape[0], generator=gen)
            total, nb = 0.0, 0
            for start in range(0, x.shape[0], self.batch):
                idx = order[start : start + self.batch]
                mean, log_var, extra = self._forward(model, head, x[idx], max(self._horizons))
                loss = torch.zeros(())
                for h in self._horizons:
                    target = y[h][idx]
                    resid = target - mean[h]
                    loss = loss + (0.5 * (resid.pow(2) * torch.exp(-log_var[h]) + log_var[h])).mean()
                loss = loss / len(self._horizons) + extra
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                total += float(loss.detach())
                nb += 1
            self.loss_trace_.append(total / max(nb, 1))
        self.model_, self.head_ = model, head
        return self

    def predict(self, past, horizon):
        torch = _torch()
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(past.astype(np.float32)))
            mean, log_var, _ = self._forward(self.model_, self.head_, x, max(self._horizons))
            return mean[horizon].numpy(), np.exp(0.5 * log_var[horizon].numpy())

    def n_parameters(self):
        if not hasattr(self, "model_"):
            return 0
        return int(sum(p.numel() for p in self.model_.parameters()) + sum(p.numel() for p in self.head_.parameters()))


@dataclass
class GRUDirect(_TorchBase):
    task = "direct"
    name: str = "M07"
    config: dict = field(default_factory=dict)

    def _build(self):
        torch = _torch()
        from torch import nn

        n, hidden = self._n, self.hidden
        self_horizons = tuple(self._horizons)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(n, hidden, batch_first=True)
                self.mu = nn.Linear(hidden, n * len(self_horizons))
                self.lv = nn.Linear(hidden, n * len(self_horizons))

            def forward(self, x, steps):
                _, h = self.gru(x)
                h = h[-1]
                mu = self.mu(h).view(-1, len(self_horizons), n)
                lv = self.lv(h).view(-1, len(self_horizons), n).clamp(-8, 4)
                return mu, lv

        return Net(), nn.Identity()

    def _forward(self, model, head, x, steps):
        mu, lv = model(x, steps)
        h_list = tuple(self._horizons)
        mean = {h: mu[:, i] for i, h in enumerate(h_list)}
        log_var = {h: lv[:, i] for i, h in enumerate(h_list)}
        return mean, log_var, torch_zero()


def torch_zero():
    torch = _torch()
    return torch.zeros(())


@dataclass
class NonlinearLatent(_TorchBase):
    """M08: GRU encoder -> linear transition + MLP residual -> linear decoder."""

    latent_dim: int = 8
    residual: bool = True
    name: str = "M08"
    config: dict = field(default_factory=dict)

    def _build(self):
        torch = _torch()
        from torch import nn

        n, hidden, dz = self._n, self.hidden, self.latent_dim
        res_on = bool(self.residual)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(n, hidden, batch_first=True)
                self.to_z = nn.Linear(hidden, dz)
                self.trans = nn.Linear(dz, dz)
                self.res = nn.Sequential(nn.Linear(dz, hidden), nn.SiLU(), nn.Linear(hidden, dz))
                nn.init.zeros_(self.res[-1].weight)
                nn.init.zeros_(self.res[-1].bias)
                self.dec = nn.Linear(dz, n)
                self.residual_on = res_on

            def forward(self, x, steps):
                _, h = self.gru(x)
                z = self.to_z(h[-1])
                zs = []
                for _ in range(steps):
                    z = self.trans(z)
                    if self.residual_on:
                        z = z + self.res(z)
                    zs.append(z)
                zs = torch.stack(zs, dim=1)
                return self.dec(zs), zs

        return Net(), self._head(dz)

    def _forward(self, model, head, x, steps):
        dec, zs = model(x, steps)
        mean, log_var = {}, {}
        for i, h in enumerate(tuple(self._horizons)):
            mean[h] = dec[:, i]
            log_var[h] = head(zs[:, i]).clamp(-8, 4)
        return mean, log_var, torch_zero()

    def n_parameters(self):
        return super().n_parameters()


@dataclass
class AdaptiveCommonState(_TorchBase):
    """M11: operator bank with a gated residual MLP (near-zero init)."""

    latent_dim: int = 8
    n_bases: int = 3
    basis_rank: int = 4
    name: str = "M11"
    config: dict = field(default_factory=dict)

    def _build(self):
        torch = _torch()
        from torch import nn

        n, hidden, dz, k, rank = self._n, self.hidden, self.latent_dim, self.n_bases, self.basis_rank

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(n, hidden, batch_first=True)
                self.to_z = nn.Linear(hidden, dz)
                self.alpha = nn.Linear(dz, k)
                self.bases = nn.Parameter(torch.randn(k, dz, rank) * 0.1)
                self.basis_out = nn.Parameter(torch.randn(k, rank, dz) * 0.1)
                self.base = nn.Linear(dz, dz)
                self.gate = nn.Sequential(nn.Linear(dz, hidden), nn.SiLU(), nn.Linear(hidden, dz))
                self.res = nn.Sequential(nn.Linear(dz, hidden), nn.SiLU(), nn.Linear(hidden, dz))
                for layer in (self.gate, self.res):
                    nn.init.zeros_(layer[-1].weight)
                    nn.init.constant_(layer[-1].bias, -2.0 if layer is self.gate else 0.0)
                self.dec = nn.Linear(dz, n)

            def step(self, z):
                w = torch.softmax(self.alpha(z), dim=-1)  # [B, k]
                basis_u = (self.bases * w[..., None, None]).sum(dim=1)  # [B, dz, rank]
                basis_v = (self.basis_out * w[..., None, None]).sum(dim=1)  # [B, rank, dz]
                bank = basis_u @ basis_v  # [B, dz, dz]
                lin = z @ self.base.weight.T + self.base.bias
                dyn = lin + (z.unsqueeze(1) @ bank).squeeze(1)
                gamma = torch.sigmoid(self.gate(z))
                return dyn + gamma * self.res(z)

            def forward(self, x, steps):
                _, h = self.gru(x)
                z = self.to_z(h[-1])
                zs = []
                for _ in range(steps):
                    z = self.step(z)
                    zs.append(z)
                zs = torch.stack(zs, dim=1)
                return self.dec(zs), zs

        return Net(), self._head(dz)

    def _forward(self, model, head, x, steps):
        dec, zs = model(x, steps)
        mean, log_var = {}, {}
        for i, h in enumerate(tuple(self._horizons)):
            mean[h] = dec[:, i]
            log_var[h] = head(zs[:, i]).clamp(-8, 4)
        return mean, log_var, torch_zero()

    # instrumentation ------------------------------------------------------------------
    def diagnostics(self, past: np.ndarray) -> dict[str, float]:
        """Measure whether the bank and the gate are actually used.

        `bank_ratio` is ||z B(z)|| / ||W_base z|| averaged over the batch: if it stays
        near zero the bank is suppressed by the parameterisation, not unhelpful. `entropy`
        is the normalised entropy of the mixture weights (1 = uniform, 0 = collapsed).
        """
        torch = _torch()
        net = self.model_
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(np.asarray(past, dtype=np.float32)))
            _, h = net.gru(x)
            z = net.to_z(h[-1])
            w = torch.softmax(net.alpha(z), dim=-1)
            basis_u = (net.bases * w[..., None, None]).sum(dim=1)
            basis_v = (net.basis_out * w[..., None, None]).sum(dim=1)
            bank = basis_u @ basis_v
            lin = z @ net.base.weight.T + net.base.bias
            dyn_bank = (z.unsqueeze(1) @ bank).squeeze(1)
            gamma = torch.sigmoid(net.gate(z))
            res = net.res(z)
            ratio = float((dyn_bank.norm(dim=1) / (lin.norm(dim=1) + 1e-8)).mean())
            entropy = float((-(w * torch.log(w + 1e-8)).sum(dim=1)).mean() / np.log(w.shape[1]))
            return {
                "bank_ratio": ratio,
                "gate_mean": float(gamma.mean()),
                "gate_satur_hi": float((gamma > 0.9).float().mean()),
                "gate_satur_lo": float((gamma < 0.1).float().mean()),
                "residual_ratio": float((gamma * res).norm(dim=1).mean() / (lin.norm(dim=1) + 1e-8).mean()),
                "mixture_entropy": entropy,
            }


# --------------------------------------------------------------------------------------
# direct multi-horizon linear ceilings
# --------------------------------------------------------------------------------------


@dataclass
class DirectRidge(Forecaster):
    """One ridge map per horizon from the flattened causal window to the target."""

    ridge: float = 1.0
    lookback: int = 16
    task: str = "direct"
    name: str = "M01"
    family: str = "linear"
    config: dict = field(default_factory=dict)

    def fit(self, sequences, horizons, seed=0):
        self._n = sequences[0].shape[1]
        max_h = max(horizons)
        feats, targets = {h: [] for h in horizons}, {h: [] for h in horizons}
        for arr in sequences:
            last = arr.shape[0] - max_h
            for t in range(self.lookback, last + 1, 8):
                window = arr[t - self.lookback : t].reshape(-1)
                for h in horizons:
                    feats[h].append(window)
                    targets[h].append(arr[t + h - 1])
        self.coef_, self.var_ = {}, {}
        for h in horizons:
            x = np.stack(feats[h]).astype(np.float64)
            y = np.stack(targets[h]).astype(np.float64)
            design = np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)
            w = _ridge(design, y, self.ridge)
            self.coef_[h] = w
            resid = y - design @ w
            self.var_[h] = np.maximum(resid.var(axis=0), 1e-6)
        return self

    def predict(self, past, horizon):
        x = past.reshape(past.shape[0], -1).astype(np.float64)
        design = np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)
        mean = design @ self.coef_[horizon]
        std = np.sqrt(self.var_[horizon])[None, :].repeat(mean.shape[0], axis=0)
        return mean, std

    def n_parameters(self):
        return int(sum(w.size for w in self.coef_.values()))


@dataclass
class DirectPCARidge(DirectRidge):
    """PCA of the flattened window, then one ridge map per horizon in that space."""

    n_components: int = 16
    task: str = "direct"
    name: str = "M04"

    def fit(self, sequences, horizons, seed=0):
        self._n = sequences[0].shape[1]
        max_h = max(horizons)
        feats, targets = [], {h: [] for h in horizons}
        for arr in sequences:
            last = arr.shape[0] - max_h
            for t in range(self.lookback, last + 1, 8):
                feats.append(arr[t - self.lookback : t].reshape(-1))
                for h in horizons:
                    targets[h].append(arr[t + h - 1])
        x = np.stack(feats).astype(np.float64)
        self.mean_ = x.mean(axis=0)
        _, _, vt = np.linalg.svd(x - self.mean_, full_matrices=False)
        k = min(self.n_components, vt.shape[0])
        self.components_ = vt[:k].T  # [L*N, k]
        proj = (x - self.mean_) @ self.components_
        self.coef_, self.var_ = {}, {}
        for h in horizons:
            y = np.stack(targets[h]).astype(np.float64)
            design = np.concatenate([proj, np.ones((proj.shape[0], 1))], axis=1)
            w = _ridge(design, y, self.ridge)
            self.coef_[h] = w
            resid = y - design @ w
            self.var_[h] = np.maximum(resid.var(axis=0), 1e-6)
        return self

    def predict(self, past, horizon):
        x = past.reshape(past.shape[0], -1).astype(np.float64)
        proj = (x - self.mean_) @ self.components_
        design = np.concatenate([proj, np.ones((proj.shape[0], 1))], axis=1)
        mean = design @ self.coef_[horizon]
        std = np.sqrt(self.var_[horizon])[None, :].repeat(mean.shape[0], axis=0)
        return mean, std

    def n_parameters(self):
        return int(sum(w.size for w in self.coef_.values()) + self.components_.size + self.mean_.size)


# --------------------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------------------


def build(model_id: str, n_neurons: int, config: dict | None = None) -> Forecaster:
    config = dict(config or {})
    if model_id == "M00":
        return Persistence()
    if model_id == "M01":
        return DirectRidge(ridge=float(config.get("ridge", 1.0)))
    if model_id == "M01r":
        return RidgeVAR(order=int(config.get("order", 2)), ridge=float(config.get("ridge", 1.0)))
    if model_id == "M02":
        return SparseVAR(order=1, keep_per_row=int(config.get("keep_per_row", 8)))
    if model_id == "M03":
        return ReducedRankVAR(order=1, rank=int(config.get("rank", 5)))
    if model_id == "M04":
        return DirectPCARidge(n_components=int(config.get("n_components", 16)))
    if model_id == "M04r":
        return PCAVAR(n_components=int(config.get("n_components", 10)))
    if model_id == "M05":
        return LinearGaussianSSM(latent_dim=int(config.get("latent_dim", 8)))
    if model_id == "M06":
        return DynamicFactorModel(n_factors=int(config.get("n_factors", 10)))
    if model_id == "M07":
        return GRUDirect(hidden=int(config.get("hidden", 64)), epochs=int(config.get("epochs", 40)))
    if model_id == "M08":
        return NonlinearLatent(
            latent_dim=int(config.get("latent_dim", 8)),
            hidden=int(config.get("hidden", 64)),
            epochs=int(config.get("epochs", 40)),
            residual=bool(config.get("residual", True)),
        )
    if model_id in {"M09", "M10"}:
        return _HSDWrapper(model_id, n_neurons, config)
    if model_id == "M11":
        return AdaptiveCommonState(
            latent_dim=int(config.get("latent_dim", 8)),
            hidden=int(config.get("hidden", 64)),
            n_bases=int(config.get("n_bases", 3)),
            epochs=int(config.get("epochs", 40)),
        )
    if model_id in {"M12", "M13", "M14", "M15", "M16", "M17", "M18"}:
        from neurobranch.v2 import models_extra

        if model_id == "M12":
            return models_extra.MixtureOfExpertsVAR(
                n_experts=int(config.get("n_experts", 3)), em_iters=int(config.get("em_iters", 6))
            )
        if model_id == "M13":
            return models_extra.KoopmanLift(
                lift_dim=int(config.get("lift_dim", 32)),
                hidden=int(config.get("hidden", 64)),
                epochs=int(config.get("epochs", 40)),
            )
        if model_id == "M14":
            return models_extra.TemporalConvDirect(
                hidden=int(config.get("hidden", 64)), epochs=int(config.get("epochs", 40))
            )
        if model_id == "M16":
            return models_extra.PerNeuronAR2()
        if model_id == "M17":
            return models_extra.LatentSwitching(
                latent_dim=int(config.get("latent_dim", 6)),
                n_modes=int(config.get("n_modes", 2)),
                em_iters=int(config.get("em_iters", 6)),
            )
        if model_id == "M18":
            return models_extra.KernelRidgeDirect(
                lookback=int(config.get("lookback", 16)),
                max_samples=int(config.get("max_samples", 1800)),
            )
        return models_extra.DeepEnsemble(
            model_id="M09", n_neurons=n_neurons, config={**config, "n_members": int(config.get("n_members", 3))}
        )
    raise ValueError(f"unknown model id {model_id!r}")


class _HSDWrapper(Forecaster):
    """Adapter that exposes the V1 HSD models through the V2 interface."""

    family = "neural"
    lookback = 16

    def __init__(self, model_id: str, n_neurons: int, config: dict):
        self.name = model_id
        self.config = dict(config)
        self.n_neurons = n_neurons

    def fit(self, sequences, horizons, seed=0):
        from neurobranch.hsd.forecast import HSDForecaster

        full = self.name == "M10"
        self._inner = HSDForecaster(
            self.n_neurons,
            context_dependent=full,
            nonlinear_residual=full,
            epochs=int(self.config.get("epochs", 40)),
            seed=seed,
            length=16,
            dz=int(self.config.get("latent_dim", 8)),
            hidden=int(self.config.get("hidden", 64)),
            horizons=tuple(horizons),
        )
        self._inner.fit(sequences)
        self.loss_trace_ = list(self._inner.loss_trace)
        return self

    def predict(self, past, horizon):
        return self._inner.predict(past)[horizon]

    def n_parameters(self):
        return self._inner.n_parameters()
