"""Generative stochastic linear dynamics for NeuroBranch V3 (Gate C).

The V2 free-running harness rolled models forward using their **mean** prediction only
(``.research/neurobranch-v2/tools/free_running.py``), so a fitted VAR necessarily decayed to the
mean and the resulting "no model generates" conclusion was a property of the evaluation, not of the
model class. This module supplies correctly-simulated stochastic linear simulators: explicit process
innovations, an analytic stationary distribution, and the Lyapunov residual that certifies internal
consistency.

All estimators are closed-form (ridge least squares), so the whole benchmark is cheap on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

__all__ = [
    "VARFit",
    "fit_var",
    "stationary_cov",
    "lyapunov_residual",
    "simulate_var",
    "DynamicFactorFit",
    "fit_dynamic_factor",
    "simulate_dynamic_factor",
    "trajectory_metrics",
    "energy_score",
    "variogram_score",
]


# --------------------------------------------------------------------------------------- VAR


@dataclass
class VARFit:
    """VAR(p) in companion form with a full innovation covariance."""

    coef: np.ndarray  # [p, N, N], x_t = sum_i coef[i] @ x_{t-i} + mu + eps
    intercept: np.ndarray  # [N]
    noise_cov: np.ndarray  # [N, N]
    order: int
    n_neurons: int
    residual_sd: np.ndarray  # [N] marginal innovation scale (diagnostics)

    @property
    def n_parameters(self) -> int:
        return int(self.order * self.n_neurons**2 + self.n_neurons * (self.n_neurons + 1) // 2)

    # -- companion form ------------------------------------------------------------------
    def companion(self) -> np.ndarray:
        p, n = self.order, self.n_neurons
        a = np.zeros((p * n, p * n))
        a[:n, :] = np.concatenate(list(self.coef), axis=1)
        if p > 1:
            a[n:, :-n] = np.eye((p - 1) * n)
        return a

    def companion_noise(self) -> np.ndarray:
        p, n = self.order, self.n_neurons
        q = np.zeros((p * n, p * n))
        q[:n, :n] = self.noise_cov
        return q

    def spectral_radius(self) -> float:
        return float(np.max(np.abs(np.linalg.eigvals(self.companion()))))

    def one_step_predictions(self, seq: np.ndarray) -> np.ndarray:
        """Conditional means for ``t = order .. T-1`` given the observed history (no future data)."""

        x = np.asarray(seq, dtype=np.float64)
        p = self.order
        rows = np.stack([x[t - p : t][::-1].reshape(-1) for t in range(p, x.shape[0])])
        flat = rows @ np.concatenate(list(self.coef), axis=1).T
        return flat + self.intercept[None, :]


def _lagged_design(seqs: list[np.ndarray], p: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack ``[x_{t-1} ... x_{t-p}]`` rows and the corresponding targets."""

    rows, targets = [], []
    for arr in seqs:
        x = np.asarray(arr, dtype=np.float64)
        for t in range(p, x.shape[0]):
            rows.append(x[t - p : t][::-1].reshape(-1))  # newest lag first
            targets.append(x[t])
    return np.stack(rows), np.stack(targets), np.arange(len(targets))


def fit_var(seqs: list[np.ndarray], order: int = 1, ridge: float = 1e-3, *, center: bool = True) -> VARFit:
    """Ridge-regularised VAR(p) with an intercept and an explicitly estimated innovation covariance."""

    x = np.asarray(seqs[0], dtype=np.float64)
    n = x.shape[1]
    mu = np.mean(np.concatenate([np.asarray(s, dtype=np.float64) for s in seqs], axis=0), axis=0) if center else np.zeros(n)
    centred = [np.asarray(s, dtype=np.float64) - mu for s in seqs]
    design, target, _ = _lagged_design(centred, order)
    aug = np.concatenate([design, np.ones((design.shape[0], 1))], axis=1)
    gram = aug.T @ aug + ridge * np.eye(aug.shape[1])
    weights = np.linalg.solve(gram, aug.T @ target)
    w = weights[:-1]
    intercept = weights[-1]
    resid = target - aug @ weights
    coef = np.stack([w[i * n : (i + 1) * n].T for i in range(order)])  # [p, N, N]
    noise_cov = np.cov(resid.T)
    noise_cov = np.atleast_2d(noise_cov)
    return VARFit(
        coef=coef,
        intercept=intercept,
        noise_cov=noise_cov,
        order=order,
        n_neurons=n,
        residual_sd=np.sqrt(np.maximum(np.diag(noise_cov), 1e-12)),
    )


def stationary_cov(fit: VARFit) -> np.ndarray:
    """State covariance of the companion process: solves ``P = A P Aᵀ + Q``."""

    a = fit.companion()
    q = fit.companion_noise()
    return solve_discrete_lyapunov(a, q)


def lyapunov_residual(fit: VARFit) -> float:
    """Relative residual of the discrete Lyapunov equation; a simulator must be internally consistent."""

    a, q = fit.companion(), fit.companion_noise()
    p = stationary_cov(fit)
    return float(np.linalg.norm(p - a @ p @ a.T - q) / max(np.linalg.norm(p), 1e-12))


def simulate_var(
    fit: VARFit,
    n_steps: int,
    *,
    samples: int = 20,
    rng: np.random.Generator,
    history: np.ndarray | None = None,
    burn_in: int = 100,
) -> np.ndarray:
    """Simulate ``samples`` independent trajectories with process innovations.

    ``history`` (``[p, N]``, newest last) seeds the recursion from the conditioning window; without
    it the trajectory is started from the stationary distribution after a burn-in.
    """

    n, p = fit.n_neurons, fit.order
    chol = np.linalg.cholesky(fit.noise_cov + 1e-12 * np.eye(n))
    if history is None:
        state = np.zeros((samples, p, n))
        burn = burn_in
        start = 0
    else:
        hist = np.asarray(history, dtype=np.float64)
        state = np.repeat(hist[::-1][None, ...], samples, axis=0)  # newest first
        burn = 0
        start = 0

    out = np.zeros((samples, n_steps, n))
    total = burn + n_steps
    for t in range(total):
        eps = rng.standard_normal((samples, n)) @ chol.T
        nxt = fit.intercept + eps
        for i in range(p):
            nxt = nxt + state[:, i, :] @ fit.coef[i].T
        state = np.concatenate([nxt[:, None, :], state[:, :-1, :]], axis=1)
        if t >= start + burn:
            out[:, t - burn, :] = nxt
    return out


# ------------------------------------------------------------------------- dynamic factor


@dataclass
class DynamicFactorFit:
    """``x_t = L f_t + e_t`` with ``f_{t+1} = A f_t + eta_t`` and diagonal uniqueness."""

    loadings: np.ndarray  # [N, k]
    transition: np.ndarray  # [k, k]
    factor_noise: np.ndarray  # [k, k]
    uniqueness: np.ndarray  # [N]
    mean: np.ndarray  # [N]
    rank: int

    @property
    def n_parameters(self) -> int:
        n, k = self.loadings.shape
        return int(n * k + k * k + k * (k + 1) // 2 + n)


def fit_dynamic_factor(seqs: list[np.ndarray], rank: int = 6, ridge: float = 1e-3) -> DynamicFactorFit:
    x = np.concatenate([np.asarray(s, dtype=np.float64) for s in seqs], axis=0)
    mu = x.mean(axis=0)
    xc = x - mu
    cov = np.cov(xc.T)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1][:rank]
    loadings = vecs[:, order] * np.sqrt(np.maximum(vals[order], 1e-12))[None, :]
    uniqueness = np.maximum(np.diag(cov) - np.sum(loadings**2, axis=1), 1e-6)
    # factor scores by generalised least squares with diagonal uniqueness
    prec = np.diag(1.0 / uniqueness)
    scores = np.linalg.solve(loadings.T @ prec @ loadings + ridge * np.eye(rank), loadings.T @ prec @ xc.T).T
    shift = scores[:-1]
    target = scores[1:]
    trans = np.linalg.solve(shift.T @ shift + ridge * np.eye(rank), shift.T @ target).T
    factor_noise = np.cov((target - shift @ trans.T).T)
    return DynamicFactorFit(
        loadings=loadings,
        transition=atleast2d(trans),
        factor_noise=atleast2d(factor_noise),
        uniqueness=uniqueness,
        mean=mu,
        rank=rank,
    )


def atleast2d(a: np.ndarray) -> np.ndarray:
    return np.atleast_2d(np.asarray(a, dtype=np.float64))


def simulate_dynamic_factor(
    fit: DynamicFactorFit,
    n_steps: int,
    *,
    samples: int = 20,
    rng: np.random.Generator,
    history: np.ndarray | None = None,
    burn_in: int = 100,
) -> np.ndarray:
    n, k = fit.loadings.shape
    chol_f = np.linalg.cholesky(fit.factor_noise + 1e-12 * np.eye(k))
    obs_chol = np.diag(np.sqrt(fit.uniqueness))

    if history is None:
        state = np.zeros((samples, k))
        burn = burn_in
    else:
        hist = np.asarray(history, dtype=np.float64) - fit.mean
        prec = np.diag(1.0 / fit.uniqueness)
        f = np.linalg.solve(fit.loadings.T @ prec @ fit.loadings + 1e-6 * np.eye(k), fit.loadings.T @ prec @ hist.T).T
        state = f[-1][None, :]
        burn = 0

    out = np.zeros((samples, n_steps, n))
    for t in range(burn + n_steps):
        eta = rng.standard_normal((samples, k)) @ chol_f.T
        state = state @ fit.transition.T + eta
        obs = state @ fit.loadings.T + rng.standard_normal((samples, n)) @ obs_chol.T + fit.mean
        if t >= burn:
            out[:, t - burn, :] = obs
    return out


# ------------------------------------------------------------------------------- metrics


def energy_score(obs: np.ndarray, samples: np.ndarray) -> float:
    """Multivariate energy score (beta = 1) between one observation and an ensemble.

    ``obs`` ``[T, N]``; ``samples`` ``[M, T, N]``. Lower is better. Computed with dot products so
    the cost is O(M^2 T N) time and O(M^2 T) memory instead of materialising ``M^2 T N`` distances.
    """

    sq = np.einsum("mtn,mtn->mt", samples, samples)  # [M, T]
    obs_sq = np.einsum("tn,tn->t", obs, obs)  # [T]
    cross_obs = np.einsum("mtn,tn->mt", samples, obs)  # [M, T]
    dist_obs = np.sqrt(np.maximum(sq - 2 * cross_obs + obs_sq[None, :], 0.0))
    term1 = float(dist_obs.mean())

    gram = np.einsum("mtn,ktn->mkt", samples, samples)  # [M, M, T]
    d2 = sq[:, None, :] + sq[None, :, :] - 2 * gram
    pair = float(np.sqrt(np.maximum(d2, 0.0)).mean())
    return term1 - 0.5 * pair


def variogram_score(obs: np.ndarray, samples: np.ndarray, *, p: float = 0.5, max_pairs: int = 256, seed: int = 0) -> float:
    """Variogram score on a fixed random subset of neuron pairs (documented approximation)."""

    t, n = obs.shape
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, max_pairs)
    j = rng.integers(0, n, max_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    obs_v = np.abs(obs[:, i] - obs[:, j]) ** p
    sim_v = (np.abs(samples[:, :, i] - samples[:, :, j]) ** p).mean(axis=0)
    return float(np.abs(obs_v - sim_v).mean())


def _acf(x: np.ndarray, lag: int) -> np.ndarray:
    x = x - x.mean(axis=0, keepdims=True)
    denom = (x * x).mean(axis=0)
    num = (x[lag:] * x[:-lag]).mean(axis=0)
    return num / np.maximum(denom, 1e-12)


def trajectory_metrics(obs: np.ndarray, samples: np.ndarray, *, min_sd: float = 0.01) -> dict[str, float]:
    """Dynamical fidelity metrics for one rollout ensemble against one observed trajectory.

    Neurons whose observed block is (near-)constant are excluded: with the ``filled`` panel those
    are zero-filled unlabelled columns, and including them inflates every covariance and variance
    ratio by an arbitrary factor. The number of excluded neurons is reported as ``n_excluded``.
    """

    keep = obs.std(axis=0) >= min_sd
    if keep.sum() < 2:
        keep = np.ones(obs.shape[1], dtype=bool)
    n_excluded = int((~keep).sum())
    obs = obs[:, keep]
    samples = samples[:, :, keep]

    mean = samples.mean(axis=0)
    var_obs = obs.var(axis=0)
    var_sim = samples.var(axis=1).mean(axis=0)
    # pooled ratio (robust): a mean of per-neuron ratios is dominated by the quietest neurons
    var_ratio = float(var_sim.sum() / max(var_obs.sum(), 1e-8))
    var_ratio_median = float(np.median(var_sim / np.maximum(var_obs, 1e-8)))

    # --- distributional statistics: pooled over the ensemble, not over the ensemble mean -------
    # The ensemble mean of a conditioned stochastic process decays to the stationary mean, so
    # statistics of that mean describe the conditional mean, not the generative distribution.
    pooled = samples.reshape(-1, samples.shape[2])

    acf_sim = float(np.mean([np.abs(np.mean([_acf(samples[m], k) for m in range(samples.shape[0])], axis=0) - _acf(obs, k)).mean() for k in (1, 2, 3)]))

    def _corr(a: np.ndarray) -> np.ndarray:
        s = a.std(axis=0, keepdims=True) + 1e-8
        return np.cov((a / s).T)

    corr_obs, corr_sim = _corr(obs), _corr(pooled)
    cov_err = float(np.linalg.norm(corr_sim - corr_obs) / max(np.linalg.norm(corr_obs), 1e-8))

    def _psd(a: np.ndarray) -> np.ndarray:
        f = np.fft.rfft(a - a.mean(axis=0, keepdims=True), axis=0)
        return (np.abs(f) ** 2).mean(axis=0)

    p_obs = _psd(obs)
    p_sim = np.mean([_psd(samples[m]) for m in range(samples.shape[0])], axis=0)
    psd_err = float(np.mean(np.abs(np.log((p_sim + 1e-12) / (p_obs + 1e-12)))))

    def _eff_dim(a: np.ndarray) -> float:
        vals = np.linalg.eigvalsh(np.cov(a.T))
        vals = np.maximum(vals, 0.0)
        return float(vals.sum() ** 2 / max((vals**2).sum(), 1e-24))

    drift = float(np.abs(mean[-50:].mean(axis=0) - obs[-50:].mean(axis=0)).mean())
    growth = float(
        (np.log(np.linalg.norm(mean[-1] - obs.mean(axis=0)) + 1e-8) - np.log(np.linalg.norm(mean[0] - obs.mean(axis=0)) + 1e-8))
        / max(len(mean) - 1, 1)
    )
    return {
        "var_ratio": var_ratio,
        "var_ratio_median": var_ratio_median,
        "acf_error": acf_sim,
        "acf_error_mean_traj": float(np.mean([np.abs(_acf(mean, k) - _acf(obs, k)).mean() for k in (1, 2, 3)])),
        "cov_error": cov_err,
        "cov_error_mean_traj": float(np.linalg.norm(_corr(mean) - corr_obs) / max(np.linalg.norm(corr_obs), 1e-8)),
        "psd_error": psd_err,
        "eff_dim_sim": _eff_dim(pooled),
        "eff_dim_obs": _eff_dim(obs),
        "drift": drift,
        "divergence": growth,
        "energy": energy_score(obs, samples),
        "variogram": variogram_score(obs, samples),
        "n_excluded": float(n_excluded),
    }
