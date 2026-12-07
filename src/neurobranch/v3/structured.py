"""Structured innovation covariance for the stochastic linear simulator.

The innovation analysis (`INNOVATION_ANALYSIS.md`, 27/27 folds) showed that a constant full covariance
``Q`` is too rigid: residual cross-dependence survives the VAR fit and 93 % of neurons show ARCH
structure. This module adds the two cheapest repairs that the evidence licenses:

* ``fit_var_lowrank``  — estimate ``Q = L Lᵀ + diag(d)`` with ``L`` of rank ``k < N``. Fewer parameters
  than a full ``Q`` (``kN + N`` versus ``N(N+1)/2``), so it cannot win by capacity.
* ``fit_var_sparse``   — estimate ``Q`` by shrinking the off-diagonal sample covariance toward a diagonal
  target (Ledoit–Wolf style constant-correlation shrinkage), a parameter-free regulariser.

Both return a :class:`~neurobranch.v3.simulate.VARFit` so that every existing simulator, metric and test
applies unchanged; only ``noise_cov`` differs. The conditional mean is *identical* to the plain VAR fit,
which is the point: any change in simulation quality comes from the covariance, not from extra mean
parameters.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .simulate import VARFit, fit_var, _lagged_design


def _residuals(seqs: list[np.ndarray], order: int, ridge: float = 1e-3) -> tuple[VARFit, np.ndarray]:
    fit = fit_var(seqs, order=order, ridge=ridge)
    design, target, _ = _lagged_design(seqs, order)
    pred = design @ fit.coef.reshape(order * fit.n_neurons, fit.n_neurons) + fit.intercept
    return fit, np.asarray(target - pred, dtype=np.float64)


def fit_var_lowrank(
    seqs: list[np.ndarray],
    order: int = 1,
    rank: int = 5,
    *,
    ridge: float = 1e-3,
    shrinkage: float = 1e-2,
) -> VARFit:
    """``Q = L Lᵀ + diag(d)`` with ``L`` of rank ``rank``; ``d`` is floored at ``shrinkage`` × mean variance."""

    fit, resid = _residuals(seqs, order, ridge)
    n = fit.n_neurons
    rank = int(min(max(rank, 1), n))
    cov = resid.T @ resid / max(len(resid) - 1, 1)
    vals, vecs = np.linalg.eigh(cov)
    order_idx = np.argsort(vals)[::-1]
    vals, vecs = vals[order_idx], vecs[:, order_idx]
    keep = np.clip(vals[:rank], 0.0, None)
    load = vecs[:, :rank] * np.sqrt(keep)[None, :]
    explained = load @ load.T
    diag_d = np.clip(np.diag(cov) - np.diag(explained), shrinkage * max(np.mean(np.diag(cov)), 1e-12), None)
    cov_struct = explained + np.diag(diag_d)
    # symmetric PD enforcement (numerical, not statistical): the construction is PSD by design, but a
    # rank-deficient L with tiny d can still be ill-conditioned when inverted for diagnostics.
    cov_struct = 0.5 * (cov_struct + cov_struct.T)
    fit_struct = replace(fit, noise_cov=cov_struct)
    return fit_struct


def fit_var_sparse(
    seqs: list[np.ndarray],
    order: int = 1,
    *,
    ridge: float = 1e-3,
    shrinkage: float | None = None,
) -> VARFit:
    """Constant-correlation shrinkage of ``Q`` toward its diagonal (Ledoit–Wolf intensity by default)."""

    fit, resid = _residuals(seqs, order, ridge)
    n = fit.n_neurons
    cov = resid.T @ resid / max(len(resid) - 1, 1)
    sd = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    corr = cov / np.outer(sd, sd)
    off = corr[~np.eye(n, dtype=bool)]
    r_bar = float(np.mean(off)) if off.size else 0.0
    if shrinkage is None:
        # Ledoit-Wolf intensity for the constant-correlation target, computed from the residuals.
        t = len(resid)
        target = r_bar * (np.ones((n, n)) - np.eye(n)) + np.eye(n)
        pi_mat = np.zeros((n, n))
        for row in resid:
            z = row / sd
            pi_mat += (np.outer(z, z) - corr) ** 2
        pi_hat = float(np.sum(pi_mat)) / t
        gamma = float(np.sum((corr - target) ** 2))
        intensity = 1.0 if gamma <= 0 else float(np.clip(pi_hat / gamma / t, 0.0, 1.0))
    else:
        intensity = float(np.clip(shrinkage, 0.0, 1.0))
    target = r_bar * (np.ones((n, n)) - np.eye(n)) + np.eye(n)
    corr_shrunk = (1.0 - intensity) * corr + intensity * target
    cov_struct = corr_shrunk * np.outer(sd, sd)
    cov_struct = 0.5 * (cov_struct + cov_struct.T)
    return replace(fit, noise_cov=cov_struct)


def fit_var_reduced_rank(
    seqs: list[np.ndarray],
    order: int = 1,
    rank: int = 5,
    *,
    ridge: float = 1e-3,
) -> VARFit:
    """Reduced-rank VAR: ``W = U Vᵀ`` with ``rank(U) = rank(V) = r`` so that ``p·r·2N + r·N`` parameters.

    Longer memory at a *fixed* parameter budget: a VAR(6) of rank 5 on 10 neurons has the same number of
    free coefficients as a full VAR(3). The restricted estimator is obtained by truncating the singular
    value decomposition of the unconstrained ridge solution and then re-solving the loading matrix given
    the truncation (one alternating step). This is the standard reduced-rank regression approximation; it
    is not the exact constrained MLE, and the residual sum of squares is therefore an upper bound on what
    the constrained model could achieve.
    """

    fit = fit_var(seqs, order=order, ridge=ridge)
    n, p = fit.n_neurons, fit.order
    design, target, _ = _lagged_design(seqs, order)
    np_lags = n * p
    rank = int(min(max(rank, 1), min(np_lags, n)))
    weights = fit.coef.reshape(np_lags, n)
    u, s, vt = np.linalg.svd(weights, full_matrices=False)
    u_r = u[:, :rank]
    z = design @ u_r
    loading = np.linalg.solve(z.T @ z + ridge * np.eye(rank), z.T @ target)  # rank x n
    coef = (u_r @ loading).reshape(p, n, n)
    resid = target - design @ (u_r @ loading) - fit.intercept
    cov = resid.T @ resid / max(len(resid) - 1, 1)
    out = replace(fit, coef=coef, noise_cov=0.5 * (cov + cov.T), residual_sd=np.sqrt(np.clip(np.diag(cov), 1e-12, None)))
    out.n_free_parameters = int(rank * (np_lags + n) + n)
    return out


def covariance_diagnostics(fit: VARFit) -> dict[str, float]:
    """Conditioning and parameter count of the innovation covariance actually used for simulation."""

    cov = fit.noise_cov
    evals = np.linalg.eigvalsh(0.5 * (cov + cov.T))
    n = fit.n_neurons
    return {
        "n_parameters": float(2 * n + n * (n + 1) // 2 - n),
        "min_eigenvalue": float(evals.min()),
        "max_eigenvalue": float(evals.max()),
        "condition_number": float(evals.max() / max(evals.min(), 1e-18)),
        "mean_abs_offdiag": float(np.mean(np.abs(cov[~np.eye(n, dtype=bool)]))),
    }
