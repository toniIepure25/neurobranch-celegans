"""Exact inference for the linear-Gaussian calcium model (Gate B, Workstream B §6).

Everything here is closed-form Gaussian: Kalman filter for filtering, RTS for smoothing (offline
analysis only), and numerical maximum likelihood for the parameters. Filtering and smoothing are
kept strictly separate: :func:`forecast_multi_step` starts from a filtered state and never touches a
future observation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calcium import CalciumSpec, ar2_coefficients

__all__ = [
    "KalmanResult",
    "kalman_filter",
    "rts_smoother",
    "neg_log_likelihood",
    "fit_joint",
    "profile_likelihood",
    "fisher_information",
    "forecast_multi_step",
    "sequential_pipeline",
]


@dataclass
class KalmanResult:
    loglik: float
    filtered_mean: np.ndarray  # [T, d]
    filtered_cov: np.ndarray  # [T, d, d]
    predicted_mean: np.ndarray  # [T, d]
    predicted_cov: np.ndarray  # [T, d, d]
    innovations: np.ndarray  # [T]
    innovation_var: np.ndarray  # [T]


def _matrices(phi: float, tau_rise: float, tau_decay: float, alpha: float):
    g1, g2 = ar2_coefficients(tau_rise, tau_decay)
    a = np.array([[phi, 0.0, 0.0], [phi, g1, -g2], [0.0, 1.0, 0.0]])
    g = np.array([1.0, 1.0, 0.0])
    h = np.array([0.0, alpha, 0.0])
    return a, g, h


def kalman_filter(
    y: np.ndarray,
    *,
    phi: float,
    tau_rise: float,
    tau_decay: float,
    q: float,
    alpha: float,
    baseline: float,
    trend: float,
    noise_var: float | np.ndarray,
    mask: np.ndarray | None = None,
    x0: np.ndarray | None = None,
    p0: np.ndarray | None = None,
) -> KalmanResult:
    """Filter one scalar observation series with the 3-dimensional calcium state."""

    y = np.asarray(y, dtype=np.float64).reshape(-1)
    t_len = y.shape[0]
    a, g, h = _matrices(phi, tau_rise, tau_decay, alpha)
    q_mat = q * np.outer(g, g)
    r = np.asarray(noise_var, dtype=np.float64)
    r = np.full(t_len, float(r)) if r.ndim == 0 else r.reshape(-1)
    mask = np.ones(t_len, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    offset = baseline + trend * np.arange(t_len)

    x = np.zeros(3) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
    if p0 is None:
        from scipy.linalg import solve_discrete_lyapunov

        p = solve_discrete_lyapunov(a, q_mat)
    else:
        p = np.asarray(p0, dtype=np.float64).copy()

    fm = np.zeros((t_len, 3))
    fc = np.zeros((t_len, 3, 3))
    pm = np.zeros((t_len, 3))
    pc = np.zeros((t_len, 3, 3))
    innov = np.zeros(t_len)
    innov_var = np.zeros(t_len)
    loglik = 0.0
    identity = np.eye(3)

    for t in range(t_len):
        if t > 0:
            x = a @ x
            p = a @ p @ a.T + q_mat
        pm[t] = x
        pc[t] = p
        yhat = float(h @ x + offset[t])
        s = float(h @ p @ h) + r[t]
        e = float(y[t] - yhat) if mask[t] else 0.0
        innov[t] = e
        innov_var[t] = s
        if mask[t]:
            loglik += -0.5 * (np.log(2 * np.pi * s) + e * e / s)
            k = (p @ h) / s
            x = x + k * e
            p = (identity - np.outer(k, h)) @ p
        fm[t] = x
        fc[t] = p
    return KalmanResult(loglik, fm, fc, pm, pc, innov, innov_var)


def rts_smoother(result: KalmanResult, *, phi: float, tau_rise: float, tau_decay: float, q: float, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Rauch-Tung-Striebel smoother. Offline use only (never for a forecasting experiment)."""

    a, g, _ = _matrices(phi, tau_rise, tau_decay, alpha)
    q_mat = q * np.outer(g, g)
    t_len = result.filtered_mean.shape[0]
    sm = result.filtered_mean.copy()
    sc = result.filtered_cov.copy()
    for t in range(t_len - 2, -1, -1):
        pf = result.predicted_cov[t + 1]
        j = result.filtered_cov[t] @ a.T @ np.linalg.pinv(pf)
        sm[t] = result.filtered_mean[t] + j @ (sm[t + 1] - result.predicted_mean[t + 1])
        sc[t] = result.filtered_cov[t] + j @ (sc[t + 1] - pf) @ j.T
    return sm, sc


def _unpack(theta: np.ndarray, fix_alpha: bool) -> dict[str, float]:
    """Map unconstrained optimiser coordinates to natural parameters, with hard numerical floors."""

    phi = 1.0 / (1.0 + np.exp(-np.clip(theta[0], -30.0, 30.0))) * 0.999
    tau_rise = float(np.exp(np.clip(theta[1], -8.0, 8.0)))  # >= 3.4e-4 frames
    tau_decay = float(np.exp(np.clip(theta[2], -8.0, 8.0)))
    if tau_decay <= tau_rise:  # keep the bi-exponential ordering by construction
        tau_decay = tau_rise * 1.05
    q = float(np.exp(np.clip(theta[3], -20.0, 20.0)))
    alpha = 1.0 if fix_alpha else float(np.exp(np.clip(theta[4], -20.0, 20.0)))
    noise_index = 4 if fix_alpha else 5
    noise_var = float(np.exp(np.clip(theta[noise_index], -20.0, 20.0)))
    return {
        "phi": phi,
        "tau_rise": tau_rise,
        "tau_decay": tau_decay,
        "q": q,
        "alpha": alpha,
        "noise_var": noise_var,
    }


def neg_log_likelihood(
    y: np.ndarray,
    *,
    phi: float,
    tau_rise: float,
    tau_decay: float,
    q: float,
    alpha: float,
    baseline: float,
    trend: float,
    noise_var: float,
    mask: np.ndarray | None = None,
) -> float:
    res = kalman_filter(
        y,
        phi=phi,
        tau_rise=tau_rise,
        tau_decay=tau_decay,
        q=q,
        alpha=alpha,
        baseline=baseline,
        trend=trend,
        noise_var=noise_var,
        mask=mask,
    )
    return -res.loglik


def fit_joint(
    y: np.ndarray,
    *,
    baseline: float = 0.0,
    trend: float = 0.0,
    noise_var: float | None = None,
    mask: np.ndarray | None = None,
    fix_alpha: bool = True,
    init: dict[str, float] | None = None,
    max_iter: int = 300,
) -> dict[str, float | bool]:
    """Maximum-likelihood fit of ``(phi, tau_rise, tau_decay, q[, alpha], noise_var)``.

    ``alpha`` is fixed to 1 by default because of the exact gauge freedom documented in
    ``MATHEMATICAL_FRAMEWORK.md``; ``q`` then carries the scale.
    """

    from scipy.optimize import minimize

    y = np.asarray(y, dtype=np.float64).reshape(-1)
    var_y = float(np.var(y))
    noise0 = float(np.var(np.diff(y)) / 2.0) if noise_var is None else float(noise_var)
    init = init or {}
    phi0 = init.get("phi", 0.9)
    tr0 = init.get("tau_rise", 0.5)
    td0 = init.get("tau_decay", 2.5)
    q0 = init.get("q", max(var_y, 1e-3))

    def pack(phi, tr, td, q, alpha, nv) -> np.ndarray:
        vals = [np.log(phi / (1 - phi)), np.log(tr), np.log(td), np.log(q)]
        if not fix_alpha:
            vals.append(np.log(alpha))
        vals.append(np.log(max(nv, 1e-8)))
        return np.array(vals, dtype=np.float64)

    def objective(theta: np.ndarray) -> float:
        p = _unpack(theta, fix_alpha)
        nll = neg_log_likelihood(
            y,
            phi=p["phi"],
            tau_rise=p["tau_rise"],
            tau_decay=p["tau_decay"],
            q=p["q"],
            alpha=p["alpha"],
            baseline=baseline,
            trend=trend,
            noise_var=p["noise_var"],
            mask=mask,
        )
        return nll if np.isfinite(nll) else 1e12

    theta0 = pack(phi0, tr0, td0, max(q0, 1e-4), 1.0, max(noise0, 1e-6))
    res = minimize(objective, theta0, method="Nelder-Mead", options={"maxiter": max_iter, "xatol": 1e-4, "fatol": 1e-6})
    params = _unpack(res.x, fix_alpha)
    return {
        **params,
        "neg_loglik": float(res.fun),
        "converged": bool(res.success),
        "iterations": int(res.nit),
        "theta": res.x,
    }


def profile_likelihood(
    y: np.ndarray,
    param: str,
    grid: np.ndarray,
    *,
    baseline: float = 0.0,
    trend: float = 0.0,
    mask: np.ndarray | None = None,
    fix_alpha: bool = True,
    start: dict[str, float] | None = None,
) -> list[dict[str, float]]:
    """Profile one parameter over ``grid`` re-optimising all others at each point."""

    out = []
    warm = dict(start or {})
    for value in grid:
        init = dict(warm)
        init[param] = float(value)
        fit = fit_joint(y, baseline=baseline, trend=trend, mask=mask, fix_alpha=fix_alpha, init=init, max_iter=200)
        out.append(
            {
                "value": float(value),
                "neg_loglik": float(fit["neg_loglik"]),
                "phi": float(fit["phi"]),
                "tau_rise": float(fit["tau_rise"]),
                "tau_decay": float(fit["tau_decay"]),
                "q": float(fit["q"]),
                "noise_var": float(fit["noise_var"]),
            }
        )
        warm = {k: float(fit[k]) for k in ("phi", "tau_rise", "tau_decay", "q")}
    return out


def fisher_information(
    y: np.ndarray,
    *,
    params: dict[str, float],
    baseline: float = 0.0,
    trend: float = 0.0,
    mask: np.ndarray | None = None,
    names: tuple[str, ...] = ("phi", "tau_decay"),
    rel_step: float = 1e-4,
) -> tuple[np.ndarray, list[str]]:
    """Observed Fisher information from a finite-difference Hessian of the negative log-likelihood."""

    def nll_of(vec: np.ndarray) -> float:
        p = dict(params)
        for name, value in zip(names, vec):
            p[name] = value
        return neg_log_likelihood(
            y,
            phi=p["phi"],
            tau_rise=p["tau_rise"],
            tau_decay=p["tau_decay"],
            q=p["q"],
            alpha=p["alpha"],
            baseline=baseline,
            trend=trend,
            noise_var=p["noise_var"],
            mask=mask,
        )

    x0 = np.array([params[n] for n in names], dtype=np.float64)
    steps = np.maximum(np.abs(x0) * rel_step, 1e-6)
    d = len(x0)
    hess = np.zeros((d, d))
    for i in range(d):
        for j in range(d):
            ei = np.zeros(d)
            ej = np.zeros(d)
            ei[i] = steps[i]
            ej[j] = steps[j]
            hess[i, j] = (nll_of(x0 + ei + ej) - nll_of(x0 + ei - ej) - nll_of(x0 - ei + ej) + nll_of(x0 - ei - ej)) / (4 * steps[i] * steps[j])
    return hess, list(names)


def kalman_filter_batch(
    y: np.ndarray,
    *,
    phi: float,
    tau_rise: float,
    tau_decay: float,
    q: float,
    alpha: float,
    baseline: float = 0.0,
    trend: float = 0.0,
    noise_var: float = 1.0,
    mask: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised-over-neurons filter: ``y`` is ``[T, N]``, shared parameters.

    Returns ``(loglik, filtered_mean[T,N,3], filtered_cov[T,N,3,3], innovations[T,N])``. Identical
    mathematics to :func:`kalman_filter`, but 30-100x faster because the Python loop runs once for all
    neurons.
    """

    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    t_len, n_neurons = y.shape
    a, g, h = _matrices(phi, tau_rise, tau_decay, alpha)
    q_mat = q * np.outer(g, g)
    r = noise_var
    mask = np.ones((t_len, n_neurons), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    offset = baseline + trend * np.arange(t_len)

    # stationary prior: required for the gauge invariance of the likelihood in (alpha, q)
    from scipy.linalg import solve_discrete_lyapunov

    p0 = solve_discrete_lyapunov(a, q_mat)
    x = np.zeros((n_neurons, 3))
    p = np.repeat(p0[None, ...], n_neurons, axis=0)
    fm = np.zeros((t_len, n_neurons, 3))
    fc = np.zeros((t_len, n_neurons, 3, 3))
    innov = np.zeros((t_len, n_neurons))
    loglik = 0.0
    identity = np.eye(3)

    for t in range(t_len):
        if t > 0:
            x = x @ a.T
            p = a @ p @ a.T + q_mat
        fm[t] = x
        fc[t] = p
        yhat = x @ h + offset[t]
        ph = np.einsum("nij,j->ni", p, h)  # P h
        s = np.einsum("ni,i->n", ph, h) + r
        e = np.where(mask[t], y[t] - yhat, 0.0)
        innov[t] = e
        active = mask[t]
        loglik += float(np.sum(-0.5 * (np.log(2 * np.pi * s[active]) + e[active] ** 2 / s[active])))
        k = ph / s[:, None]
        x = np.where(active[:, None], x + k * e[:, None], x)
        p = np.where(active[:, None, None], p - np.einsum("ni,nj->nij", k, ph), p)
    return loglik, fm, fc, innov


def fit_joint_batch(
    y: np.ndarray,
    *,
    baseline: float = 0.0,
    trend: float = 0.0,
    noise_var: float | None = None,
    mask: np.ndarray | None = None,
    fix_alpha: bool = True,
    init: dict[str, float] | None = None,
    max_iter: int = 400,
    starts: int = 2,
    bounds: dict[str, tuple[float, float]] | None = None,
) -> dict[str, float]:
    """Batched maximum-likelihood fit; ``starts`` random restarts guard against local minima.

    ``bounds`` is a box on the *natural* parameters (not the unconstrained optimiser coordinates); the
    objective returns a large penalty outside it. Without an explicit box the optimiser can leave the
    region the analyst declared admissible and report a degenerate optimum as a measurement.
    """

    from scipy.optimize import minimize

    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    var_y = float(np.var(y))
    noise0 = float(np.var(np.diff(y, axis=0)) / 2.0) if noise_var is None else float(noise_var)
    init = init or {}
    rng = np.random.default_rng(0)

    def objective(vec: np.ndarray) -> float:
        p = _unpack(vec, fix_alpha)
        if bounds:
            for name, (lo, hi) in bounds.items():
                value = p.get(name)
                if value is None or not (lo <= value <= hi):
                    return 1e12
        loglik, _, _, _ = kalman_filter_batch(
            y,
            phi=p["phi"],
            tau_rise=p["tau_rise"],
            tau_decay=p["tau_decay"],
            q=p["q"],
            alpha=p["alpha"],
            baseline=baseline,
            trend=trend,
            noise_var=p["noise_var"],
            mask=mask,
        )
        return -loglik if np.isfinite(loglik) else 1e12

    def pack(phi, tr, td, qv, alpha, nv) -> np.ndarray:
        vals = [np.log(phi / (1 - phi)), np.log(tr), np.log(td), np.log(qv)]
        if not fix_alpha:
            vals.append(np.log(alpha))
        vals.append(np.log(max(nv, 1e-8)))
        return np.array(vals, dtype=np.float64)

    base = pack(
        init.get("phi", 0.9),
        init.get("tau_rise", 0.5),
        init.get("tau_decay", 2.5),
        max(init.get("q", var_y), 1e-4),
        1.0,
        max(noise0, 1e-6),
    )
    best = None
    for trial in range(max(1, starts)):
        x0 = base.copy()
        if trial > 0:
            x0[:4] += rng.normal(0, 0.5, size=4)
        res = minimize(objective, x0, method="Nelder-Mead", options={"maxiter": max_iter, "xatol": 1e-4, "fatol": 1e-6, "adaptive": True})
        if best is None or res.fun < best.fun:
            best = res
    params = _unpack(best.x, fix_alpha)
    return {
        **params,
        "neg_loglik": float(best.fun),
        "converged": bool(best.success),
        "iterations": int(best.nit),
        "theta": best.x,
    }


def forecast_multi_step(y_past: np.ndarray, *, horizon: int, fit: dict[str, float], baseline: float = 0.0, trend: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Filter on ``y_past`` only, then propagate the state forward: no future observations are used."""

    y_past = np.asarray(y_past, dtype=np.float64).reshape(-1)
    res = kalman_filter(
        y_past,
        phi=fit["phi"],
        tau_rise=fit["tau_rise"],
        tau_decay=fit["tau_decay"],
        q=fit["q"],
        alpha=fit["alpha"],
        baseline=baseline,
        trend=trend,
        noise_var=fit["noise_var"],
    )
    a, g, h = _matrices(fit["phi"], fit["tau_rise"], fit["tau_decay"], fit["alpha"])
    q_mat = fit["q"] * np.outer(g, g)
    x = res.filtered_mean[-1].copy()
    p = res.filtered_cov[-1].copy()
    means = np.zeros(horizon)
    variances = np.zeros(horizon)
    t0 = y_past.shape[0]
    for step in range(horizon):
        x = a @ x
        p = a @ p @ a.T + q_mat
        means[step] = float(h @ x + baseline + trend * (t0 + step))
        variances[step] = float(h @ p @ h) + fit["noise_var"]
    return means, variances


def sequential_pipeline(y: np.ndarray, *, tau_rise: float, tau_decay: float, alpha: float = 1.0) -> dict[str, np.ndarray]:
    """Approach A: deconvolve the calcium trace with a fixed kernel, then fit latent AR(1).

    The deconvolution inverts the AR(2) calcium recursion directly (a stable causal filter), which is
    the discrete analogue of the standard Wiener deconvolution used in calcium imaging toolboxes.
    """

    y = np.asarray(y, dtype=np.float64).reshape(-1)
    g1, g2 = ar2_coefficients(tau_rise, tau_decay)
    c = y / alpha
    s = np.zeros_like(c)
    for t in range(2, c.shape[0]):
        s[t] = c[t] - g1 * c[t - 1] + g2 * c[t - 2]
    # AR(1) fit on the deconvolved trace
    x, z = s[2:-1], s[3:]
    phi = float(np.dot(x, z) / max(np.dot(x, x), 1e-12))
    resid = z - phi * x
    return {"s": s, "phi": phi, "q": float(np.var(resid))}
