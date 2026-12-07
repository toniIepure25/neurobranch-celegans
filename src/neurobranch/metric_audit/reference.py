"""Direct mathematical reference implementations for the V13-A audit.

No production metric module is imported here.  The functions intentionally use
explicit loops where the production code uses vectorised shortcuts, so that
agreement is evidence about the formula rather than shared code.

Conventions
-----------
* ``y_1..y_H`` are observations at future times ``t+1..t+H``; there is no
  current-time observation in this vector.
* Observation vectors are flattened horizon-major, neuron-minor:
  ``[y_1[0],...,y_1[m-1], y_2[0],...]``.
* Covariances are absolute-coordinate covariances, not residual covariances.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_discrete_lyapunov
from scipy.stats import chi2, norm

REFERENCE_VERSION = "v13a-ref-1.0"


@dataclass(frozen=True)
class RefLaw:
    means: np.ndarray
    covariances: np.ndarray
    joint_mean: np.ndarray
    joint_covariance: np.ndarray
    state_covariances: np.ndarray


def _square(mat, name: str) -> np.ndarray:
    a = np.asarray(mat, float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"{name}: expected square matrix, got {a.shape}")
    return a


def joint_law(
    A,
    G,
    Q,
    P0,
    H,
    R,
    offset,
    initial_mean,
    horizon: int,
) -> RefLaw:
    """Independent state recursion and full cross-horizon observation law."""
    A = _square(A, "A")
    G = np.asarray(G, float)
    Q = _square(Q, "Q")
    P0 = _square(P0, "P0")
    H = np.asarray(H, float)
    R = _square(R, "R")
    offset = np.asarray(offset, float).reshape(-1)
    x = np.asarray(initial_mean, float).reshape(-1)
    n = A.shape[0]
    m = H.shape[0]
    if G.ndim != 2 or G.shape[0] != n or G.shape[1] != Q.shape[0]:
        raise ValueError("G shape incompatible with A/Q")
    if H.shape[1] != n or x.size != n:
        raise ValueError("H/initial_mean shape incompatible with A")
    if R.shape != (m, m):
        raise ValueError("R shape incompatible with H")
    q = G @ Q @ G.T
    means = np.empty((horizon, m))
    covs = np.empty((horizon, m, m))
    P = P0.copy()
    states = np.empty((horizon + 1, n, n))
    states[0] = P
    for k in range(horizon):
        x = A @ x
        P = A @ P @ A.T + q
        means[k] = H @ x + offset
        covs[k] = H @ P @ H.T + R
        states[k + 1] = P
    joint = np.zeros((horizon * m, horizon * m))
    for i in range(1, horizon + 1):
        for j in range(1, i + 1):
            d = i - j
            Phi = np.eye(n)
            for _ in range(d):
                Phi = A @ Phi
            block = Phi @ states[j]
            obs = H @ block @ H.T
            if i == j:
                obs = obs + R
            bi = (i - 1) * m
            bj = (j - 1) * m
            joint[bi : bi + m, bj : bj + m] = obs
            joint[bj : bj + m, bi : bi + m] = obs.T
    return RefLaw(
        means=means,
        covariances=covs,
        joint_mean=means.reshape(-1),
        joint_covariance=joint,
        state_covariances=states,
    )


def marginal_interval(mean, covariance, level: float = 0.90):
    mu = np.asarray(mean, float).reshape(-1)
    S = _square(covariance, "covariance")
    if S.shape[0] != mu.size:
        raise ValueError("covariance/mean mismatch")
    z = float(norm.ppf(0.5 + 0.5 * level))
    half = z * np.sqrt(np.maximum(np.diag(S), 0.0))
    return mu - half, mu + half


def coverage_marginal(truth, mean, covariance, level: float = 0.90) -> float:
    y = np.asarray(truth, float).reshape(-1)
    lo, hi = marginal_interval(mean, covariance, level)
    return float(np.mean((lo <= y) & (y <= hi)))


def _region_stats(covariance, level: float, atol: float = 1e-10):
    S = 0.5 * (_square(covariance, "covariance") + _square(covariance, "covariance").T)
    ev, V = np.linalg.eigh(S)
    scale = max(1.0, float(np.max(np.abs(ev))) if ev.size else 1.0)
    tol = max(atol, 1e-12 * scale)
    keep = ev > tol
    rank = int(keep.sum())
    thr = float(chi2.ppf(level, rank)) if rank else 0.0
    if rank:
        pinv = (V[:, keep] / ev[keep]) @ V[:, keep].T
    else:
        pinv = np.zeros_like(S)
    return ev, V, keep, rank, thr, pinv


def coverage_simultaneous(truth, mean, covariance, level: float = 0.90, support_atol: float = 1e-8) -> bool:
    """Absolute-coordinate Gaussian ellipsoid; off-support observations fail."""
    y = np.asarray(truth, float).reshape(-1)
    mu = np.asarray(mean, float).reshape(-1)
    if y.size != mu.size:
        raise ValueError("truth/mean mismatch")
    ev, V, keep, rank, thr, pinv = _region_stats(covariance, level)
    d = y - mu
    if rank == 0:
        return bool(np.linalg.norm(d) <= support_atol)
    projected = V[:, keep] @ (V[:, keep].T @ d)
    residual = d - projected
    if np.linalg.norm(residual) > support_atol * max(1.0, np.linalg.norm(d)):
        return False
    return bool(float(d @ pinv @ d) <= thr + 1e-12)


def coverage_trajectory(truth, means, joint_covariance, level: float = 0.90) -> bool:
    y = np.asarray(truth, float).reshape(-1)
    mu = np.asarray(means, float).reshape(-1)
    if y.size != mu.size:
        raise ValueError("trajectory truth/mean mismatch")
    return coverage_simultaneous(y, mu, joint_covariance, level)


def coverage_trajectory_cholesky(truth, means, joint_covariance, level: float = 0.90) -> bool:
    """Fast full-rank trajectory check; falls back to the support-aware eig path."""
    y = np.asarray(truth, float).reshape(-1)
    mu = np.asarray(means, float).reshape(-1)
    if y.size != mu.size:
        raise ValueError("trajectory truth/mean mismatch")
    S = 0.5 * (_square(joint_covariance, "joint_covariance") + _square(joint_covariance, "joint_covariance").T)
    try:
        L = np.linalg.cholesky(S)
        z = np.linalg.solve(L, y - mu)
        return bool(float(z @ z) <= float(chi2.ppf(level, y.size)))
    except np.linalg.LinAlgError:
        return coverage_simultaneous(y, mu, S, level)


def gaussian_nll(mean, truth, covariance, *, ridge: float = 0.0) -> float:
    mu = np.asarray(mean, float).reshape(-1)
    y = np.asarray(truth, float).reshape(-1)
    S = _square(covariance, "covariance")
    if S.shape[0] != mu.size:
        raise ValueError("covariance/mean mismatch")
    if ridge:
        S = S + ridge * np.eye(S.shape[0])
    L = np.linalg.cholesky(0.5 * (S + S.T))
    d = y - mu
    z = np.linalg.solve(L, d)
    logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
    m = mu.size
    return float(0.5 * (m * np.log(2.0 * np.pi) + logdet + z @ z))


def analytic_crps(mean, sd, truth) -> float:
    mu = np.asarray(mean, float)
    s = np.asarray(sd, float)
    y = np.asarray(truth, float)
    z = (y - mu) / np.maximum(s, 1e-300)
    return float(
        np.mean(s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi)))
    )


def energy_score(samples, observed, *, unbiased: bool = False) -> float:
    S = np.asarray(samples, float)
    y = np.asarray(observed, float).reshape(-1)
    if S.ndim != 2 or S.shape[1] != y.size:
        raise ValueError("samples must be [n,m] matching observed")
    first = float(np.mean(np.linalg.norm(S - y, axis=1)))
    n = S.shape[0]
    if unbiased:
        if n < 2:
            raise ValueError("unbiased energy score needs n>=2")
        second = 0.0
        count = 0
        for i in range(n):
            for j in range(n):
                if i != j:
                    second += float(np.linalg.norm(S[i] - S[j]))
                    count += 1
        second /= count
    else:
        second = float(np.mean(np.linalg.norm(S[:, None, :] - S[None, :, :], axis=2)))
    return first - 0.5 * second


def variogram_score(samples, observed, *, p: float = 0.5, include_diagonal: bool = False) -> float:
    S = np.asarray(samples, float)
    y = np.asarray(observed, float)
    if S.ndim == 3:
        if y.shape != (S.shape[1], S.shape[2]):
            raise ValueError("trajectory observed must be [H,m]")
        return float(np.mean([variogram_score(S[:, k, :], y[k], p=p) for k in range(S.shape[1])]))
    if S.ndim != 2:
        raise ValueError("samples must be [n,m] or [n,H,m]")
    y = y.reshape(-1)
    if S.shape[1] != y.size:
        raise ValueError("samples must be [n,m] or [n,H,m]")
    m = y.size
    ii, jj = np.triu_indices(m, 1)
    if include_diagonal:
        ii = np.r_[ii, np.arange(m)]
        jj = np.r_[jj, np.arange(m)]
    dy = np.abs(y[ii] - y[jj]) ** p
    ds = np.abs(S[:, ii] - S[:, jj]) ** p
    return float(np.mean((dy[None, :] - ds) ** 2))


def temporal_variance_explicit(samples, *, observed: np.ndarray | None = None, ddof: int = 1) -> dict:
    """Explicit loop over trajectories and units; no production variance call."""
    S = np.asarray(samples, float)
    if S.ndim != 3:
        raise ValueError("samples must be [n_traj,H,m]")
    n, H, m = S.shape
    vals = []
    for member in range(n):
        for unit in range(m):
            x = S[member, :, unit]
            mu = float(np.mean(x))
            ss = float(np.sum((x - mu) ** 2))
            vals.append(ss / (H - ddof))
    sim = float(np.mean(vals))
    out = {"simulated": sim, "n_traj": n, "H": H, "m": m, "ddof": ddof}
    if observed is not None:
        O = np.asarray(observed, float)
        if O.shape != (H, m):
            raise ValueError("observed must be [H,m]")
        ov = []
        for unit in range(m):
            x = O[:, unit]
            mu = float(np.mean(x))
            ov.append(float(np.sum((x - mu) ** 2)) / (H - ddof))
        out["observed"] = float(np.mean(ov))
        out["ratio"] = sim / out["observed"] if out["observed"] > 0 else None
    return out


def temporal_variance_of_ensemble_mean(samples, *, ddof: int = 1) -> float:
    S = np.asarray(samples, float)
    mean = S.mean(axis=0)
    return float(np.mean(np.var(mean, axis=0, ddof=ddof)))


def pooled_member_time_variance(samples, *, ddof: int = 1) -> float:
    S = np.asarray(samples, float)
    n, H, m = S.shape
    stacked = S.reshape(n * H, m)
    return float(np.mean(np.var(stacked, axis=0, ddof=ddof)))


def ensemble_variance_at_horizon(samples, k: int, *, ddof: int = 1) -> float:
    S = np.asarray(samples, float)
    return float(np.mean(np.var(S[:, k, :], axis=0, ddof=ddof)))


def average_neuron_temporal_variance(samples, *, ddof: int = 1) -> float:
    S = np.asarray(samples, float)
    per_member_unit = np.var(S, axis=1, ddof=ddof)
    return float(np.mean(per_member_unit))


def lagged_covariance(series, lag: int = 1, *, center: str = "split") -> float:
    """Average lag covariance; ``center='split'`` matches V13, ``common`` is classical."""
    X = np.asarray(series, float)
    if X.ndim == 2:
        X = X[None, :, :]
    if X.ndim != 3:
        raise ValueError("series must be [time,m] or [n,time,m]")
    if lag < 0 or lag >= X.shape[1]:
        raise ValueError("lag out of range")
    vals = []
    for traj in X:
        if lag == 0:
            vals.append(np.var(traj, axis=0, ddof=1))
            continue
        a = traj[:-lag]
        b = traj[lag:]
        if center == "split":
            a = a - a.mean(axis=0, keepdims=True)
            b = b - b.mean(axis=0, keepdims=True)
        elif center == "common":
            c = traj.mean(axis=0, keepdims=True)
            a = a - c
            b = b - c
        else:
            raise ValueError("center must be split or common")
        vals.append(np.mean(a * b, axis=0))
    return float(np.mean(np.asarray(vals)))


def ac1(x) -> float:
    arr = np.asarray(x, float)
    vals = []
    for j in range(arr.shape[1]):
        v = arr[:, j]
        if float(np.std(v)) < 1e-9:
            continue
        vals.append(float(np.corrcoef(v[:-1], v[1:])[0, 1]))
    return float(np.nanmean(vals)) if vals else float("nan")


def reference_bootstrap(recording_means, *, draws: int = 5000, seed: int = 20261206) -> dict:
    x = np.asarray(recording_means, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"mean": None, "low": None, "high": None, "n_clusters": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(draws, x.size))
    means = x[idx].mean(axis=1)
    return {
        "mean": float(np.mean(x)),
        "low": float(np.percentile(means, 2.5)),
        "high": float(np.percentile(means, 97.5)),
        "n_clusters": int(x.size),
    }


def analytic_expected_temporal_variance(means, joint_covariance, unit: int, T: int) -> float:
    """E[s^2] for one neuron under a Gaussian trajectory law (ddof T-1)."""
    mu = np.asarray(means, float).reshape(T, -1)[:, unit]
    S = np.asarray(joint_covariance, float)
    m = S.shape[0] // T
    idx = np.arange(unit, T * m, m)
    sub = S[np.ix_(idx, idx)]
    C = np.eye(T) - np.ones((T, T)) / T
    return float((np.trace(C @ sub) + mu @ C @ mu) / (T - 1))


def stationary_covariance(A, Q) -> np.ndarray:
    """Independent stationary covariance from the discrete Lyapunov equation."""
    A = _square(A, "A")
    Q = _square(Q, "Q")
    P = solve_discrete_lyapunov(A, Q)
    return 0.5 * (P + P.T)


def lyapunov_residual(A, Q, P) -> float:
    A = _square(A, "A")
    Q = _square(Q, "Q")
    P = _square(P, "P")
    return float(np.linalg.norm(A @ P @ A.T + Q - P))
