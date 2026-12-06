"""Calibrated Gaussian regions and honest coverage summaries.

Three objects are kept distinct:

* a univariate marginal interval per dimension;
* a simultaneous ellipsoid at one horizon;
* a joint ellipsoid over an entire predicted trajectory.

The event that every marginal interval contains its target is not a joint
region and does not have the same nominal probability as one marginal interval.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import chi2, norm

from .covariance import CovarianceError


@dataclass
class GaussianRegion:
    """A Gaussian probability region, including singular covariance support.

    The region is ``(x-mu)^T pinv(Sigma) (x-mu) <= chi2_{rank,level}`` inside the
    support of Sigma.  A target with mass outside the support is not covered.
    """

    mean: np.ndarray
    covariance: np.ndarray
    level: float = 0.90
    kind: str = "simultaneous"
    atol: float = 1e-10
    support_atol: float = 1e-8
    rank: int = field(init=False)
    eigenvalues: np.ndarray = field(init=False)
    eigenvectors: np.ndarray = field(init=False)
    threshold: float = field(init=False)
    pinv: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        mu = np.asarray(self.mean, float).reshape(-1)
        S = np.asarray(self.covariance, float)
        if not (0.0 < self.level < 1.0):
            raise ValueError("level must be in (0,1)")
        if S.ndim != 2 or S.shape[0] != S.shape[1] or S.shape[0] != mu.size:
            raise CovarianceError(f"covariance shape {S.shape} incompatible with mean {mu.shape}")
        if not np.isfinite(mu).all() or not np.isfinite(S).all():
            raise CovarianceError("mean/covariance contain non-finite values")
        S = 0.5 * (S + S.T)
        ev, V = np.linalg.eigh(S)
        scale = max(1.0, float(np.max(np.abs(ev))) if ev.size else 1.0)
        tol = max(self.atol, 1e-12 * scale)
        if float(ev.min()) < -tol:
            raise CovarianceError(
                f"covariance is not PSD (min eigenvalue {float(ev.min()):.3e}); "
                "refusing to build a probability region"
            )
        keep = ev > tol
        self.mean = mu
        self.covariance = S
        self.eigenvalues = np.clip(ev[keep], 0.0, None)
        self.eigenvectors = V[:, keep]
        self.rank = int(keep.sum())
        self.threshold = float(chi2.ppf(self.level, self.rank)) if self.rank else 0.0
        if self.rank:
            self.pinv = (self.eigenvectors / self.eigenvalues) @ self.eigenvectors.T
        else:
            self.pinv = np.zeros_like(S)

    def contains(self, target) -> bool:
        x = np.asarray(target, float).reshape(-1)
        if x.shape != self.mean.shape:
            raise ValueError(f"target shape {x.shape} != region mean {self.mean.shape}")
        d = x - self.mean
        if self.rank == 0:
            return bool(np.linalg.norm(d) <= self.support_atol)
        projected = self.eigenvectors @ (self.eigenvectors.T @ d)
        residual = d - projected
        if np.linalg.norm(residual) > self.support_atol * max(1.0, np.linalg.norm(d)):
            return False
        maha = float(d @ self.pinv @ d)
        return bool(maha <= self.threshold + 1e-12)

    def mahalanobis(self, target) -> float:
        x = np.asarray(target, float).reshape(-1)
        d = x - self.mean
        if self.rank == 0:
            return 0.0 if np.linalg.norm(d) <= self.support_atol else float("inf")
        residual = d - self.eigenvectors @ (self.eigenvectors.T @ d)
        if np.linalg.norm(residual) > self.support_atol * max(1.0, np.linalg.norm(d)):
            return float("inf")
        return float(d @ self.pinv @ d)

    def summary(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "dimension": int(self.mean.size),
            "rank": int(self.rank),
            "level": float(self.level),
            "threshold": float(self.threshold),
            "singular": bool(self.rank < self.mean.size),
            "min_eigenvalue": float(self.eigenvalues.min()) if self.rank else 0.0,
            "max_eigenvalue": float(self.eigenvalues.max()) if self.rank else 0.0,
            "condition_number": (
                float(self.eigenvalues.max() / self.eigenvalues.min())
                if self.rank and self.eigenvalues.min() > 0
                else None
            ),
        }


def marginal_interval(mean, covariance, level: float = 0.90) -> tuple[np.ndarray, np.ndarray]:
    """Equal-tailed univariate interval for each dimension."""
    mu = np.asarray(mean, float).reshape(-1)
    S = np.asarray(covariance, float)
    if S.shape != (mu.size, mu.size):
        raise CovarianceError("covariance shape incompatible with mean")
    var = np.diag(S)
    if np.any(var < -1e-10):
        raise CovarianceError("negative marginal variance")
    z = float(norm.ppf(0.5 + 0.5 * level))
    half = z * np.sqrt(np.clip(var, 0.0, None))
    return mu - half, mu + half


def marginal_coverage(samples, mean, covariance, level: float = 0.90) -> dict[str, Any]:
    """Per-dimension marginal coverage and the all-marginals event.

    ``all_marginal_event`` is *not* a simultaneous or joint coverage.  It is
    reported only to make the common error explicit.
    """
    S = np.asarray(samples, float)
    if S.ndim != 2:
        raise ValueError("samples must be [n, d]")
    lo, hi = marginal_interval(mean, covariance, level)
    inside = (lo <= S) & (hi >= S)
    return {
        "level": float(level),
        "per_dimension": inside.mean(axis=0),
        "mean_marginal_coverage": float(inside.mean()),
        "all_marginal_event": float(np.mean(np.all(inside, axis=1))),
        "n": int(S.shape[0]),
        "interpretation": "all_marginal_event is not a joint region probability",
    }


def simultaneous_region(mean, covariance, level: float = 0.90) -> GaussianRegion:
    return GaussianRegion(mean, covariance, level=level, kind="simultaneous_single_horizon")


def trajectory_region(means, joint_covariance, level: float = 0.90) -> GaussianRegion:
    """Joint region for a full predicted trajectory, using its block covariance."""
    mu = np.asarray(means, float).reshape(-1)
    S = np.asarray(joint_covariance, float)
    if S.shape != (mu.size, mu.size):
        raise CovarianceError("joint covariance shape incompatible with trajectory mean")
    return GaussianRegion(mu, S, level=level, kind="joint_trajectory")


def empirical_region(samples, level: float = 0.90, *, center=None) -> GaussianRegion:
    """Gaussian ellipsoid fitted to an ensemble (not distribution-free)."""
    S = np.asarray(samples, float)
    if S.ndim != 2 or S.shape[0] < 2:
        raise ValueError("samples must be [n>=2, d]")
    mu = S.mean(axis=0) if center is None else np.asarray(center, float).reshape(-1)
    cov = np.cov(S, rowvar=False, ddof=1)
    if np.ndim(cov) == 0:
        cov = np.array([[float(cov)]])
    return GaussianRegion(mu, cov, level=level, kind="empirical_gaussian_ellipsoid")


def region_coverage(samples, region: GaussianRegion) -> float:
    S = np.asarray(samples, float)
    if S.ndim == 1:
        S = S[:, None]
    if S.shape[1] != region.mean.size:
        raise ValueError("sample dimension does not match region")
    return float(np.mean([region.contains(row) for row in S]))


def monte_carlo_summary(successes: int, n: int, *, level: float = 0.95) -> dict[str, Any]:
    """Binomial estimate with a Wilson score interval and standard error."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = successes / n
    se = float(np.sqrt(max(p * (1.0 - p), 0.0) / n))
    z = float(norm.ppf(0.5 + 0.5 * level))
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return {
        "successes": int(successes),
        "n": int(n),
        "coverage": float(p),
        "standard_error": se,
        "ci_low": float(max(0.0, centre - half)),
        "ci_high": float(min(1.0, centre + half)),
        "ci_level": float(level),
    }


def nominal_coverage_check(
    samples,
    region: GaussianRegion,
    *,
    nominal: float,
    tolerance: float = 0.02,
) -> dict[str, Any]:
    """Compare empirical coverage with nominal, including Monte Carlo uncertainty.

    The check passes only when the nominal value lies within the Wilson interval
    and the absolute deviation is within ``tolerance``.  This is a verification
    aid, not a substitute for a prespecified acceptance threshold.
    """
    cov = region_coverage(samples, region)
    n = int(np.asarray(samples).shape[0])
    summary = monte_carlo_summary(int(round(cov * n)), n)
    summary.update(
        {
            "nominal": float(nominal),
            "absolute_deviation": float(abs(cov - nominal)),
            "within_tolerance": bool(abs(cov - nominal) <= tolerance),
            "nominal_in_ci": bool(summary["ci_low"] <= nominal <= summary["ci_high"]),
            "passes": bool(abs(cov - nominal) <= tolerance and summary["ci_low"] <= nominal <= summary["ci_high"]),
        }
    )
    return summary
