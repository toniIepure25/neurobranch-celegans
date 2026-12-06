"""Independent reference implementation for the V13-A metric audit.

This package deliberately does not import ``neurobranch.metric_integrity`` or
the production V13 evaluator.  It is a separate mathematical reference path.
"""

from .reference import (
    REFERENCE_VERSION,
    RefLaw,
    ac1,
    analytic_crps,
    coverage_marginal,
    coverage_simultaneous,
    coverage_trajectory,
    coverage_trajectory_cholesky,
    energy_score,
    gaussian_nll,
    joint_law,
    lagged_covariance,
    marginal_interval,
    reference_bootstrap,
    temporal_variance_explicit,
    variogram_score,
)

__all__ = [
    "REFERENCE_VERSION",
    "RefLaw",
    "ac1",
    "analytic_crps",
    "coverage_marginal",
    "coverage_simultaneous",
    "coverage_trajectory",
    "coverage_trajectory_cholesky",
    "energy_score",
    "gaussian_nll",
    "joint_law",
    "lagged_covariance",
    "marginal_interval",
    "reference_bootstrap",
    "temporal_variance_explicit",
    "variogram_score",
]
