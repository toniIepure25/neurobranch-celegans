"""NeuroBranch-HSD: a small hierarchical stochastic latent state-space model.

This is a deliberately minimal research MVP.  It is not a validated model of
C. elegans and its sampled branches are model-dependent, not causal effects.
"""

from __future__ import annotations

from .baselines import PCAVARBaseline, PersistenceBaseline, VARBaseline
from .data import (
    apply_calcium_filter,
    exponential_kernel,
    generate_linear_var,
    generate_nonlinear_latent,
    generate_switching_var,
    load_array,
    standardize_sequence,
)
from .evaluate import (
    crps_gaussian,
    crps_samples,
    energy_score,
    evaluate_model,
    interval_coverage,
    mse_per_horizon,
    r2_per_horizon,
)
from .model import CalciumObservation, HSDModel
from .simulate import branch, simulate
from .train import train_model

__all__ = [
    "HSDModel",
    "CalciumObservation",
    "train_model",
    "simulate",
    "branch",
    "r2_per_horizon",
    "mse_per_horizon",
    "crps_gaussian",
    "crps_samples",
    "energy_score",
    "interval_coverage",
    "evaluate_model",
    "PersistenceBaseline",
    "VARBaseline",
    "PCAVARBaseline",
    "generate_linear_var",
    "generate_switching_var",
    "generate_nonlinear_latent",
    "apply_calcium_filter",
    "exponential_kernel",
    "load_array",
    "standardize_sequence",
]
