"""V13 corrected stochastic re-evaluation.

The module wraps the frozen V11/V12 candidates as explicit linear Gaussian
state-space models and evaluates them only through ``neurobranch.metric_integrity``.
No V11/V12 source is modified.
"""

from .reevaluation import (
    LinearCandidate,
    build_registry,
    evaluate_conditional,
    evaluate_autonomous,
    historical_e0,
)

__all__ = [
    "LinearCandidate",
    "build_registry",
    "evaluate_conditional",
    "evaluate_autonomous",
    "historical_e0",
]
