"""V8 package: controlled bilinear belief-state models.

The V8 finding is negative for the M2 estimator; see `.research/neurobranch-v8/SYNTHESIS.md`. The package is kept as
the reproducible implementation of the tested estimator, not as a validated model.
"""

from __future__ import annotations

from . import baseline, models, systems

__all__ = ['baseline', 'models', 'systems']
