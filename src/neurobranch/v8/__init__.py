"""V8 package: controlled bilinear belief-state models.

The V8 finding is negative for the M2 estimator; see `.research/neurobranch-v8/SYNTHESIS.md`. The package is kept as
the reproducible implementation of the tested estimator, not as a validated model. `nonlinear` and `extensions` are
post-confirmation diagnostic screens.
"""

from __future__ import annotations

from . import baseline, extensions, models, nonlinear, systems

__all__ = ['baseline', 'extensions', 'models', 'nonlinear', 'systems']
