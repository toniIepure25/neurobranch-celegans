"""The V8 B4 baseline is a byte-identical copy of the frozen V7 estimator."""

from __future__ import annotations

import numpy as np

from neurobranch.v7.identification import subspace_identify as v7_subspace
from neurobranch.v7.systems import make_system
from neurobranch.v8.baseline import subspace_identify as v8_subspace


def test_v8_baseline_matches_v7_exactly():
    system = make_system('S7', 0)
    rng = np.random.default_rng(0)
    U = rng.standard_normal((900, 1))
    Y = system.simulate(900, U, seed=1)
    a = v7_subspace(Y, U, 6)
    b = v8_subspace(Y, U, 6)
    for name in ('A', 'B', 'C', 'Q', 'R', 'P0', 'm0'):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
