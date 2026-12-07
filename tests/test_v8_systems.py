"""N1-N7 construction, exact-oracle check, and M1/M2 smoke tests."""

from __future__ import annotations

import numpy as np
import pytest

from neurobranch.v8.baseline import Scaler, subspace_identify
from neurobranch.v8.models import fit_m1, fit_m2
from neurobranch.v8.systems import FAMILIES, make_n


@pytest.mark.parametrize('fam', FAMILIES)
def test_family_is_stable_and_oracle_matches_monte_carlo(fam):
    system = make_n(fam, 0)
    assert system.check()['max_spectral_radius'] < 1.0
    rng = np.random.default_rng(0)
    U = rng.uniform(-1, 1, (300, system.k))
    Y = system.simulate(300, U, seed=3)
    p = system.predict(Y, U, 200, 3)
    mc = system.conditional_mc(Y, U, 200, 3, n=4000, seed=5)
    z = np.max(np.abs((mc['mean'] - p['mean']) /
                      np.sqrt(np.maximum(np.diagonal(p['cov'], axis1=1, axis2=2), 1e-12))))
    assert z < 0.15
    for k in range(3):
        ratio = np.trace(mc['cov'][k]) / np.trace(p['cov'][k])
        assert 0.85 < ratio < 1.15


def test_m1_m2_predict_shapes_and_finiteness():
    system = make_n('N3', 0)
    rng = np.random.default_rng(0)
    U = rng.uniform(-1, 1, (800, system.k))
    Y = system.simulate(800, U, seed=1)
    sc = Scaler.fit(Y); Ys = sc.apply(Y)
    m1 = fit_m1(Ys, U)
    m2 = fit_m2(Ys, U, r=4, base=subspace_identify(Ys, U, 4))
    for m in (m1, m2):
        p = m.predict(Ys, U, 600, 4)
        assert p['mean'].shape == (4, system.m)
        assert np.isfinite(p['mean']).all() and np.isfinite(p['cov']).all()
