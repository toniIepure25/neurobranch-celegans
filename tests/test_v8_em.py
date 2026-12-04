"""Corrected process-noise M-step: likelihood monotonicity and PSD covariance."""

from __future__ import annotations

import numpy as np

from neurobranch.v7.systems import make_system
from neurobranch.v8.baseline import Scaler, subspace_identify
from neurobranch.v8.em import em_identify_corrected


def _data():
    system = make_system('S7', 0)
    rng = np.random.default_rng(0)
    U = rng.standard_normal((600, 1))
    Y = system.simulate(600, U, seed=1)
    scaler = Scaler.fit(Y)
    return scaler.apply(Y), U


def test_corrected_em_likelihood_is_monotone_and_covariance_psd():
    Y, U = _data()
    init = subspace_identify(Y, U, 2)
    model = em_identify_corrected(Y, U, 2, init=init, iters=6, seed=0)
    ll = model.meta['loglik']
    assert len(ll) >= 3
    assert all(b >= a - 1e-6 * max(1.0, abs(a)) for a, b in zip(ll, ll[1:])), ll
    assert np.min(np.linalg.eigvalsh(model.Q)) > 0
    assert np.min(np.linalg.eigvalsh(model.R)) > 0
    assert np.isfinite(model.A).all()


def test_corrected_em_accepts_a_random_initialisation():
    Y, U = _data()
    model = em_identify_corrected(Y, U, 2, init=None, iters=3, seed=1)
    assert model.A.shape == (2, 2)
    assert np.isfinite(model.Q).all()
