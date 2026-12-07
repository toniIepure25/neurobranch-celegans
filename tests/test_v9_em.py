"""Tests for posterior-moment EM / ECM on a controlled bilinear system."""

from __future__ import annotations

import numpy as np

from neurobranch.v8.baseline import Scaler, subspace_identify
from neurobranch.v8.systems import make_n
from neurobranch.v9.bilinear import BilinearModel
from neurobranch.v9.em import fit_eiv_moment, fit_joint_em, fit_mean_regression


def _data(fam='N2', seed=0, T=700):
    system = make_n(fam, seed)
    rng = np.random.default_rng(seed + 1)
    U = rng.uniform(-1, 1, (T, 1))
    Y = system.simulate(T, U, seed=seed + 2)
    sc = Scaler.fit(Y)
    return sc.apply(Y), U, sc


def test_eiv_and_mean_fits_are_finite():
    Y, U, _ = _data()
    base = subspace_identify(Y, U, 4)
    mean = fit_mean_regression(base, Y, U)
    eiv = fit_eiv_moment(base, Y, U)
    for model in (mean, eiv):
        assert model.Q.shape == (4, 4)
        assert np.all(np.isfinite(model.Q)) and np.min(np.linalg.eigvalsh(model.Q)) > 0
        out = model.predict(Y, U, 600, 3)
        assert np.isfinite(out['mean']).all()
    assert np.max(np.abs(mean.N[0])) > 0


def test_joint_em_monotone_unconstrained():
    Y, U, _ = _data(T=900)
    base = subspace_identify(Y, U, 4)
    init = BilinearModel(base.A, base.B, [np.zeros_like(base.A)], base.C, base.Q, base.R)
    model = fit_joint_em(init, Y, U, iters=12, tol=0.0, q_kind='full')
    hist = np.array(model.meta['loglik_history'])
    # Exact EM should not decrease the observed-data likelihood (allow numerical tolerance).
    assert np.all(np.diff(hist) > -1e-5 * np.maximum(1.0, np.abs(hist[:-1])))
    assert np.min(np.linalg.eigvalsh(model.Q)) > 0
