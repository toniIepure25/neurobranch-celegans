"""Tests for the J0-J7 ladder and metrics."""

from __future__ import annotations

import numpy as np

from neurobranch.v8.baseline import Scaler
from neurobranch.v8.systems import make_n
from neurobranch.v9.estimators import (fit_j0, fit_j1, fit_j2, fit_j3, fit_j4, fit_j5, fit_j6,
                                       fit_j7_direct, fit_j7_recursive)
from neurobranch.v9.metrics import energy_score, evaluate


def _data(T=700):
    s = make_n('N2', 0)
    rng = np.random.default_rng(0)
    U = rng.uniform(-1, 1, (T, 1))
    Y = s.simulate(T, U, seed=1)
    sc = Scaler.fit(Y)
    return sc.apply(Y), U


def test_j_ladder_shapes_and_finite():
    Y, U = _data()
    b4 = fit_j0(Y, U, 4)
    models = [b4, fit_j1(Y, U, 4, init=b4, iters=4), fit_j2(Y, U, 4, base=b4),
              fit_j3(Y, U, 4, base=b4), fit_j4(Y, U, 4, base=b4), fit_j5(Y, U, 4, base=b4, iters=4),
              fit_j6(Y, U, 4, base=b4, iters=4), fit_j7_recursive(Y, U), fit_j7_direct(Y, U)]
    for model in models:
        out = model.predict(Y, U, 600, 3)
        assert out['mean'].shape == (3, Y.shape[1])
        assert np.isfinite(out['mean']).all() and np.isfinite(out['cov']).all()


def test_metrics_energy_and_coverage():
    Y, U = _data(400)
    b4 = fit_j0(Y, U, 3)
    r = evaluate(b4, Y, U, K=3, stride=20, energy_n=100)
    assert len(r['mse']) == 3 and 0 <= np.mean(r['coverage90']) <= 1
    es = energy_score(np.zeros((2, 2)), [np.eye(2), np.eye(2)], np.zeros(4), n=50)
    assert np.isfinite(es)
