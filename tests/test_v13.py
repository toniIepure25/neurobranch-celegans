"""V13 regression tests for the corrected wrappers and evaluator."""

from __future__ import annotations

import numpy as np

from neurobranch.v13.reevaluation import (
    LinearCandidate,
    _from_ec,
    _from_local_ar,
    _joint_region_scores,
    _row_scores,
    evaluate_autonomous,
    persistence_candidate,
)
from neurobranch.v12.experiments import _fit_p3_like, _p3_forecast
from neurobranch.v12.models import fit_error_correction, fit_local_ar


def test_local_ar_wrapper_matches_frozen_mean():
    rng = np.random.default_rng(1)
    Y = np.zeros((80, 2))
    for t in range(1, len(Y)):
        Y[t] = 0.7 * Y[t - 1] + rng.normal(scale=0.2, size=2)
    model = fit_local_ar(Y[:50], 2)
    c = _from_local_ar(model, "test", "synthetic")
    for t in (10, 25, 40):
        np.testing.assert_allclose(c.mean_path(Y, t, 5), model.predict_path(Y, t, 5), atol=1e-12)


def test_ec_wrapper_matches_frozen_mean_and_covariance_is_psd():
    rng = np.random.default_rng(2)
    Y = np.zeros((90, 2))
    for t in range(1, len(Y)):
        Y[t] = Y[t - 1] + 0.2 * (0 - Y[t - 1]) + rng.normal(scale=0.2, size=2)
    p = _fit_p3_like([Y], "synthetic")
    c = _from_ec(p, "test", "synthetic", "unit")
    for t in (10, 30):
        np.testing.assert_allclose(c.mean_path(Y, t, 5), _p3_forecast(p, Y, t, 5), atol=1e-12)
    ev = np.linalg.eigvalsh(c.q_state)
    assert ev.min() >= -1e-8


def test_e0_e1_mse_invariance_and_region_shapes():
    mean = np.zeros(3)
    truth = np.array([0.1, -0.2, 0.3])
    cov = np.array([[1.0, 0.2, 0.0], [0.2, 1.0, 0.1], [0.0, 0.1, 1.0]])
    r = _row_scores(mean, truth, cov, np.zeros(1), np.eye(1), np.eye(3), (0.5, 0.8, 0.9, 0.95))
    assert r["mse"] == float(np.mean((truth - mean) ** 2))
    assert "e1_marginal_90" in r and "e0_marginal_90" in r
    q = _joint_region_scores(np.zeros(6), np.eye(6), np.zeros(6), 0.90)
    assert q["e2_joint_90"] == 1.0
    assert q["e2_region_rank"] == 6
    # Region containment takes absolute coordinates, not mean-centred coordinates.
    from neurobranch.metric_integrity import simultaneous_region

    reg = simultaneous_region(mean, cov, 0.90)
    assert reg.contains(mean) is True
    assert reg.contains(mean + 5.0) is False


def test_persistence_and_autonomous_are_finite():
    rng = np.random.default_rng(3)
    prefix = rng.normal(size=(40, 2)).cumsum(0)
    c = persistence_candidate(prefix)
    out = c.simulate(prefix, 10, 8, seed=4)
    assert out.shape == (8, 10, 2)
    assert np.isfinite(out).all()
    r = evaluate_autonomous(c, np.vstack([prefix, rng.normal(size=(20, 2))]), horizons=(10,), n=8, prefix_len=40)
    assert r["rows"][0]["finite"] is True
