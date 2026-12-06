"""Focused V15 adapters: common origins, causality and covariance sanity."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from neurobranch.v14.data import Split
from neurobranch.v15 import DirectRidge, Persistence, RecursiveAR, common_windows
from neurobranch.v15.population import source_features, target_matrix
from neurobranch.v15.probabilistic import fit_covariance, sample_law


def fake_split(n=4, length=720, neurons=6):
    rng = np.random.default_rng(7)
    by = {f"r{i}": SimpleNamespace(Y=rng.normal(size=(length, neurons))) for i in range(n)}
    return Split(by=by, train=list(by), val=[], test=[], audit={})


def test_common_windows_share_targets_and_origins():
    s = fake_split()
    w12 = common_windows(s, s.train, 12, 16, min_origin=192)
    w96 = common_windows(s, s.train, 96, 16, min_origin=192)
    assert np.array_equal(w12.origins, w96.origins)
    assert np.array_equal(w12.y, w96.y)
    assert int(w12.origins.min()) == 192
    assert w12.x.shape[1] == 12 and w96.x.shape[1] == 96
    assert np.array_equal(w12.x[:, -12:], w96.x[:, -12:])


def test_future_targets_do_not_change_predictions():
    s = fake_split()
    tr = common_windows(s, s.train, 24, 6, min_origin=192)
    te = common_windows(s, s.test or s.train, 24, 6, min_origin=192)
    m = DirectRidge(mode="shared", feature="raw", alpha=10.0).fit(tr)
    p1 = m.predict(te)
    te2 = type(te)(te.x, te.y + 1e6, te.origins, te.recordings)
    p2 = m.predict(te2)
    assert np.array_equal(p1, p2)


def test_persistence_and_direct_shapes():
    s = fake_split()
    tr = common_windows(s, s.train, 24, 6, min_origin=192)
    p = Persistence().predict(tr)
    assert np.array_equal(p, np.repeat(tr.x[:, -1:, :], 6, axis=1))
    m = DirectRidge(mode="shared", feature="raw", alpha=10.0).fit(tr)
    pred = m.predict(tr)
    assert pred.shape == tr.y.shape
    assert int(m.params) == 24 * 6 + 6


def test_recursive_ar_is_finite_and_shape_correct():
    s = fake_split()
    tr = common_windows(s, s.train, 24, 6, min_origin=192)
    m = RecursiveAR(p=8, alpha=10.0).fit(tr, s)
    pred = m.predict(tr)
    assert pred.shape == tr.y.shape
    assert np.isfinite(pred).all()


def test_covariance_candidates_are_psd_and_u0_diagonal():
    rng = np.random.default_rng(3)
    resid = rng.normal(size=(120, 5, 4))
    for mode in ("U0_diagonal", "U1_horizon_block", "U2_full", "U3_lowrank"):
        mu, S = fit_covariance(resid, mode)
        assert mu.shape == (20,)
        assert S.shape == (20, 20)
        assert np.allclose(S, S.T)
        assert np.linalg.eigvalsh(S).min() > -1e-8
    _, S0 = fit_covariance(resid, "U0_diagonal")
    assert np.allclose(S0, np.diag(np.diag(S0)))


def test_population_features_exclude_self_and_are_causal():
    s = fake_split()
    w = common_windows(s, s.train, 24, 6, min_origin=192)
    x = w.x[:3]
    f = source_features(x)
    assert f.shape[0] == 3 and f.shape[2] == x.shape[2]
    X = target_matrix(x, 2)
    K = f.shape[1]
    assert np.allclose(X[:, 2 * K:(2 + 1) * K], 0.0)
    # Lag-1 feature must equal the penultimate frame, not the target frame.
    assert np.allclose(f[:, 0, :], x[:, -2, :])


def test_sample_law_has_requested_shape():
    mean = np.zeros(20); S = np.eye(20)
    s = sample_law(mean, S, np.random.default_rng(1), size=64)
    assert s.shape == (64, 20)
