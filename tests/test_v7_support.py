"""Support detection and risk-coverage tests."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from neurobranch.v7.support import (SupportModel, aurc, coverage_at_risk, history_features, risk_at_coverage,
                                    selective_curve)


def _gaussians(n=600, d=5, shift=3.0, seed=0):
    rng = np.random.default_rng(seed)
    X_in = rng.standard_normal((n, d))
    X_out = rng.standard_normal((n, d)) + shift
    return X_in, X_out


def test_mahalanobis_flags_a_shift_and_respects_the_calibration_quantile():
    X_in, X_out = _gaussians()
    m = SupportModel(method='mahalanobis', quantile=0.95).fit(X_in)
    s = np.r_[m.score(X_in), m.score(X_out)]
    lab = np.r_[np.zeros(len(X_in)), np.ones(len(X_out))]
    assert roc_auc_score(lab, s) > 0.95
    assert m.flag(X_out).mean() > 0.8
    assert m.flag(X_in).mean() <= 0.10


def test_density_ratio_flags_a_shift_and_calibrates_on_held_out_data():
    X_in, X_out = _gaussians(seed=1)
    m = SupportModel(method='density_ratio', quantile=0.95).fit(X_in, X_out)
    s = np.r_[m.score(X_in), m.score(X_out)]
    lab = np.r_[np.zeros(len(X_in)), np.ones(len(X_out))]
    assert roc_auc_score(lab, s) > 0.95
    assert m.flag(X_out).mean() > 0.8
    assert m.flag(X_in).mean() <= 0.12
    assert m.meta['n_cal'] > 0


def test_gaussian_density_ratio_detects_a_pure_variance_shift():
    rng = np.random.default_rng(5)
    X_in = rng.standard_normal((600, 5))
    X_bg = rng.standard_normal((600, 5)) * 4.0
    X_shift = rng.standard_normal((600, 5)) * 3.0
    m = SupportModel(method='density_ratio').fit(X_in, X_bg)
    s = np.r_[m.score(X_in), m.score(X_shift)]
    lab = np.r_[np.zeros(600), np.ones(600)]
    assert roc_auc_score(lab, s) > 0.9
    assert m.flag(X_shift).mean() > 0.8


def test_linear_logistic_ratio_is_not_claimed_to_detect_variance_only_shift():
    rng = np.random.default_rng(6)
    X_in = rng.standard_normal((600, 5))
    X_bg = rng.standard_normal((600, 5)) * 4.0
    X_shift = rng.standard_normal((600, 5)) * 3.0
    m = SupportModel(method='density_ratio_logistic').fit(X_in, X_bg)
    s = np.r_[m.score(X_in), m.score(X_shift)]
    lab = np.r_[np.zeros(600), np.ones(600)]
    # the linear score has little signal for a mean-zero variance shift; this documents the limitation
    assert roc_auc_score(lab, s) < 0.8


def test_risk_coverage_prefers_low_scores():
    rng = np.random.default_rng(3)
    errors = rng.gamma(2.0, 1.0, 800)
    scores = errors + rng.standard_normal(800) * 0.5
    curve = selective_curve(scores, errors)
    assert curve['risk'][0] < curve['risk'][-1]
    assert risk_at_coverage(scores, errors, 0.5) < risk_at_coverage(scores, errors, 1.0)
    assert np.isfinite(aurc(scores, errors))
    assert 0.0 <= coverage_at_risk(scores, errors, target_risk=float(np.median(errors))) <= 1.0


def test_history_features_shape_and_alignment():
    Y = np.arange(50 * 3, dtype=float).reshape(50, 3)
    U = np.arange(50, dtype=float).reshape(50, 1)
    phi, rows = history_features(Y, U, L=8)
    assert phi.shape == (43, 8 * 3 + 8)
    assert rows[0] == 7 and rows[-1] == 49
    assert np.allclose(phi[0, :24], Y[0:8].reshape(-1))


def test_fit_does_not_accept_errors():
    import inspect
    sig = inspect.signature(SupportModel.fit)
    assert 'errors' not in sig.parameters and 'y' not in sig.parameters
