import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import multivariate_normal, multivariate_t

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def local_scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    for name in ("apa_freeze_biological", "apa_external_protocol", "apa_non_gaussian", "apa_fixed_share_check"):
        __import__(name)
    return sys.modules


def test_frozen_joint_forecast_uses_only_target_histories(local_scripts):
    mod = local_scripts["apa_freeze_biological"]
    rng = np.random.default_rng(42)
    panel = np.asarray([f"cell{i}" for i in range(23)])
    params = {"labels": panel, "normalization_center": rng.normal(size=23), "normalization_sd": np.full(23, 2.),
              "mean_feature_center": np.zeros(19), "mean_feature_scale": np.ones(19),
              "mean_weights": rng.normal(size=(19, 16)), "mean_intercept": np.zeros(16),
              "activity_threshold": np.ones(8), "variance_scale_bank": np.stack((np.ones(32),np.full(32,2.))),
              "fixed_correlation": np.eye(32)}
    raw = rng.normal(size=(2, 192, 23))
    full = mod.normalized_input(raw, panel, params)
    target_only = mod.normalized_input(raw[:, :, :8], panel[:8], params)
    for with_aux, without_aux in zip(mod.law_arrays(full, mod.forecast(full, params), params),
                                     mod.law_arrays(target_only, mod.forecast(target_only, params), params)):
        np.testing.assert_array_equal(with_aux, without_aux)
    with pytest.raises(ValueError, match="ordered"):
        mod.normalized_input(raw, panel[::-1], params)


def test_capt_adapter_uses_true_lengths_and_patch_boundaries(local_scripts, tmp_path):
    mod = local_scripts["apa_external_protocol"]
    path = tmp_path / "session.npz"
    padded = np.ones((3, 5, 85))
    np.savez(path, test_padded_X=padded, test_lengths=[80, 31, 7], test_trial_ids=["x", "y", "z"])
    trials = mod.read_session_trials(path, "test")
    assert [y.shape for _, y in trials] == [(80, 5), (31, 5), (7, 5)]
    assert mod.align_trial(80, 40, 8) == (slice(0,40),slice(40,80))
    assert mod.align_trial(31, 40, 8) == (slice(0,16),slice(16,24))
    assert mod.align_trial(7, 40, 8) is None


def test_verified_non_gaussian_densities(local_scripts):
    mod = local_scripts["apa_non_gaussian"]
    y = np.array([[.25,-.2,0.,.3],[1.,.6,-.7,1.9]])
    covariance = np.eye(4) + .25
    means = np.zeros(4)
    got_t = mod.student(means, covariance)[0](y)
    want_t = multivariate_t.logpdf(y, means, covariance * .6, df=5)
    np.testing.assert_allclose(got_t, want_t, rtol=1e-12)
    got_mix = mod.gaussian_mixture(np.array([.3,.7]), np.stack([means, means+1]),
                                   np.stack([covariance,covariance]))[0](y)
    want_mix = np.log(.3*multivariate_normal.pdf(y,means,covariance)+.7*multivariate_normal.pdf(y,means+1,covariance))
    np.testing.assert_allclose(got_mix, want_mix, rtol=1e-12)


def test_fixed_share_uses_mature_feedback_only(local_scripts):
    mod = local_scripts["apa_fixed_share_check"]
    e = np.zeros((2, 2, 12))
    e[0, :, 3] = 4
    a = mod.fixed_share_replay(e)
    np.testing.assert_array_equal(a[:, :7], .5)
    assert np.all(a[:, 7] > .5)
