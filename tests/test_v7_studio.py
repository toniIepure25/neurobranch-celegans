"""V7 Studio: refusal paths and branching labels."""

from __future__ import annotations

import numpy as np
import pytest

from neurobranch.v7.studio import BiologyRefused, SyntheticInterventionLab


def test_biology_is_disabled_by_default_and_enforced():
    lab = SyntheticInterventionLab()
    assert lab.describe()['biological_intervention_enabled'] is False
    with pytest.raises(BiologyRefused):
        lab.predict_biological_intervention()


def test_enabling_biology_still_refuses_biological_actions():
    lab = SyntheticInterventionLab(biological_intervention_enabled=True)
    with pytest.raises(BiologyRefused):
        lab.fan(np.zeros(lab.system.L * lab.system.m), np.ones(4))


def test_fan_carries_semantics_and_refuses_relabelling():
    lab = SyntheticInterventionLab(n_draws=64)
    hist = np.zeros(lab.system.L * lab.system.m)
    draws = lab.fan(hist, np.ones(4))
    assert draws.shape[0] == 64
    with pytest.raises(ValueError):
        lab.fan(hist, np.ones(4), semantics='B_counterfactual')


def test_mechanism_change_requires_an_alternative():
    lab = SyntheticInterventionLab(family='S8', n_draws=32)
    hist = np.zeros(lab.system.L * lab.system.m)
    with pytest.raises(ValueError):
        lab.mechanism_change(None, hist, np.ones(4))


def test_paired_scenario_branch_is_labelled_and_paired():
    lab = SyntheticInterventionLab(n_draws=128)
    hist = np.zeros(lab.system.L * lab.system.m)
    diff, mean_diff = lab.paired_scenarios(hist, np.zeros(4), np.ones(4))
    assert np.allclose(diff, mean_diff[None], atol=1e-9)


def test_describe_reports_the_available_semantics():
    d = SyntheticInterventionLab().describe()
    assert 'A_fan' in d['semantics_available']
    assert 'C_mechanism_change' in d['semantics_refused_without_mechanism']


def test_learned_model_is_optional_and_deployable_from_arrays_only():
    lab = SyntheticInterventionLab(family='S7', seed=100)
    rng = np.random.default_rng(0)
    U = rng.standard_normal((1200, 1))
    Y = lab.system.simulate(1200, U, seed=1)
    with pytest.raises(RuntimeError):
        lab.learned_predictive_law(Y[:8], U[:8, 0], np.zeros(4))
    lab.fit_learned(Y, U, r=4)
    assert lab.describe()['learned_model']['latent_dim'] == 4
    mean, covs = lab.learned_predictive_law(Y[-8:], U[-8:, 0], np.zeros(4))
    assert mean.shape == (lab.K, lab.system.m) and len(covs) == lab.K
    assert 'no generator access' in ' '.join(lab.notes)
