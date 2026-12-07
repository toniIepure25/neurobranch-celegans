"""E9 randomised closed-loop design: resource matching and randomisation."""

from __future__ import annotations

import numpy as np
import pytest

from neurobranch.v7.design import make_input, matched_triple


def _activity(T=600, seed=0):
    rng = np.random.default_rng(seed)
    return rng.gamma(2.0, 1.0, T)


def test_e9_matches_e7_duration_peak_and_energy():
    T, energy = 600, 600.0
    activity = _activity(T)
    e7 = make_input('E7', T, seed=1, energy=energy, activity=activity)
    e9 = make_input('E9', T, seed=1, energy=energy, activity=activity)
    assert np.count_nonzero(e7) == np.count_nonzero(e9)
    assert np.isclose(np.max(np.abs(e7)), np.max(np.abs(e9)))
    assert np.isclose(np.sum(e7 ** 2), energy)
    assert np.isclose(np.sum(e9 ** 2), energy)
    assert not np.allclose(e7, e9)


def test_e9_is_reproducible_and_uses_the_randomised_arm():
    T, energy = 600, 600.0
    activity = _activity(T)
    a = make_input('E9', T, seed=7, energy=energy, activity=activity)
    b = make_input('E9', T, seed=7, energy=energy, activity=activity)
    c = make_input('E9', T, seed=8, energy=energy, activity=activity)
    assert np.allclose(a, b)
    assert not np.allclose(a, c)
    # the exogenous random slots make E9's support differ from E7's trigger set
    e7 = make_input('E7', T, seed=7, energy=energy, activity=activity)
    assert np.count_nonzero(a - e7) > 0


def test_matched_triple_rejects_an_incompatible_budget():
    u = np.array([3.0, 1.0, 0.5, 0.0])
    out = matched_triple(u, energy=3 * 1.0 ** 2, duration=3, peak=1.0)
    assert np.count_nonzero(out) == 3
    assert np.max(np.abs(out)) == 1.0
    assert np.isclose(np.sum(out ** 2), 3.0)
    with pytest.raises(ValueError):
        matched_triple(u, energy=10.0, duration=3, peak=1.0)


def test_e9_requires_activity():
    with pytest.raises(ValueError):
        make_input('E9', 100, seed=0, energy=100.0)
