"""Identified sets and conformal abstention."""

from __future__ import annotations

import numpy as np
import pytest

from neurobranch.v7.systems import make_system
from neurobranch.v7.uncertainty import ConformalInterval, IdentifiedSet, observability


def _sys(fam, seed=0):
    s = make_system(fam, seed)
    return s[0] if isinstance(s, tuple) else s


def test_identified_set_flags_the_unobservable_direction():
    system = _sys('S4')  # hidden common driver: d = 5, m = 4
    ids = IdentifiedSet.from_system(system, K=8)
    assert ids.rank <= system.m * 8
    assert ids.nullity >= 1
    assert ids.unobservable_mass > 0.0
    assert ids.unbounded


def test_fully_observable_system_has_no_hidden_mass():
    system = _sys('S2')
    ids = IdentifiedSet.from_system(system, K=8)
    assert ids.unobservable_mass == pytest.approx(0.0, abs=1e-8)
    assert not ids.unbounded


def test_probe_design_bounds_the_set_only_when_it_has_full_rank():
    rng = np.random.default_rng(0)
    full = rng.standard_normal((200, 5))
    deficient = np.hstack([full[:, :3], np.zeros((200, 2))])
    ids = IdentifiedSet.from_system(_sys('S4'), K=4)
    bounded = ids.bound_with_probe(full, sigma2=0.05)
    unbounded = ids.bound_with_probe(deficient, sigma2=0.05)
    assert bounded['bounded'] and np.isfinite(bounded['radius'])
    assert not unbounded['bounded'] and unbounded['radius'] == float('inf')


def test_conformal_coverage_is_close_to_nominal():
    rng = np.random.default_rng(1)
    cal = rng.standard_normal((4000, 2, 3))
    engine = ConformalInterval().calibrate(cal, levels=(0.5, 0.9), u_train=np.zeros(100))
    mean = np.zeros((2000, 2, 3))
    fresh = rng.standard_normal((2000, 2, 3))
    for a, tol in ((0.5, 0.03), (0.9, 0.03)):
        lo, hi = engine.interval(mean, a)
        cover = np.mean((fresh >= lo) & (fresh <= hi))
        assert abs(cover - a) < tol


def test_abstention_fires_outside_the_support():
    engine = ConformalInterval().calibrate(np.zeros((100, 1, 1)) + 0.1, u_train=np.linspace(-1, 1, 50))
    assert engine.abstain(np.zeros((1, 1)), np.array([0.5]))[0] is False
    assert engine.abstain(np.zeros((1, 1)), np.array([4.0]))[0] is True
