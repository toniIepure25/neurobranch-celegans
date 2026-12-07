"""Response-functional identification tests: Null(X) subseteq Null(L) in four regimes."""

from __future__ import annotations

import numpy as np
import pytest

from neurobranch.v7.functional import examples, identify_response, scalar_response_bound


def test_parameters_identifiable():
    e = examples()['parameters_identifiable']
    r = identify_response(e['X'], e['L'])
    assert r.parameter_identifiable and r.response_identifiable
    assert r.nullity == 0 and r.rank_LN == 0


def test_parameters_not_identified_but_response_identified():
    e = examples()['response_identified_despite_parameter_null']
    r = identify_response(e['X'], e['L'])
    assert not r.parameter_identifiable
    assert r.response_identifiable
    assert r.nullity == 1 and r.rank_LN == 0
    assert 'parameters are not identified' in ' '.join(r.notes)
    b = scalar_response_bound(e['X'], e['L'], sigma2=1.0)
    assert b['bounded'] and np.isfinite(b['radius'])


def test_response_partially_identified():
    e = examples()['response_partially_identified']
    r = identify_response(e['X'], e['L'])
    assert r.partially_identified and not r.response_identifiable
    assert r.rank_LN == 1 and r.q == 2
    # the first requested direction is bounded, the second is unbounded
    b1 = scalar_response_bound(e['X'], np.array([[1.0, 0.0, 0.0]]), sigma2=1.0)
    b2 = scalar_response_bound(e['X'], np.array([[0.0, 0.0, 1.0]]), sigma2=1.0)
    assert b1['bounded'] and np.isfinite(b1['radius'])
    assert not b2['bounded'] and b2['radius'] == np.inf


def test_response_unbounded():
    e = examples()['response_unbounded']
    r = identify_response(e['X'], e['L'])
    assert r.unbounded and r.rank_LN >= 1
    assert not r.response_identifiable
    # a functional exactly along the null direction must return infinity, not a large ridge-stabilised number
    b = scalar_response_bound(e['X'], np.array([[1.0, -1.0]]), sigma2=0.01)
    assert not b['bounded'] and b['radius'] == np.inf


def test_scale_invariance():
    e = examples()['response_identified_despite_parameter_null']
    r0 = identify_response(e['X'], e['L'])
    Xs = e['X'] * np.array([1e-6, 1.0, 1e6])
    Ls = e['L'] * np.array([1e-6, 1.0, 1e6])
    r1 = identify_response(Xs, Ls)
    assert (r0.rank_X, r0.rank_LN) == (r1.rank_X, r1.rank_LN)


def test_extreme_scale_example():
    e = examples()['scale_extreme_response_identified']
    r = identify_response(e['X'], e['L'])
    assert r.response_identifiable


def test_near_deficiency_is_reported_as_ambiguity():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((20, 3))
    X[:, 2] = X[:, 0] + 1e-14 * rng.standard_normal(20)
    r = identify_response(X, np.array([[1.0, 0.0, -1.0]]))
    # the near-null direction is below the relative tolerance, so the parameter rank is 2
    assert r.rank_X == 2
    assert not r.response_identifiable  # the numerical null direction is not exactly [1,0,-1]
    assert r.singular_values_X[-1] < 1e-8 * r.singular_values_X[0]
    # an exact dependency with the same shape: the null direction is exactly [1,0,-1] after scaling
    Xe = rng.standard_normal((20, 3))
    Xe[:, 2] = Xe[:, 0]
    re = identify_response(Xe, np.array([[1.0, 0.0, -1.0]]))
    assert re.rank_X == 2 and not re.response_identifiable
    assert identify_response(Xe, np.array([[0.0, 1.0, 0.0]])).response_identifiable
