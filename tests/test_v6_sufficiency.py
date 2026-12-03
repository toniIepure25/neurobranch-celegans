"""Tests for the exactly solvable sufficiency framework.

The framework's value depends on its oracle being right, so these tests check the identities it relies on rather than
covering lines.
"""

from __future__ import annotations

import numpy as np
import pytest

from neurobranch.v6.sufficiency import SYSTEMS, Representation, build_representations, sufficiency_table


@pytest.fixture(scope='module')
def chain():
    return sufficiency_table(SYSTEMS['chain']())


def test_reference_is_exact(chain):
    r = chain['representations']['full_history']
    assert r['A_mse_ratio'] == pytest.approx(1.0, abs=1e-12)
    assert r['B_mse_ratio'] == pytest.approx(1.0, abs=1e-12)
    assert abs(1 - r['C_effect_ratio']) == pytest.approx(0.0, abs=1e-9)
    assert r['D_transfer']['mse_ratio'] == pytest.approx(1.0, abs=1e-12)


def test_log_score_gap_is_nonnegative_and_zero_for_reference(chain):
    r = chain['representations']['full_history']
    assert r['A_log_gap_nats'] == pytest.approx(0.0, abs=1e-9)
    for name, cell in chain['representations'].items():
        assert cell['A_log_gap_nats'] >= -1e-9, name
        assert cell['B_log_gap_nats'] >= -1e-9, name


def test_compression_cannot_beat_full_history(chain):
    for name, cell in chain['representations'].items():
        if name == 'full_history':
            continue
        assert cell['A_mse_ratio'] >= 1.0 - 1e-9, name


def test_system_is_stable_and_covariance_positive_definite():
    s = SYSTEMS['latent_driver']()
    aug = s.augment()
    assert np.max(np.abs(np.linalg.eigvals(aug['F']))) < 1.0
    ev = np.linalg.eigvalsh(aug['S'])
    assert ev.min() > -1e-10


def test_intervention_changes_the_law():
    s = SYSTEMS['chain']()
    base = s.predictive()
    do = s.do(3)
    changed = s.predictive(do=do)
    assert _mse_change(base, changed) > 1e-6


def _mse_change(a, b) -> float:
    return float(np.trace(a['Cyy'] - b['Cyy']) ** 2 + np.abs(a['mean_map'] - b['mean_map']).sum())


def test_redundant_level_c_is_undefined():
    t = sufficiency_table(SYSTEMS['redundant']())
    for name, cell in t['representations'].items():
        assert cell['C_defined'] is False, name
        assert cell['C_sufficient'] is None, name


def test_gap_instance_is_reported_with_its_size():
    t = sufficiency_table(SYSTEMS['latent_driver']())
    assert t['gap_exists']
    rep = t['sufficiency_gap_representations'][0]
    cell = t['representations'][rep]
    assert cell['A_sufficient'] and not cell['C_sufficient']
    assert 0.02 < abs(1 - cell['C_effect_ratio']) < 0.10


def test_representations_are_linear_maps_of_the_history(monkeypatch):
    s = SYSTEMS['collider']()
    reps = build_representations(s, k=4)
    dim_h = s.L * s.n_y
    for rep in reps:
        assert rep.M.shape[1] == dim_h
        assert isinstance(rep, Representation)
    assert {r.family for r in reps} >= {'reference', 'local', 'variance', 'predictive'}

