"""Tests for the Phase 5 design calculations."""

from __future__ import annotations

import numpy as np
import pytest

from neurobranch.v6.design import (DESIGN_SYSTEMS, compare_designs, design_grid, excited_information,
                                   frames_needed, passive_information, spectral_density)


@pytest.fixture(scope='module')
def systems():
    return DESIGN_SYSTEMS()


def test_spectral_density_is_hermitian_and_positive(systems):
    _, system, _, _ = systems[0]
    _, S = spectral_density(system, n_freq=64)
    for Si in S:
        assert np.allclose(Si, Si.conj().T, atol=1e-10)
        assert np.linalg.eigvalsh(Si).min() > -1e-10


def test_passive_information_is_positive(systems):
    for name, system, which, stim in systems:
        assert passive_information(system, which) > 0, name


def test_excitation_increases_information_monotonically(systems):
    name, system, which, stim = systems[0]
    info = [excited_information(system, which, stim, v) for v in (0.0, 0.05, 0.2, 1.0)]
    assert all(b > a for a, b in zip(info, info[1:]))


def test_frames_needed_scales_with_inverse_information():
    assert frames_needed(4.0, 0.1) == pytest.approx(25.0)
    assert frames_needed(0.0, 0.1) == float('inf')


def test_sparse_impulse_is_worse_than_passive(systems):
    for name, system, which, stim in systems:
        r = compare_designs(system, which, stim, which[0], target_sd=0.02, horizon=60)
        assert r['factor_stimulated_better'] < 1.0, name


def test_design_grid_reports_factors_relative_to_passive(systems):
    name, system, which, stim = systems[0]
    g = design_grid(system, which, stim, input_vars=(0.0, 0.2))
    assert g['rows'][0]['factor_vs_passive'] == pytest.approx(1.0)
    assert g['rows'][1]['factor_vs_passive'] > 1.0
    assert g['rows'][1]['frames_needed'] < g['rows'][0]['frames_needed']
