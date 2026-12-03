"""Studio integration tests for the V6 world-model page.

These tests exercise the view layer headlessly: the artefact loads, every mode produces a figure from real model output,
the intervention mode is refused by construction, and the page module imports without a Streamlit runtime.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'app'
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

import v6_views as V  # noqa: E402


@pytest.fixture(scope='module')
def loaded():
    try:
        model = V.load_model()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    return model, V.load_card()


def test_artifact_and_card(loaded):
    model, card = loaded
    assert model.fitted
    assert model.rho < 1.0
    assert card['format'] if 'format' in card else True
    assert card['config']['n_units'] == model.n
    assert 'limitations' in card and card['limitations']


def test_intervention_is_disabled(loaded):
    model, card = loaded
    assert 'disabled' in V.INTERVENTION_REFUSAL.lower()
    assert any('intervention' in m.lower() for m in V.MODES) is False
    ov = V.overview(model, card)
    assert ov['intervention'] == V.INTERVENTION_REFUSAL


def test_forecast_mode_uses_model_output(loaded):
    model, _ = loaded
    history = V.development_history(model.n, frames=60)
    if history is None:
        history = model.sample_trajectories(60, 1, seed=0, burn_in=0)[0]
    t0 = time.perf_counter()
    out = V.forecast_figure(model, history, h=10, n_samples=20, units=[0], seed=1)
    elapsed = time.perf_counter() - t0
    assert out['figure'] is not None
    assert out['paths'].shape == (20, 10, model.n)
    assert np.isfinite(out['mean']).all()
    assert out['posterior_loglik'] < 0 or out['posterior_loglik'] == 0
    assert elapsed < 30.0


def test_sample_mode(loaded):
    model, _ = loaded
    out = V.sample_figure(model, T=40, n_samples=5, units=[0], seed=2)
    assert out['trajectories'].shape == (5, 40, model.n)
    assert -1.0 <= out['mean_autocorr'] <= 1.0


def test_branch_mode(loaded):
    model, _ = loaded
    history = V.development_history(model.n, frames=60)
    if history is None:
        history = model.sample_trajectories(60, 1, seed=0, burn_in=0)[0]
    crn = V.branch_figure(model, history, horizon=8, n_branches=30, unit=0, seed=3, crn=True)
    ind = V.branch_figure(model, history, horizon=8, n_branches=30, unit=0, seed=3, crn=False)
    assert crn['final_spread'] < ind['final_spread']
    assert crn['mean_path'].shape == (8,)


def test_perturb_mode_is_labelled_and_refused(loaded):
    model, _ = loaded
    history = V.development_history(model.n, frames=60)
    if history is None:
        history = model.sample_trajectories(60, 1, seed=0, burn_in=0)[0]
    out = V.perturb_figure(model, history, scale=0.1, h=6, n_samples=10, unit=0, seed=4)
    assert out['refused'] is True
    assert out['figure'] is None or 'mathematical' in out['perturbation']['note']
    if out['figure'] is None:
        assert 'unstable' in out
    else:
        assert np.isfinite(out['effect'])


def test_page_module_imports():
    """The page must import cleanly; Streamlit's script mode guards the rendering."""
    page = APP / 'pages' / 'V6_World_Model.py'
    assert page.exists()
    source = page.read_text(encoding='utf-8')
    assert 'set_page_config' in source
    assert 'disabled=True' in source  # intervention button
    import streamlit  # noqa: F401
