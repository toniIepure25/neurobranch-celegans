"""Tests for the Studio payload contract: the four modes must be distinguishable and the what-if must refuse."""

from __future__ import annotations

import numpy as np

from neurobranch.v5.studio_api import StudioSession, demo_model


def test_modes_are_labelled_and_carry_provenance():
    s = StudioSession(demo_model(4, seed=0), recording_id='r1')
    y = np.zeros((20, 4))
    for payload in (s.recorded(y), s.forecast(y, horizon=5, n_samples=4), s.generated(20)):
        assert payload['space'] == 'calcium'
        assert 'mode' in payload and 'evidence' in payload
        assert payload['mode'] in ('recorded', 'forecast', 'generated')


def test_recorded_has_no_model_in_the_loop_but_forecast_does():
    s = StudioSession(demo_model(4, seed=0), recording_id='r1')
    y = s.generated(30)['y']
    rec = s.recorded(y)
    fc = s.forecast(y, horizon=5, n_samples=3)
    assert rec['evidence']['model_in_loop'] is False
    assert 'model' in fc['evidence']
    assert fc['mode'] == 'forecast'


def test_hypothetical_refuses_and_explains():
    s = StudioSession(demo_model(3, seed=0))
    out = s.hypothetical()
    assert out['error'] == 'unsupported'
    assert 'Proposition 1' in out['reason']
    assert 'samples' not in out


def test_generated_is_marked_synthetic():
    s = StudioSession(demo_model(3, seed=0))
    assert s.generated(10)['synthetic'] is True
