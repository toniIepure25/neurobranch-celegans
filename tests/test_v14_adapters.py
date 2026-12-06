"""Bounded V14 adapter and final-call-site integration checks."""

from __future__ import annotations

import numpy as np
import pytest

from neurobranch.evaluation_final import (
    EvaluationSpec,
    InterfaceError,
    MetricRequest,
    deterministic_panel,
    joint_trajectory_energy,
)
from neurobranch.evaluation_final.benchmark import run_benchmark_case
from neurobranch.v14.data import Windows
from neurobranch.v14.models import Persistence, RidgeNLinear


def make_windows(n=40, C=12, H=5, N=3, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, C, N))
    y = rng.normal(size=(n, H, N))
    return Windows(x, y, np.arange(C, C + n), np.array(["r"] * n, dtype=object))


def spec(model="fixture", mode="conditional", h=5):
    return EvaluationSpec(
        model_id=model, dataset_id="synthetic", recording_id="r", statistical_unit="recording",
        prediction_mode=mode, information_contract="causal history only", forecast_origin=12,
        context_length=12, horizon=h, target_population="synthetic panel", predictive_law="empirical",
        units="a.u.", axis_semantics="time-major", missing_data_mask="none",
        score_estimator="fair", aggregation="per_window", seed=1,
    )


def test_persistence_perfect_fixture_and_off_by_one():
    w = make_windows(n=4, H=3)
    w.x[:, -1, :] = 7.0
    w.y[:] = 7.0
    p = Persistence().predict(w)
    assert np.array_equal(p, w.y)
    w.y[:] = 8.0
    assert not np.array_equal(Persistence().predict(w), w.y)


def test_nlinear_recovers_synthetic_linear_map():
    rng = np.random.default_rng(2)
    n, C, H, N = 200, 8, 4, 3
    x = rng.normal(size=(n, C, N))
    W = rng.normal(scale=0.1, size=(C, H))
    y = x[:, -1:, :] + np.einsum("ncm,ch->nhm", x - x[:, -1:, :], W)
    w = Windows(x, y, np.arange(C, C + n), np.array(["r"] * n))
    m = RidgeNLinear(alpha=1e-8).fit(w)
    pred = m.predict(w)
    assert np.mean((pred - y) ** 2) < 1e-8


def test_nlinear_neuron_permutation_is_consistent():
    w = make_windows(n=80, seed=3)
    m = RidgeNLinear().fit(w)
    p = m.predict(w)
    perm = np.array([2, 0, 1])
    wp = Windows(w.x[:, :, perm], w.y[:, :, perm], w.origins, w.recordings)
    pp = m.predict(wp)
    assert np.allclose(pp, p[:, :, perm])


def test_future_targets_do_not_change_predictions():
    w = make_windows(n=20, seed=4)
    m = RidgeNLinear().fit(w)
    p = m.predict(w)
    w2 = Windows(w.x.copy(), w.y + 100.0, w.origins, w.recordings)
    assert np.array_equal(p, m.predict(w2))


def test_train_and_test_recordings_are_declared_separate():
    w = make_windows(n=6, seed=5)
    w.recordings[:3] = "train"
    w.recordings[3:] = "test"
    assert not set(w.recordings[:3]) & set(w.recordings[3:])


def test_final_call_site_version_and_superseded_refusal():
    rng = np.random.default_rng(6)
    S = rng.normal(size=(32, 3, 2)); y = rng.normal(size=(3, 2))
    mr = MetricRequest("joint_trajectory_energy_fair", "joint", "joint_trajectory", "none")
    val = run_benchmark_case(spec(), mr, S, y)
    assert np.isfinite(val)
    bad = MetricRequest("v13.energy.8member.selfpair", "joint", "joint_trajectory", "none")
    with pytest.raises(InterfaceError):
        run_benchmark_case(spec(), bad, S, y)
    with pytest.raises(InterfaceError):
        EvaluationSpec(model_id="x", dataset_id="d", recording_id="r", statistical_unit="recording",
                       prediction_mode="conditional", information_contract="x", forecast_origin=12,
                       context_length=12, horizon=5, target_population="p", predictive_law="empirical",
                       units="a.u.", axis_semantics="time-major", missing_data_mask="none",
                       score_estimator="fair", aggregation="per_window", seed=1, metric_version="v13")


def test_joint_energy_is_finite_and_deterministic():
    rng = np.random.default_rng(7)
    S = rng.normal(size=(64, 5, 4)); y = rng.normal(size=(5, 4))
    a = joint_trajectory_energy(S, y, estimator="fair")
    b = joint_trajectory_energy(S, y, estimator="fair")
    assert a == b and np.isfinite(a)


def test_deterministic_panel_persistence_identity():
    y = np.ones((3, 2, 2), dtype=float)
    p = np.repeat(y[:, -1:, :], 2, axis=1)
    out = deterministic_panel(p, y, p)
    assert out["mse"] == 0.0 and out["mae"] == 0.0
