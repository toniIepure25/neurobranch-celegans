from __future__ import annotations

import numpy as np
import pytest

from neurobranch.evaluation_final import (
    EvaluationSpec,
    InterfaceError,
    MetricDefinitionError,
    MetricRequest,
    aggregate_temporal_contract,
    energy_score_empirical,
    energy_score_fair,
    interval_width,
    joint_trajectory_energy,
    pit_summary,
    pit_values,
    quantile_calibration,
    randomized_pit_empirical,
    temporal_variance_contract,
    variogram_pairs,
    variogram_score_crossfit,
    variogram_score_empirical,
)
from neurobranch.evaluation_final.benchmark import run_benchmark_case


def spec(**kw):
    base = dict(
        model_id="M4", dataset_id="synthetic", recording_id="r1", statistical_unit="recording",
        prediction_mode="conditional", information_contract="past-only", forecast_origin=10,
        context_length=8, horizon=3, target_population="23 neurons", predictive_law="joint-gaussian",
        units="a.u.", axis_semantics="time-major", missing_data_mask="none",
        score_estimator="fair", aggregation="per-recording", seed=1,
    )
    base.update(kw)
    return EvaluationSpec(**base)


def test_energy_known_values_and_self_pairs():
    s = np.array([[0.0], [2.0]])
    y = np.array([1.0])
    assert energy_score_empirical(s, y) == pytest.approx(0.5)
    assert energy_score_fair(s, y) == pytest.approx(0.0)


def test_fair_requires_two_members():
    with pytest.raises(MetricDefinitionError):
        energy_score_fair(np.ones((1, 2)), np.zeros(2))


def test_joint_trajectory_energy_shape_contract_and_permutation():
    rng = np.random.default_rng(0)
    S = rng.normal(size=(20, 4, 3))
    y = rng.normal(size=(4, 3))
    e = joint_trajectory_energy(S, y, estimator="fair")
    perm = np.array([2, 0, 1])
    Ep = S[:, :, perm]
    yp = y[:, perm]
    assert joint_trajectory_energy(Ep, yp, estimator="fair") == pytest.approx(e, abs=1e-12)
    with pytest.raises(MetricDefinitionError):
        joint_trajectory_energy(S, y[0], estimator="fair")


def test_marginal_energy_is_not_joint_trajectory_energy():
    rng = np.random.default_rng(2)
    S = rng.normal(size=(50, 3, 2))
    y = np.zeros((3, 2))
    joint = joint_trajectory_energy(S, y, estimator="fair")
    marginal = np.mean([energy_score_fair(S[:, k, :], y[k]) for k in range(3)])
    assert abs(joint - marginal) > 1e-6


def test_variogram_pair_sets_are_distinct_and_nonempty():
    t = variogram_pairs(4, 3, "temporal")
    s = variogram_pairs(4, 3, "spatial")
    st = variogram_pairs(4, 3, "spatiotemporal")
    assert t.size == 3 * 6 and s.size == 4 * 3 and st.size == 4 * 3 * 3
    assert not np.array_equal(t.left, s.left)


def test_variogram_temporal_responds_to_order_and_spatial_to_population():
    rng = np.random.default_rng(3)
    S = rng.normal(size=(100, 5, 2))
    y = rng.normal(size=(5, 2))
    tp = variogram_pairs(5, 2, "temporal")
    sp = variogram_pairs(5, 2, "spatial")
    # Same marginals, different temporal dependence: AR(1) vs time-shuffled.
    ar = np.empty_like(S)
    ar[:, 0, :] = S[:, 0, :]
    for k in range(1, S.shape[1]):
        ar[:, k, :] = 0.9 * ar[:, k - 1, :] + 0.1 * S[:, k, :]
    v_ar = variogram_score_empirical(ar, y, tp)
    v_ind = variogram_score_empirical(S, y, tp)
    assert abs(v_ar - v_ind) > 1e-6
    # Spatial score changes when neuron labels are coupled differently.
    S2 = S.copy()
    S2[:, :, 0] = -S2[:, :, 0]
    assert abs(variogram_score_empirical(S, y, sp) - variogram_score_empirical(S2, y, sp)) > 1e-6


def test_crossfit_is_labelled_distinct_from_empirical():
    rng = np.random.default_rng(4)
    A = rng.normal(size=(30, 3, 2))
    B = rng.normal(size=(30, 3, 2))
    y = rng.normal(size=(3, 2))
    pairs = variogram_pairs(3, 2, "spatial")
    e = variogram_score_empirical(A, y, pairs)
    c = variogram_score_crossfit(A, B, y, pairs)
    assert np.isfinite(e) and np.isfinite(c)
    assert e != c


def test_pit_absolute_observation_and_positive_sd():
    u = pit_values(np.array([0.0]), np.array([1.0]), np.array([1.0]))
    assert u[0] < 0.2
    with pytest.raises(MetricDefinitionError):
        pit_values(np.array([0.0]), np.array([1.0]), np.array([0.0]))


def test_pit_uniform_shape_for_correct_gaussian():
    rng = np.random.default_rng(5)
    y = rng.normal(size=4000)
    u = pit_values(y, np.zeros_like(y), np.ones_like(y))
    s = pit_summary(u)
    assert abs(s["mean"] - 0.5) < 0.03
    assert s["ks_statistic"] < 0.05


def test_pit_detects_scale_error():
    rng = np.random.default_rng(6)
    y = rng.normal(size=4000)
    u = pit_values(y, np.zeros_like(y), np.full_like(y, 2.0))
    assert pit_summary(u)["ks_statistic"] > 0.1


def test_randomized_pit_empirical():
    rng = np.random.default_rng(7)
    S = rng.normal(size=(200, 5))
    y = np.zeros(5)
    u = randomized_pit_empirical(y, S, seed=2)
    assert u.shape == (5,) and np.all((u >= 0) & (u <= 1))


def test_randomized_pit_skewed_and_mixture():
    rng = np.random.default_rng(11)
    S = rng.exponential(size=(2000, 500))
    y = rng.exponential(size=500)
    u = randomized_pit_empirical(y, S, seed=3)
    assert pit_summary(u)["ks_statistic"] < 0.06
    # Two-component mixture, independent observations and ensemble.
    comp = rng.integers(0, 2, size=500)
    y2 = np.where(comp == 0, rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500))
    c2 = rng.integers(0, 2, size=(2000, 500))
    S2 = np.where(c2 == 0, rng.normal(-2, 0.5, (2000, 500)), rng.normal(2, 0.5, (2000, 500)))
    u2 = randomized_pit_empirical(y2, S2, seed=4)
    assert pit_summary(u2)["ks_statistic"] < 0.06


def test_quantile_calibration_and_width():
    y = np.array([0.0, 1.0])
    m = np.zeros(2)
    sd = np.ones(2)
    q = quantile_calibration(y, m, sd)
    assert q[-1]["nominal"] == 0.95
    assert interval_width(m, sd, 0.9) == pytest.approx(2 * 1.6448536, abs=1e-5)


def test_temporal_contract_zero_denominator_is_undefined():
    S = np.ones((10, 4, 2))
    y = np.ones((4, 2))
    out = temporal_variance_contract(S, y, recording="r", origin=0)
    assert out["observed_temporal"] == 0.0
    assert out["ratio"] is None and out["undefined_ratio"] is True


def test_temporal_contract_and_aggregation():
    rng = np.random.default_rng(8)
    ws = []
    for rec in ("a", "b"):
        for i in range(3):
            S = rng.normal(size=(20, 4, 2))
            y = rng.normal(size=(4, 2))
            ws.append(temporal_variance_contract(S, y, recording=rec, origin=i))
    agg = aggregate_temporal_contract(ws)
    assert agg["n_recordings"] == 2 and agg["n_windows"] == 6
    assert agg["A_equal_recording_mean_of_ratios"] == pytest.approx(np.mean(list(agg["D_per_recording_mean_ratios"].values())))


def test_interface_fails_closed():
    with pytest.raises(InterfaceError):
        spec(statistical_unit="neuron")
    with pytest.raises(InterfaceError):
        spec(prediction_mode="magic")
    with pytest.raises(InterfaceError):
        spec(score_estimator="v12")
    with pytest.raises(InterfaceError):
        spec(forecast_origin=2, context_length=8)


def test_benchmark_call_site_uses_final_energy_and_refuses_superseded():
    rng = np.random.default_rng(9)
    S = rng.normal(size=(30, 3, 2))
    y = rng.normal(size=(3, 2))
    sp = spec(horizon=3)
    met = MetricRequest(metric_id="joint_trajectory_energy_fair", estimand="joint", axis="joint_trajectory", normalization="euclidean")
    got = run_benchmark_case(sp, met, S, y)
    assert got == pytest.approx(joint_trajectory_energy(S, y, estimator="fair"))
    bad = MetricRequest(metric_id="v13.energy.8member.selfpair", estimand="joint", axis="joint_trajectory", normalization="euclidean")
    with pytest.raises(InterfaceError):
        run_benchmark_case(sp, bad, S, y)


def test_marginal_axis_cannot_carry_joint_estimand():
    sp = spec()
    met = MetricRequest(metric_id="energy_joint", estimand="joint", axis="marginal", normalization="euclidean")
    with pytest.raises(InterfaceError):
        run_benchmark_case(sp, met, np.zeros((3, 2, 1)), np.zeros((2, 1)))
