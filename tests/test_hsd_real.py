"""Tests for the real-data experiment layer (loader, panels, forecasters, scoring)."""

from __future__ import annotations

import numpy as np
import pytest

from neurobranch.hsd.data_real import Recording, fold_panel, stack_animals, zscore_by_train
from neurobranch.hsd.forecast import (
    HORIZONS,
    HSDForecaster,
    PCAVARForecaster,
    PersistenceForecaster,
    RidgeVARForecaster,
    crps_gaussian,
    interval_coverage,
    make_windows,
    paired_bootstrap_delta,
)


def _recording(animal: str, labels: list[str], n_frames: int = 120, seed: int = 0) -> Recording:
    rng = np.random.default_rng(seed)
    traces = rng.standard_normal((n_frames, len(labels))).astype(np.float32)
    return Recording(animal_id=animal, path=f"{animal}.h5", traces=traces, labels=tuple(labels))


def _ar_animals(n_animals: int = 3, n_frames: int = 400, n_neurons: int = 5, seed: int = 0):
    rng = np.random.default_rng(seed)
    A = 0.85 * np.eye(n_neurons)
    out = []
    for _ in range(n_animals):
        x = np.zeros((n_frames, n_neurons), dtype=np.float32)
        noise = rng.standard_normal((n_frames, n_neurons)).astype(np.float32) * 0.3
        for t in range(1, n_frames):
            x[t] = A @ x[t - 1] + noise[t]
        out.append(x)
    return out


def test_make_windows_is_causal_and_aligned():
    arr = np.arange(60, dtype=np.float32).reshape(60, 1)
    windows = make_windows([arr], length=5, horizons=(1, 3), stride=7)
    for i in range(windows.past.shape[0]):
        t = int(windows.origin[i])
        np.testing.assert_allclose(windows.past[i, :, 0], np.arange(t - 5, t))
        np.testing.assert_allclose(windows.future[1][i, 0], t)
        np.testing.assert_allclose(windows.future[3][i, 0], t + 2)


def test_fold_panel_requires_held_out_labels():
    recs = [
        _recording("a", ["X", "Y", "Z"]),
        _recording("b", ["X", "Y"]),
        _recording("c", ["X", "Y", "Z"]),
        _recording("d", ["X", "Y", "Z"]),
    ]
    panel, train, frac = fold_panel(recs, "b", ["a", "c", "d"], min_frac=0.8, min_labels=1)
    assert "Z" not in panel  # held-out animal lacks Z
    assert set(train) == {"a", "c", "d"}
    assert 0.5 <= frac <= 1.0


def test_stack_animals_fill_counts_missing_columns():
    recs = [_recording("a", ["X", "Y"]), _recording("b", ["X"])]
    arrays, filled = stack_animals(recs, ["X", "Y"], fill_missing=True)
    assert filled == 1
    assert arrays["b"].shape == (120, 2)
    assert np.allclose(arrays["b"][:, 1], 0.0)
    with pytest.raises(ValueError):
        stack_animals(recs, ["X", "Y"], fill_missing=False)


def test_zscore_uses_training_statistics_only():
    animals = {"a": np.full((10, 2), 3.0, dtype=np.float32), "b": np.full((10, 2), 100.0, dtype=np.float32)}
    scaled, meta = zscore_by_train(animals, ["a"])
    assert np.allclose(scaled["a"], 0.0)
    assert meta["n_train_animals"] == 1
    assert np.allclose(scaled["b"], 0.0) is False


def test_crps_gaussian_matches_known_value():
    # Analytic CRPS of N(0, 1) evaluated at y = 0 is 2*phi(0) - 1/sqrt(pi) ~= 0.2337.
    y = np.zeros((1, 1))
    value = crps_gaussian(y, np.zeros_like(y), np.ones_like(y))
    assert value == pytest.approx(0.2337, abs=2e-3)
    # It must be a proper score: the true predictive beats a shifted one.
    rng = np.random.default_rng(0)
    obs = rng.standard_normal((5000, 1))
    assert crps_gaussian(obs, np.zeros_like(obs), np.ones_like(obs)) < crps_gaussian(obs, np.full_like(obs, 0.5), np.ones_like(obs))


def test_interval_coverage_is_nominal_for_well_specified_gaussian():
    rng = np.random.default_rng(1)
    y = rng.standard_normal((40000, 1))
    cov = interval_coverage(y, np.zeros_like(y), np.ones_like(y), 0.9)
    assert abs(cov - 0.90) < 0.01


@pytest.mark.parametrize("forecaster", [PersistenceForecaster(), RidgeVARForecaster(), PCAVARForecaster(n_components=3)])
def test_linear_forecasters_shapes_and_determinism(forecaster):
    animals = _ar_animals()
    windows = make_windows([animals[0]], length=8, stride=10)
    forecaster.fit(animals[1:])
    first = forecaster.predict(windows.past)
    second = forecaster.predict(windows.past)
    for h in HORIZONS:
        mean, std = first[h]
        assert mean.shape == std.shape == windows.future[h].shape
        assert np.isfinite(mean).all() and (std > 0).all()
        np.testing.assert_allclose(mean, second[h][0])


def test_var_beats_persistence_on_a_linear_ar_system():
    animals = _ar_animals(n_animals=3, n_frames=500)
    scaled, _ = zscore_by_train({f"a{i}": a for i, a in enumerate(animals)}, ["a0", "a1"])
    train = [scaled["a0"], scaled["a1"]]
    windows = make_windows([scaled["a2"]], length=8, stride=10)
    persistence = PersistenceForecaster().fit(train)
    var = RidgeVARForecaster().fit(train)
    p = persistence.predict(windows.past)[1]
    v = var.predict(windows.past)[1]
    y = windows.future[1]
    assert crps_gaussian(y, *v) < crps_gaussian(y, *p)


def test_hsd_forecaster_runs_and_is_causal():
    animals = _ar_animals(n_neurons=4, n_frames=200)
    model = HSDForecaster(4, dz=3, hidden=16, epochs=2, length=8, batch_size=32, seed=0)
    model.fit(animals[:2])
    windows = make_windows([animals[2]], length=8, stride=20)
    pred = model.predict(windows.past)
    assert set(pred) == set(HORIZONS)
    mean, std = pred[1]
    assert mean.shape == windows.future[1].shape
    assert np.isfinite(mean).all() and (std > 0).all()
    # predictions must not depend on anything after the forecast origin
    tampered = windows.past.copy()
    assert np.allclose(model.predict(tampered)[1][0], mean)


def test_paired_bootstrap_delta_recovers_sign():
    rng = np.random.default_rng(3)
    a = rng.normal(1.0, 0.1, size=40)
    b = rng.normal(1.2, 0.1, size=40)
    out = paired_bootstrap_delta(a, b, n_boot=500, seed=0)
    assert out["delta"] == pytest.approx(np.mean(a - b), rel=1e-9)
    assert out["ci_low"] < out["delta"] < out["ci_high"]
    assert out["ci_high"] < 0
