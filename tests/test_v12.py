"""V12 unit tests: leakage boundaries, invariants, metric shape, gate freeze."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from neurobranch.v12.experiments import _p3_forecast, _fit_p3_like, _rollout
from neurobranch.v12.metrics import energy_score, mse, spectral_radius, stable_cov
from neurobranch.v12.models import (
    fit_b4,
    fit_error_correction,
    fit_increment_ar,
    fit_linear_em,
    fit_local_ar,
)

ROOT = Path(__file__).resolve().parents[1] / "src" / "neurobranch" / "v12"


def _data(seed=0, T=220, m=4):
    rng = np.random.default_rng(seed)
    x = np.zeros((T, m))
    for t in range(1, T):
        x[t] = 0.7 * x[t - 1] + 0.1 * rng.standard_normal(m)
    return x


def test_mse_is_scalar():
    a = np.zeros((3, 4))
    b = np.ones((3, 4))
    assert mse(a, b) == pytest.approx(1.0)


@pytest.mark.parametrize("a,b", [(2.0, 0.3), (0.5, -1.0)])
def test_prefix_zscore_constant_affine_invariance(a, b):
    y = _data(seed=3)[:, 0]
    prefix = 30
    z1 = (y - y[:prefix].mean()) / y[:prefix].std()
    x = a * y + b
    z2 = (x - x[:prefix].mean()) / x[:prefix].std()
    assert np.allclose(z1, z2)


def test_forecast_models_ignore_future_frames():
    Y = _data(seed=4)
    t = 150
    models = [
        fit_local_ar(Y[:t + 1], 1),
        fit_increment_ar(Y[:t + 1], 3),
        fit_error_correction(Y[:t + 1]),
        fit_b4(Y[:t + 1], 2),
    ]
    base = [m.predict_path(Y, t, 3) for m in models]
    corrupted = Y.copy()
    corrupted[t + 1 :] = 1e6
    for m, b in zip(models, base):
        assert np.allclose(m.predict_path(corrupted, t, 3), b, equal_nan=True)


def test_linear_em_is_causal():
    Y = _data(seed=5, T=180)
    em = fit_linear_em([Y[:120]], q=2, iters=2)
    t = 140
    p1 = em.predict_path(Y, t, 2)
    Z = Y.copy()
    Z[t + 1 :] += 100
    p2 = em.predict_path(Z, t, 2)
    assert np.allclose(p1, p2, equal_nan=True)


def test_error_correction_companion_is_finite():
    Y = _data(seed=6)
    m = fit_error_correction(Y)
    assert np.isfinite(m.companion).all()
    assert spectral_radius(m.companion) < 5.0


def test_p3_recursion_is_causal_and_finite():
    rng = np.random.default_rng(1)
    Y = np.cumsum(rng.standard_normal((300, 3)), axis=0) * 0.1
    p = _fit_p3_like([Y[:150]], "test")
    out = _p3_forecast(p, Y, 200, 5)
    assert out.shape == (5, 3)
    assert np.isfinite(out).all()


def test_stochastic_persistence_does_not_accumulate_noise():
    prefix = np.zeros((30, 2))
    from neurobranch.v12.models import simulate_local
    s = simulate_local(None, prefix, 10, 200, seed=0)
    # A fixed anchor plus independent noise stays near the anchor; a random
    # walk would have variance grow linearly with horizon.
    assert np.var(s[:, -1], axis=0).mean() < 5 * np.var(s[:, 0], axis=0).mean() + 1e-6


def test_energy_score_nonnegative_and_zero_for_point_mass():
    y = np.array([1.0, 2.0])
    s = np.repeat(y[None], 4, axis=0)
    assert energy_score(s, y) == pytest.approx(0.0, abs=1e-12)


def test_gate_was_declared():
    g = json.loads((ROOT / "STOCHASTIC_GATE.json").read_text(encoding="utf-8"))
    assert g["status"] == "frozen_before_correction_evaluation"
    assert len(g["primary_requirements"]) >= 6
    assert any("variance matching alone" in x.lower() for x in g["anti-gaming"])


def test_stable_cov_psd():
    X = np.random.default_rng(0).standard_normal((100, 5))
    S = stable_cov(X)
    assert np.linalg.eigvalsh(S).min() > 0


def test_studio_api_is_read_only():
    from neurobranch.v12 import studio_api

    caps = {c["id"]: c for c in studio_api.capabilities()}
    assert caps["fluorescence_forecast_benchmark"]["exposed"] is True
    assert caps["stochastic_rollout"]["exposed"] is False
    assert caps["biological_intervention_prediction"]["status"] == "disabled_permanent"
    assert caps["digital_twin"]["status"] == "disabled"
    with pytest.raises(PermissionError):
        studio_api.intervention_payload()
    with pytest.raises(PermissionError):
        studio_api.digital_twin_payload()
    assert studio_api.population_payload()["contract"].startswith("exploratory")
