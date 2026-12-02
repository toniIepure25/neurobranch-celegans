"""Tests for the extended V2 model family (M12-M15) and component instrumentation."""

from __future__ import annotations

import numpy as np
import pytest

from neurobranch.v2.metrics import crps_gaussian
from neurobranch.v2.models import MODEL_IDS, build


def _sequences(n: int = 5, frames: int = 160, neurons: int = 5, seed: int = 0):
    rng = np.random.default_rng(seed)
    a = 0.7 * np.eye(neurons) + 0.05 * rng.standard_normal((neurons, neurons))
    seqs = []
    for _ in range(n):
        x = np.zeros((frames, neurons), dtype=np.float32)
        noise = 0.3 * rng.standard_normal((frames, neurons))
        for t in range(1, frames):
            x[t] = a @ x[t - 1] + noise[t]
        seqs.append(x.astype(np.float32))
    return seqs


@pytest.mark.parametrize("model_id", ["M12", "M13", "M14", "M15", "M16", "M17", "M18"])
def test_extended_models_fit_and_predict(model_id):
    seqs = _sequences()
    model = build(model_id, seqs[0].shape[1], {"epochs": 2, "n_members": 2, "em_iters": 2})
    model.fit(seqs[:-1], (1, 5), seed=0)
    past = np.stack([seqs[-1][t - 8 : t] for t in range(20, 40)])
    mean, std = model.predict(past, 1)
    assert mean.shape == (past.shape[0], seqs[0].shape[1])
    assert std.shape == mean.shape
    assert np.isfinite(mean).all() and np.isfinite(std).all()
    assert (std > 0).all()
    assert model.n_parameters() > 0


@pytest.mark.parametrize("model_id", ["M13", "M14", "M15"])
def test_extended_models_reduce_their_training_loss(model_id):
    """The models must actually optimise (a 3-epoch contract test, not a performance claim).

    Whether they beat persistence on this system is decided by the benchmark, not here.
    """

    seqs = _sequences(frames=240)
    model = build(model_id, seqs[0].shape[1], {"epochs": 6, "n_members": 2})
    model.fit(seqs[:-1], (1, 5), seed=0)
    trace = getattr(model, "loss_trace_", [])
    assert len(trace) >= 2
    assert np.isfinite(trace).all()
    assert trace[-1] < trace[0]


def test_registry_covers_m00_to_m18():
    assert len(MODEL_IDS) == 21
    assert MODEL_IDS[-7:] == ("M12", "M13", "M14", "M15", "M16", "M17", "M18")
    assert len(set(MODEL_IDS)) == len(MODEL_IDS)


def test_diagnostics_reports_component_usage():
    seqs = _sequences()
    model = build("M11", seqs[0].shape[1], {"epochs": 2})
    model.fit(seqs[:-1], (1, 5), seed=0)
    past = seqs[-1][:24][None].repeat(12, axis=0)
    stats = model.diagnostics(past)
    for key in ("bank_ratio", "gate_mean", "gate_satur_hi", "gate_satur_lo", "residual_ratio", "mixture_entropy"):
        assert key in stats
        assert np.isfinite(stats[key])
    assert 0.0 <= stats["mixture_entropy"] <= 1.0 + 1e-6
    assert 0.0 <= stats["gate_mean"] <= 1.0


def test_mixture_model_is_deterministic_and_reproducible():
    seqs = _sequences()
    a = build("M12", seqs[0].shape[1], {"em_iters": 3}).fit(seqs[:-1], (1, 5), seed=0)
    b = build("M12", seqs[0].shape[1], {"em_iters": 3}).fit(seqs[:-1], (1, 5), seed=0)
    past = seqs[-1][:20][None].repeat(6, axis=0)
    m1, s1 = a.predict(past, 1)
    m2, s2 = b.predict(past, 1)
    assert np.allclose(m1, m2) and np.allclose(s1, s2)
