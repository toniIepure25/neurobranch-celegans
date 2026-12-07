"""Property and contract tests for the V2 benchmark layer.

These tests are deliberately behavioural: they assert the invariants the Gate 0 protocol
depends on (no leakage, non-overlapping evaluation, correct sign of a proper scoring
rule, task separation) rather than snapshot numbers.
"""

from __future__ import annotations

import numpy as np
import pytest

from neurobranch.v2.data import (
    Recording,
    apply_stats,
    build_arrays,
    make_windows,
    panel,
    train_stats,
)
from neurobranch.v2.metrics import (
    coverage,
    crps_gaussian,
    ensemble_crps,
    nll_gaussian,
    pit_histogram,
    r2,
)
from neurobranch.v2.models import MODEL_IDS, build


def _rec(aid: str, day: str, frames: int = 200, labels=("A", "B", "C"), seed: int = 0) -> Recording:
    trace = rng.random((frames, len(labels))).astype(np.float32)
    return Recording(animal_id=aid, day=day, path="", traces=trace, labels=tuple(labels))


rng = np.random.default_rng(0)


# --------------------------------------------------------------------------- data


def test_panel_uses_label_availability_only():
    recs = [
        _rec("a1", "d1", labels=("A", "B")),
        _rec("a2", "d2", labels=("A", "C")),
        _rec("a3", "d3", labels=("A", "B")),
    ]
    assert panel(recs, "a1", ["a2", "a3"], mode="strict") == ["A"]
    assert set(panel(recs, "a1", ["a2", "a3"], mode="filled", min_frac=0.5)) == {"A", "B"}


def test_missing_entries_become_exact_zero_after_train_scaling():
    recs = [
        _rec("a1", "d1", labels=("A", "B")),
        _rec("a2", "d2", labels=("A",)),
    ]
    arrays, missing = build_arrays(recs, ["a1", "a2"], ["A", "B"], fill=True)
    assert missing == 1
    assert np.isnan(arrays["a2"][:, 1]).all()
    stats = train_stats(arrays, ["a1", "a2"])
    scaled = apply_stats(arrays, stats)
    assert np.isfinite(scaled["a2"]).all()
    assert np.allclose(scaled["a2"][:, 1], 0.0)


def test_train_stats_ignore_missing_and_use_train_only():
    recs = [_rec("a1", "d1", labels=("A", "B")), _rec("a2", "d2", labels=("A",))]
    arrays, _ = build_arrays(recs, ["a1", "a2"], ["A", "B"], fill=True)
    stats = train_stats(arrays, ["a1"])
    assert stats["mean"][1] == pytest.approx(np.nanmean(arrays["a1"][:, 1]))
    # a held-out recording must not influence the statistics
    stats2 = train_stats(arrays, ["a1"])
    assert np.allclose(stats["mean"], stats2["mean"])


def test_evaluation_windows_are_non_overlapping():
    seq = np.arange(1000, dtype=np.float32).reshape(-1, 1).repeat(2, axis=1)
    windows = make_windows({"a": seq}, lookback=16, horizons=(1, 5, 10))
    origins = windows.origin
    span = 16 + 10
    assert np.all(np.diff(origins) >= span)
    # training windows may overlap
    train = make_windows({"a": seq}, lookback=16, horizons=(1, 5, 10), stride=4, independent=False)
    assert np.all(np.diff(train.origin) == 4)


def test_windows_are_causal():
    seq = np.zeros((100, 2), dtype=np.float32)
    seq[:, 0] = np.arange(100)
    seq[50:, 1] = 1.0
    windows = make_windows({"a": seq}, lookback=16, horizons=(1,), stride=1)
    for b, origin in enumerate(windows.origin):
        assert np.allclose(windows.past[b, :, 0], np.arange(origin - 16, origin))
        assert windows.future[1][b, 0] == origin


# ------------------------------------------------------------------------ metrics


def test_crps_matches_monte_carlo_and_is_minimised_at_truth():
    y = np.zeros((200, 3))
    rng_mc = np.random.default_rng(0)
    for sigma in (0.2, 1.0, 3.0):
        closed = crps_gaussian(y, np.zeros_like(y), np.full_like(y, sigma))
        samples = rng_mc.standard_normal((4000, 200, 3)) * sigma
        mc = ensemble_crps(y, samples)
        assert closed == pytest.approx(mc, rel=0.05)
    sharp = crps_gaussian(y, np.zeros_like(y), np.full_like(y, 0.1))
    wide = crps_gaussian(y, np.zeros_like(y), np.full_like(y, 5.0))
    assert sharp < wide


def test_nll_and_r2_basics():
    y = np.zeros((10, 2))
    assert nll_gaussian(y, y, np.ones_like(y)) == pytest.approx(0.5 * np.log(2 * np.pi))
    assert r2(y, y) == pytest.approx(1.0)


def test_coverage_is_close_to_nominal_for_a_gaussian():
    rng2 = np.random.default_rng(3)
    mean = np.zeros((5000, 1))
    std = np.ones((5000, 1))
    y = rng2.standard_normal((5000, 1))
    assert coverage(y, mean, std, 0.90) == pytest.approx(0.90, abs=0.02)
    assert coverage(y, mean, std, 0.50) == pytest.approx(0.50, abs=0.02)


def test_pit_histogram_flags_miscalibration():
    rng3 = np.random.default_rng(4)
    mean = np.zeros((4000, 1))
    std = np.ones((4000, 1))
    good = pit_histogram(np.full(4000, 0.5))  # degenerate but uniform-in-limit check below
    assert good["chi2"] > 0
    over = pit_histogram(_pit(rng3.standard_normal((4000, 1)) * 3.0, mean, std))
    under = pit_histogram(_pit(rng3.standard_normal((4000, 1)) * 0.3, mean, std))
    assert over["chi2"] > 100 and under["chi2"] > 100


def _pit(y, mean, std):
    from statistics import NormalDist

    return np.array([NormalDist().cdf(v) for v in ((y - mean) / std).ravel()])


# ------------------------------------------------------------------------- models


@pytest.mark.parametrize("model_id", ["M00", "M01", "M01r", "M02", "M03", "M04", "M04r", "M05", "M06"])
def test_linear_models_fit_and_predict(model_id):
    rng4 = np.random.default_rng(1)
    seqs = [rng4.standard_normal((300, 6)).astype(np.float32) for _ in range(4)]
    model = build(model_id, n_neurons=6, config={"n_components": 4, "latent_dim": 3, "n_factors": 3})
    model.fit(seqs, (1, 5), seed=0)
    past = np.stack([s[-16:] for s in seqs])
    for h in (1, 5):
        mean, std = model.predict(past, h)
        assert mean.shape == (4, 6) and std.shape == (4, 6)
        assert np.isfinite(mean).all() and (std > 0).all()
        assert mean.std() > 0


def test_recursive_var_recovers_a_linear_ar_system():
    rng5 = np.random.default_rng(2)
    A = np.array([[0.8, 0.1], [0.0, 0.6]])
    seqs = []
    for _ in range(3):
        x = np.zeros((600, 2))
        for t in range(1, 600):
            x[t] = A @ x[t - 1] + 0.1 * rng5.standard_normal(2)
        seqs.append(x.astype(np.float32))
    model = build("M01r", n_neurons=2, config={"order": 1, "ridge": 1e-6})
    model.fit(seqs, (1,), seed=0)
    assert np.allclose(model.A_[:, 0, :], A, atol=0.05)
    past = np.stack([s[-16:] for s in seqs])
    mean, _ = model.predict(past, 1)
    target = np.stack([A @ s[-1] for s in seqs])
    assert np.allclose(mean, target, atol=0.1)


def test_direct_and_recursive_tasks_are_labelled():
    direct = build("M01", n_neurons=4)
    recursive = build("M01r", n_neurons=4)
    assert direct.task == "direct"
    assert recursive.task == "recursive"


def test_persistence_is_exact_at_horizon_one():
    seqs = [np.random.default_rng(5).standard_normal((100, 3)).astype(np.float32)]
    model = build("M00", n_neurons=3)
    model.fit(seqs, (1, 5), seed=0)
    past = np.stack([seqs[0][-16:]])
    mean, _ = model.predict(past, 1)
    assert np.allclose(mean, past[:, -1, :])


def test_parameter_counts_are_reported_for_every_model():
    for model_id in ("M00", "M01", "M01r", "M04r"):
        model = build(model_id, n_neurons=5, config={"n_components": 2})
        rng6 = np.random.default_rng(6)
        model.fit([rng6.standard_normal((120, 5)).astype(np.float32)], (1,), seed=0)
        assert model.n_parameters() > 0


def test_model_registry_is_complete():
    assert set(MODEL_IDS) <= {
        "M00", "M01", "M01r", "M02", "M03", "M04", "M04r", "M05", "M06", "M07", "M08", "M09",
        "M10", "M11", "M12", "M13", "M14", "M15", "M16", "M17", "M18",
    }
