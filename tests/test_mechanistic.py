from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from neurobranch.mechanistic.data import build_dataset, split_animals
from neurobranch.mechanistic.evaluate import rollout_skill
from neurobranch.mechanistic.model import DynamicsModel, fit_ridge, support_for

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/baskoylu2026/files"
LABELS = ROOT / "data/raw/baskoylu2026/neuropal_labels.tsv"
CONNECTOME = ROOT / "references/external/aconnectome_witvliet_2020_8_utf8.csv"


def test_masked_ridge_recovers_full_rank_linear_map() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(600, 6))
    a = rng.normal(scale=0.1, size=(6, 6))
    y = x @ a.T
    observed = np.ones_like(x, dtype=bool)
    model = fit_ridge(x, y, observed, np.ones((6, 6), dtype=bool), ridge=1e-10, name="test")
    assert np.allclose(model.predict(x), y, atol=1e-6)
    assert np.allclose(model.b, 0.0, atol=1e-6)


def test_shuffled_support_preserves_edge_count_and_diagonal() -> None:
    rng = np.random.default_rng(7)
    base = rng.random((8, 8)) > 0.7
    np.fill_diagonal(base, True)
    support = support_for("shuffled", base, rng)
    assert support.sum() == base.sum()
    assert np.all(np.diag(support))
    assert not np.array_equal(support, base)


def test_persistence_rollout_has_zero_skill() -> None:
    x = np.random.default_rng(1).normal(size=(40, 3))
    observed = np.ones(3, dtype=bool)
    model = DynamicsModel(
        name="persistence",
        A=np.eye(3),
        b=np.zeros(3),
        support=np.eye(3, dtype=bool),
        ridge=0.0,
    )
    assert rollout_skill(model, x, observed, horizon=5, stride=1) == pytest.approx(0.0)


@pytest.mark.requires_data
def test_animal_split_is_disjoint_on_real_data() -> None:
    if not (RAW.exists() and LABELS.exists() and CONNECTOME.exists()):
        pytest.skip("Baskoylu data or connectome not present")
    dataset = build_dataset(RAW, LABELS, CONNECTOME, min_animals=22)
    split = split_animals(dataset, seed=17)
    train = set(split["train"])
    val = set(split["validation"])
    test = set(split["test"])
    assert len(train) == 17 and len(val) == 5 and len(test) == 5
    assert not (train & val)
    assert not (train & test)
    assert not (val & test)
    assert len(train | val | test) == dataset.n_animals
