"""Shared subject-disjoint splitting and nested model selection."""

from __future__ import annotations

import numpy as np

from .models import Ridge


def grouped_folds(units: list[str], k: int = 5, seed: int = 20261207) -> dict[str, int]:
    """Deterministic balanced assignment of whole subjects to folds."""
    order = sorted(units)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(order))
    return {order[i]: int(rank % k) for rank, i in enumerate(perm)}


def outer_split(folds: dict[str, int], fold: int) -> tuple[list[str], list[str]]:
    train = [s for s, f in folds.items() if f != fold]
    test = [s for s, f in folds.items() if f == fold]
    return sorted(train), sorted(test)


def inner_folds(units: list[str], k: int = 4, seed: int = 7) -> list[tuple[list[str], list[str]]]:
    folds = grouped_folds(units, k=k, seed=seed)
    out = []
    for f in range(k):
        tr = sorted(s for s, g in folds.items() if g != f)
        va = sorted(s for s, g in folds.items() if g == f)
        out.append((tr, va))
    return out


def concat_subjects(arrays: dict[str, np.ndarray], units: list[str]) -> np.ndarray:
    return np.concatenate([arrays[u] for u in units], axis=0)


def select_and_fit_ridge(
    x_by_subject: dict[str, np.ndarray],
    y_by_subject: dict[str, np.ndarray],
    train_units: list[str],
    test_units: list[str],
    alphas=(0.1, 1.0, 10.0, 100.0, 1000.0),
    inner_k: int = 4,
    seed: int = 7,
) -> tuple[float, np.ndarray]:
    """Nested selection of ridge alpha over training subjects only."""
    best_alpha, best_score = alphas[0], np.inf
    for tr, va in inner_folds(train_units, k=inner_k, seed=seed):
        xtr = concat_subjects(x_by_subject, tr)
        ytr = concat_subjects(y_by_subject, tr)
        xva = concat_subjects(x_by_subject, va)
        yva = concat_subjects(y_by_subject, va)
        for alpha in alphas:
            model = Ridge(alpha=alpha).fit(xtr, ytr)
            score = float(np.mean((model.predict(xva) - yva) ** 2))
            if score < best_score:
                best_alpha, best_score = alpha, score
    xtr = concat_subjects(x_by_subject, train_units)
    ytr = concat_subjects(y_by_subject, train_units)
    model = Ridge(alpha=best_alpha).fit(xtr, ytr)
    xte = concat_subjects(x_by_subject, test_units)
    return best_alpha, model.predict(xte)


def target_variance(y_by_subject: dict[str, np.ndarray], units: list[str]) -> float:
    y = concat_subjects(y_by_subject, units)
    return float(np.mean(np.var(y, axis=0)))
