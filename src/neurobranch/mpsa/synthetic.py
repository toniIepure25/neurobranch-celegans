"""Synthetic systems with known ground truth for observability and sufficiency tests.

Design note: subject-disjoint generalisation is only identifiable if the
observation map is shared across subjects.  Each cohort therefore fixes a
system ``(A, C)`` and draws independent noise realisations per subject; an
optional ``heterogeneity`` perturbs ``C`` to create a controlled distribution
shift.  The fully observed cohort is the negative control: once the current
observation is available, extra history should add little.
"""

from __future__ import annotations

import numpy as np


def _random_stable_matrix(d: int, radius: float, rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    eig = np.exp(rng.uniform(np.log(0.5), np.log(radius), size=d))
    return q @ np.diag(eig) @ q.T


def _simulate(
    a: np.ndarray,
    c: np.ndarray,
    n_steps: int,
    process_noise: float,
    obs_noise: float,
    rng: np.random.Generator,
    switching: bool = False,
    switch_every: int = 400,
) -> dict:
    d = a.shape[-1]
    p = c.shape[0]
    x = np.zeros((n_steps, d))
    regimes = np.zeros(n_steps, dtype=int)
    for t in range(1, n_steps):
        if switching:
            regime = (t // switch_every) % 2
            regimes[t] = regime
            step = a[regime] @ x[t - 1]
        else:
            step = a @ x[t - 1]
        x[t] = step + process_noise * rng.normal(size=d)
    y = x @ c.T + obs_noise * rng.normal(size=(n_steps, p))
    return {"x": x, "y": y, "behaviour": x[:, 0], "regime": regimes}


def cohort(
    kind: str,
    n_subjects: int,
    n_steps: int,
    seed: int = 20261207,
    d: int = 3,
    p: int = 12,
    radius: float = 0.95,
    process_noise: float = 0.2,
    obs_noise: float = 0.3,
    heterogeneity: float = 0.0,
) -> list[dict]:
    """Shared dynamics/observation map with per-subject noise realisations.

    ``kind``: ``linear`` (partially observed), ``switching`` (hidden regimes) or
    ``markov`` (fully observed, ``p == d``, identity map).
    """
    rng = np.random.default_rng(seed)
    if kind == "markov":
        a = _random_stable_matrix(d, 0.9, rng)
        c = np.eye(d)
        p = d
    elif kind == "switching":
        a = np.stack([_random_stable_matrix(d, 0.97, rng) for _ in range(2)])
        c = rng.normal(size=(p, d))
    elif kind == "linear":
        a = _random_stable_matrix(d, radius, rng)
        c = rng.normal(size=(p, d))
    else:
        raise ValueError(kind)

    out = []
    for i in range(n_subjects):
        sub_rng = np.random.default_rng(rng.integers(1 << 31))
        c_sub = c if heterogeneity == 0 else c + heterogeneity * sub_rng.normal(size=c.shape)
        system = _simulate(
            a,
            c_sub,
            n_steps,
            process_noise,
            obs_noise,
            sub_rng,
            switching=(kind == "switching"),
        )
        system.update({"subject": f"sub{i:03d}", "A": a, "C": c_sub})
        out.append(system)
    return out
