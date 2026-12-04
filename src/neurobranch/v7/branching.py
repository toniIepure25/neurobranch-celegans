"""Branching semantics A, B and C.

The three are not interchangeable, and the difference is the whole point of an intervention-aware world model:

* **A — statistical fan.** Draw independent noise for each branch. The spread answers "what might happen", not "what would
  happen if I did X". Two branches from A differ by noise as well as by input, so their difference is not an effect.
* **B — counterfactual with shared random numbers.** Draw one noise sequence and apply it to both branches. For a linear
  Gaussian model the difference is exactly the mean difference, i.e. the effect with the noise cancelled.
* **C — structural mechanism change.** Replace the mechanism itself (`F`, `B`, `H`) and propagate. No amount of shared
  noise makes B equal to C, because B holds the mechanism fixed by construction.

`mechanism_change` therefore takes two systems, not two input sequences, and a model fitted under one mechanism cannot
answer a C question about another.
"""

from __future__ import annotations

import numpy as np

__all__ = ['fan', 'counterfactual_pair', 'mechanism_change', 'branch_independence']


def fan(predict, history, inputs, n=512, seed=0):
    """Semantics A: independent draws from the predictive law for horizons 1..K.

    `predict(history, inputs)` must return a `(K, m)` array of means and a list of `(m, m)` covariances. Returns an
    `(n, K, m)` array of sampled trajectories.
    """
    mean, covs = predict(history, inputs)
    rng = np.random.default_rng(seed)
    out = np.zeros((n,) + mean.shape)
    for k, C in enumerate(covs):
        L = np.linalg.cholesky(0.5 * (C + C.T) + 1e-12 * np.eye(C.shape[0]))
        out[:, k, :] = mean[k] + rng.standard_normal((n, mean.shape[1])) @ L.T
    return out


def counterfactual_pair(predict, history, inputs_a, inputs_b, n=512, seed=0):
    """Semantics B: identical noise under both input sequences; returns the per-sample difference."""
    mean_a, cov_a = predict(history, inputs_a)
    mean_b, cov_b = predict(history, inputs_b)
    rng = np.random.default_rng(seed)
    K, m = mean_a.shape
    noise = np.zeros((n, K, m))
    for k in range(K):
        L = np.linalg.cholesky(0.5 * (cov_a[k] + cov_a[k].T) + 1e-12 * np.eye(m))
        noise[:, k, :] = rng.standard_normal((n, m)) @ L.T
    return (mean_b + noise) - (mean_a + noise), mean_b - mean_a


def mechanism_change(system_a, system_b, history, inputs, n=512, seed=0):
    """Semantics C: propagate the same noise through two mechanisms.

    Both systems must share `d` and `m`. Returns the per-sample difference in observations at each horizon 1..K, together
    with the two mean trajectories. The noise is shared, so the difference isolates the mechanism change.
    """
    if system_a.d != system_b.d or system_a.m != system_b.m:
        raise ValueError('mechanism change requires systems of the same dimension')
    post = system_a.posterior(history)
    rng = np.random.default_rng(seed)
    u_seq = np.asarray(inputs, dtype=float).reshape(-1)
    K = u_seq.size
    z0 = rng.multivariate_normal(post['mean'], 0.5 * (post['cov'] + post['cov'].T), size=n)
    w = rng.standard_normal((n, K, system_a.d))
    La = np.linalg.cholesky(system_a.Qw + 1e-12 * np.eye(system_a.d))
    Lb = np.linalg.cholesky(system_b.Qw + 1e-12 * np.eye(system_b.d))
    za, zb = z0.copy(), z0.copy()
    ya = np.zeros((n, K, system_a.m))
    yb = np.zeros((n, K, system_a.m))
    for k in range(K):
        u = u_seq[k]
        za = za @ system_a.F.T + w[:, k, :] @ La.T + (system_a.B[:, 0] * u if system_a.B.size else 0.0)
        zb = zb @ system_b.F.T + w[:, k, :] @ Lb.T + (system_b.B[:, 0] * u if system_b.B.size else 0.0)
        ya[:, k, :] = za @ system_a.H.T
        yb[:, k, :] = zb @ system_b.H.T
    return yb - ya, ya.mean(0), yb.mean(0)


def branch_independence(draws_a, draws_b):
    """Correlation between two branch draws, averaged over horizons and units: ~0 for A, 1 for B."""
    a = draws_a.reshape(draws_a.shape[0], -1)
    b = draws_b.reshape(draws_b.shape[0], -1)
    cors = []
    for j in range(a.shape[1]):
        if a[:, j].std() > 1e-12 and b[:, j].std() > 1e-12:
            cors.append(np.corrcoef(a[:, j], b[:, j])[0, 1])
    return float(np.mean(cors)) if cors else float('nan')
