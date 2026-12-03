"""Synthetic ground-truth generators for V4, with the mechanism recorded alongside the data.

Every generator returns a dict with `obs` (frames x neurons), the true latent state, the true parameters and the
mechanism name, so that a recovery claim can be checked against what was actually simulated rather than against
what the fit happened to produce.

The generators deliberately include the hard cases the programme needs: signals observed through a one-pole
calcium-like filter (so the observation pole and the dynamics pole must be separated), shared latent dynamics with
recording-specific loading matrices (the alignment problem), and a controlled system with a known intervention
effect (the interventional problem).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SyntheticSystem:
    obs: np.ndarray            # (T, N) observed traces
    latent: np.ndarray         # (T, d) true latent state
    A: np.ndarray              # latent transition operator (d x d)
    C: np.ndarray              # loading (N x d)
    Q: np.ndarray              # latent process noise covariance (d x d)
    R: np.ndarray              # observation noise variance (N,)
    gamma: float               # observation filter pole (0 = identity observation)
    mechanism: str
    meta: dict = field(default_factory=dict)
    oracle: np.ndarray | None = None   # a state that is sufficient by construction: (latent, filtered signal)


def _stable(A: np.ndarray, rho: float) -> np.ndarray:
    """Rescale an operator so its spectral radius is exactly `rho`."""
    ev = np.max(np.abs(np.linalg.eigvals(A))) if A.size else 1.0
    return A * (rho / max(ev, 1e-9))


def var1_latent(T, d, N, rho=0.85, gamma=0.0, q=0.5, r=0.3, seed=0, mechanism='var1_identity'):
    rng = np.random.default_rng(seed)
    A = _stable(rng.standard_normal((d, d)) / np.sqrt(d), rho)
    Q = q * np.eye(d)
    C = rng.standard_normal((N, d)) / np.sqrt(d)
    x = np.zeros(d)
    lat = np.zeros((T, d))
    for t in range(T):
        x = A @ x + np.sqrt(q) * rng.standard_normal(d)
        lat[t] = x
    clean = lat @ C.T
    if gamma > 0:
        c = np.zeros(N)
        obs_clean = np.zeros((T, N))
        for t in range(T):
            c = gamma * c + clean[t]
            obs_clean[t] = c
    else:
        obs_clean = clean
    obs = obs_clean + np.sqrt(r) * rng.standard_normal((T, N))
    oracle = np.hstack([lat, obs_clean])   # filter state included: sufficient by construction
    return SyntheticSystem(obs, lat, A, C, Q, r * np.ones(N), gamma, mechanism,
                           {'rho': rho, 'q': q, 'r': r, 'seed': seed}, oracle=oracle)


def shared_latent_two_recordings(T, d, N, rho=0.85, gamma=0.9, q=0.5, r=0.3, n_rec=3, seed=0,
                                 identical_loadings=False):
    """Several recordings of the SAME latent dynamics, each with its own loading matrix and its own noise.

    This is the alignment problem in its cleanest form: the latents are shared, the observation coordinates are not.
    Zero-shot alignment must recover the shared predictive subspace from the lagged statistics alone.
    """
    rng = np.random.default_rng(seed)
    A = _stable(rng.standard_normal((d, d)) / np.sqrt(d), rho)
    Q = q * np.eye(d)
    C_shared = rng.standard_normal((N, d)) / np.sqrt(d)
    recs = []
    for k in range(n_rec):
        x = np.zeros(d)
        lat = np.zeros((T, d))
        for t in range(T):
            x = A @ x + np.sqrt(q) * rng.standard_normal(d)
            lat[t] = x
        C = C_shared if identical_loadings else rng.standard_normal((N, d)) / np.sqrt(d)
        clean = lat @ C.T
        if gamma > 0:
            c = np.zeros(N)
            obs_clean = np.zeros((T, N))
            for t in range(T):
                c = gamma * c + clean[t]
                obs_clean[t] = c
        else:
            obs_clean = clean
        obs = obs_clean + np.sqrt(r) * rng.standard_normal((T, N))
        recs.append(SyntheticSystem(obs, lat, A, C, Q, r * np.ones(N), gamma, 'shared_latent',
                                    {'rho': rho, 'q': q, 'r': r, 'recording': k, 'seed': seed,
                                     'identical_loadings': identical_loadings}))
    return recs


def heterogeneous_two_recordings(T, d, N, rho=(0.85, 0.6), gamma=0.9, q=0.5, r=0.3, seed=0):
    """Two recordings with genuinely DIFFERENT latent operators: alignment must not pretend they are the same."""
    rng = np.random.default_rng(seed)
    recs = []
    for k, rk in enumerate(rho):
        A = _stable(rng.standard_normal((d, d)) / np.sqrt(d), rk)
        x = np.zeros(d)
        lat = np.zeros((T, d))
        for t in range(T):
            x = A @ x + np.sqrt(q) * rng.standard_normal(d)
            lat[t] = x
        C = rng.standard_normal((N, d)) / np.sqrt(d)
        clean = lat @ C.T
        if gamma > 0:
            c = np.zeros(N)
            obs_clean = np.zeros((T, N))
            for t in range(T):
                c = gamma * c + clean[t]
                obs_clean[t] = c
        else:
            obs_clean = clean
        obs = obs_clean + np.sqrt(r) * rng.standard_normal((T, N))
        recs.append(SyntheticSystem(obs, lat, A, C, q * np.eye(d), r * np.ones(N), gamma,
                                    'heterogeneous', {'rho': rk, 'recording': k, 'seed': seed}))
    return recs


def delayed_effect(T, d, N, rho=0.85, gamma=0.9, q=0.5, r=0.3, effect=1.0, delay=3, target=0, seed=0):
    """A system with a KNOWN intervention: at time T//2 a pulse of size `effect` is added to latent component
    `target`, after which its effect propagates through A. Used to test whether a representation trained only on
    spontaneous data preserves information about an intervention it never saw."""
    rng = np.random.default_rng(seed)
    A = _stable(rng.standard_normal((d, d)) / np.sqrt(d), rho)
    C = rng.standard_normal((N, d)) / np.sqrt(d)
    x = np.zeros(d)
    lat = np.zeros((T, d))
    t_on = T // 2
    for t in range(T):
        x = A @ x + np.sqrt(q) * rng.standard_normal(d)
        if t == t_on + delay:
            x[target] += effect
        lat[t] = x
    clean = lat @ C.T
    if gamma > 0:
        c = np.zeros(N)
        obs_clean = np.zeros((T, N))
        for t in range(T):
            c = gamma * c + clean[t]
            obs_clean[t] = c
    else:
        obs_clean = clean
    obs = obs_clean + np.sqrt(r) * rng.standard_normal((T, N))
    return SyntheticSystem(obs, lat, A, C, q * np.eye(d), r * np.ones(N), gamma, 'delayed_effect',
                           {'effect': effect, 'delay': delay, 'target': target, 't_on': t_on,
                            'rho': rho, 'seed': seed})


def missing_neurons(sys_: SyntheticSystem, frac, seed=0) -> SyntheticSystem:
    """Zero out a random subset of neurons in the observation, leaving the latent dynamics untouched."""
    rng = np.random.default_rng(seed)
    obs = sys_.obs.copy()
    N = obs.shape[1]
    drop = rng.choice(N, size=max(1, int(frac * N)), replace=False)
    obs[:, drop] = np.nan
    out = SyntheticSystem(obs, sys_.latent, sys_.A, sys_.C, sys_.Q, sys_.R, sys_.gamma, sys_.mechanism,
                          dict(sys_.meta, dropped=drop.tolist()))
    return out
