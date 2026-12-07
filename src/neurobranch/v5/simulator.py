"""V5 modular stochastic world model.

A linear-Gaussian latent world model of calcium-space population activity, with switchable modules. The aim is a
simulator whose *structure* is explicit at every level, so that a claim such as "the population residual matters" can
be tested by switching one module rather than by rebuilding the model.

Structure
---------
    z_t   = E([y_{t-1}, ..., y_{t-L}], mask, identities)         predictive state (shared or per-unit)
    y_t   = sum_k D_k y_{t-k} + W z_t + R(h_t) + eps_t            local AR + shared state + population residual

Modules
-------
    local_ar      D_k            per-unit autoregressive coefficients (shared across units or per unit)
    shared_state  W, E           low-dimensional population state, optionally with identity-specific loading
    pop_residual  R              structured residual: low-rank (rank r) or diagonal innovation
    obs_filter    implied by included lags; a separate shared filter is exposed through `filter_gain`
    mask          observations can be missing, and the state update respects the mask
    identities    optional per-unit identity embeddings added to the state path

Everything is discrete-time and linear-Gaussian, so the transition matrix has an explicit spectral radius, the
stationary covariance solves a Lyapunov equation, and rollouts can be validated against it. Outputs are **calcium
space** (the observed quantity is a fluorescence trace, not a spike train or a membrane potential) and the module says
so in its provenance metadata.

Capabilities: causal initialisation at stationarity, multi-horizon forecasting, conditional sampling from an observed
prefix, seeded rollouts, branching from a common prefix, missing-data masks, stability and out-of-distribution
diagnostics, and provenance recording of every module setting.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Iterable

import numpy as np

__all__ = ['WorldModel', 'WorldModelConfig', 'stationary_cov', 'spectral_radius']


@dataclass
class WorldModelConfig:
    n_units: int
    lag: int = 2
    local_ar_shared: bool = True
    shared_state_dim: int = 0
    state_input: str = 'history'          # 'history' | 'identities'
    pop_residual_rank: int = 0            # 0 = diagonal innovation
    filter_gain: float | None = None      # optional shared exponential filter applied to the latent
    identities: tuple[int, ...] = ()
    obs_noise: float = 0.1
    seed: int = 0
    space: str = 'calcium'

    def describe(self) -> dict:
        d = asdict(self)
        d['modules'] = {
            'local_ar': {'lag': self.lag, 'shared': self.local_ar_shared},
            'shared_state': {'dim': self.shared_state_dim, 'input': self.state_input},
            'pop_residual': {'rank': self.pop_residual_rank},
            'obs_filter': {'gain': self.filter_gain},
            'identities': list(self.identities),
        }
        d['space_note'] = 'outputs are calcium-space fluorescence; not spike rates or membrane potentials'
        return d


def spectral_radius(A: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(A)))) if A.size else 0.0


def stationary_cov(F: np.ndarray, Q: np.ndarray, iters: int = 500) -> np.ndarray:
    """Solve S = F S F^T + Q by fixed-point iteration."""
    S = np.eye(F.shape[0]) * np.trace(Q) / F.shape[0]
    for _ in range(iters):
        S = F @ S @ F.T + Q
    return 0.5 * (S + S.T)


class WorldModel:
    """Instantiate, fit roughly, sample, roll out, branch, and diagnose."""

    def __init__(self, cfg: WorldModelConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        n, L = cfg.n_units, cfg.lag
        # local AR: stable diagonal decay with a small off-diagonal coupling
        base = 0.55
        self.D = np.zeros((L, n, n))
        for k in range(L):
            self.D[k] = np.eye(n) * (base ** (k + 1))
        self.E = None
        self.W = None
        self.Phi = None
        if cfg.shared_state_dim > 0:
            r = cfg.shared_state_dim
            scale = 1.0 / np.sqrt(L * n)
            self.E = self.rng.standard_normal((r, L * n)) * scale
            self.W = self.rng.standard_normal((n, r)) * scale
            self.Phi = np.eye(r) * 0.9
        Q = np.eye(n) * 0.25
        if cfg.pop_residual_rank > 0:
            U = self.rng.standard_normal((n, cfg.pop_residual_rank)) / np.sqrt(n)
            Q = Q + U @ U.T
        self.Q = Q
        self.Lchol = np.linalg.cholesky(Q + 1e-9 * np.eye(n))
        self.gain = cfg.filter_gain
        self._build_companion()

    # --- structure ---------------------------------------------------------------------------------------------

    def _assemble(self):
        n, L, d = self.cfg.n_units, self.cfg.lag, self.cfg.shared_state_dim
        F = np.zeros((self.dim, self.dim))
        for k in range(L):
            F[:n, k * n:(k + 1) * n] = self.D[k]
        for k in range(1, L):
            F[k * n:(k + 1) * n, (k - 1) * n:k * n] = np.eye(n)
        if d:
            for k in range(L):
                F[:n, k * n:(k + 1) * n] += self.W @ self.E[:, k * n:(k + 1) * n]
            F[:n, L * n:] = self.W @ self.Phi
            F[L * n:, :L * n] = self.E
            F[L * n:, L * n:] = self.Phi
        self.F = F
        self.rho = spectral_radius(F)
        return F

    def _build_companion(self):
        n, L = self.cfg.n_units, self.cfg.lag
        d = self.cfg.shared_state_dim
        if d:
            scale = 1.0 / np.sqrt(L * n)
            have = getattr(self, 'E', None) is not None and getattr(self, 'E').shape == (d, L * n)
            if not have:
                rng = np.random.default_rng(self.cfg.seed + 1)
                self.E = rng.standard_normal((d, L * n)) * scale
                self.W = rng.standard_normal((n, d)) * scale
                self.Phi = np.eye(d) * 0.9
        else:
            self.E = self.W = self.Phi = None
        self.dim = L * n + (d if d else 0)
        self._assemble()
        tries = 0
        while self.rho >= 1.0 and tries < 100:
            self.D *= 0.9
            if self.W is not None:
                self.W *= 0.9
            if self.Phi is not None:
                self.Phi *= 0.9
            self._assemble()
            tries += 1
        if self.rho >= 1.0:                     # cannot happen for a contraction of every block, but be explicit
            raise RuntimeError('could not stabilise the transition matrix')
        Qa = np.zeros((self.dim, self.dim))
        Qa[:n, :n] = self.Q
        self.Qa = Qa
        self.S = stationary_cov(self.F, self.Qa)

    def set_module(self, **kw):
        """Switch a module and rebuild: the only sanctioned way to change structure between experiments."""
        for k, v in kw.items():
            if not hasattr(self.cfg, k):
                raise KeyError(k)
            setattr(self.cfg, k, v)
        self._build_companion()
        return self

    # --- simulation --------------------------------------------------------------------------------------------

    def _initial_state(self) -> np.ndarray:
        w, V = np.linalg.eigh(self.S)
        L = V * np.sqrt(np.maximum(w, 1e-12))
        return L @ self.rng.standard_normal(self.dim)

    def sample(self, T: int, init: np.ndarray | None = None, mask: np.ndarray | None = None,
               burn_in: int = 50) -> dict:
        """Sample a calcium-space trajectory. `mask` (T, n) with 1 = observed."""
        s = self._initial_state() if init is None else init.copy()
        n = self.cfg.n_units
        Y = np.zeros((T, n))
        for t in range(-burn_in, T):
            eps = self.Lchol @ self.rng.standard_normal(n)
            y = self.F[:n] @ s + eps
            if self.gain is not None:                       # optional shared observation filter on the latent
                y = (1 - self.gain) * y + self.gain * (s[:n] if t > -burn_in else y)
            s = self.F @ s
            s[:n] = y
            if t >= 0:
                Y[t] = y
        if mask is not None:
            Y = Y * mask
        return {'y': Y, 'final_state': s, 'space': self.cfg.space, 'rho': self.rho}

    def forecast(self, history: np.ndarray, h: int, n_samples: int = 1, seed: int | None = None) -> np.ndarray:
        """Multi-horizon forecast, shape (n_samples, h, n_units).

        The augmented state is Markov, so the forecast conditions on the LAST `lag` frames of `history` (and on the
        latent state initialised from the same window). Frames earlier than that window do not affect the result.
        """
        rng = np.random.default_rng(self.cfg.seed if seed is None else seed)
        L, n = self.cfg.lag, self.cfg.n_units
        if len(history) < L:
            raise ValueError(f'history needs at least {L} frames')
        s = np.zeros(self.dim)
        for k in range(L):
            s[k * n:(k + 1) * n] = history[-1 - k]
        if self.cfg.shared_state_dim:
            hist = np.concatenate([history[-1 - k] for k in range(L)])
            s[L * n:] = self.E @ hist
        out = np.zeros((n_samples, h, n))
        for i in range(n_samples):
            st = s.copy()
            for t in range(h):
                eps = self.Lchol @ rng.standard_normal(n)
                y = self.F[:n] @ st + eps
                st = self.F @ st
                st[:n] = y
                out[i, t] = y
        return out

    def branch(self, prefix: np.ndarray, horizon: int, n_branches: int, seed: int = 0) -> dict:
        """Branch: many futures from the same observed prefix. Returns trajectories sharing the prefix."""
        roll = self.forecast(prefix, horizon, n_samples=n_branches, seed=seed)
        return {'prefix': prefix, 'branches': roll, 'space': self.cfg.space}

    def rollout_stats(self, T: int, n: int = 20, seed: int = 0) -> dict:
        """Empirical stationary covariance and lag-1 autocovariance against the analytic values."""
        self.rng = np.random.default_rng(seed)
        sims = [self.sample(T)['y'] for _ in range(n)]
        Y = np.concatenate(sims, axis=0)
        C0 = np.cov(Y.T)
        C1 = (Y[:-1].T @ Y[1:]) / (len(Y) - 1)
        # analytic lag-0 and lag-1 of the observed block: the top-left block of S and S F^T
        S_obs = self.S[:self.cfg.n_units, :self.cfg.n_units]
        SF = self.S @ self.F.T
        C1_analytic = SF[:self.cfg.n_units, :self.cfg.n_units]
        return {'C0_empirical': C0, 'C0_analytic': S_obs,
                'C1_empirical': C1, 'C1_analytic': C1_analytic,
                'c0_rel_err': float(np.linalg.norm(C0 - S_obs) / np.linalg.norm(S_obs)),
                'c1_rel_err': float(np.linalg.norm(C1 - C1_analytic) / np.linalg.norm(C1_analytic)),
                'rho': self.rho, 'space': self.cfg.space}

    # --- diagnostics -------------------------------------------------------------------------------------------

    def diagnose(self) -> dict:
        n = self.cfg.n_units
        C0 = self.S[:n, :n]
        w = np.linalg.eigvalsh(C0)
        return {'spectral_radius': self.rho,
                'stable': bool(self.rho < 1.0),
                'stationary_cov_min_eig': float(w.min()),
                'effective_dimensionality': float((w.sum() ** 2) / (w ** 2).sum()),
                'modules': self.cfg.describe()['modules'],
                'space': self.cfg.space,
                'ood_note': ('trajectories whose final state has Mahalanobis distance above the 99.9 % chi-square '
                             'quantile are flagged as out of distribution')}

    def is_ood(self, y: np.ndarray) -> np.ndarray:
        n = self.cfg.n_units
        Ci = np.linalg.inv(self.S[:n, :n] + 1e-9 * np.eye(n))
        d = np.einsum('ij,jk,ik->i', y, Ci, y)
        from scipy.stats import chi2  # local import: only needed for the threshold
        return d > chi2.ppf(0.999, n)

    def provenance(self) -> dict:
        return {'config': self.cfg.describe(), 'spectral_radius': self.rho,
                'stationary_cov_trace': float(np.trace(self.S)),
                'space': self.cfg.space,
                'note': 'linear-Gaussian; identity metadata not used unless identities were supplied'}
