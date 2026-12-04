"""B5/B6: a structured latent-dynamics + observation-filter model.

The generating systems observe a filtered state: `y_t = c_t + v_t` with `c_t` following slower kinetics. B4 treats the
latent state as a single linear-Gaussian chain. B5 separates the neural dynamics from the observation filter:

    s_{t+1} = A s_t + B u_t + w_t,          w_t ~ N(0, Q)
    y_t     = D s_t + Gamma y_{t-1} + e_t,  e_t ~ N(0, R)

The `Gamma y_{t-1}` term is the observation-filter memory (calcium decay, haemodynamic lag). It is a structured
augmented state space: the joint state is `[s_t; y_t]`, with

    [s_{t+1}; y_{t+1}] = [[A, 0], [D A, Gamma]] [s_t; y_t] + [[B], [D B]] u_t + [[w], [D w + e]]

and the observation is `y_t = [0, I] [s_t; y_t]` (exact). B6 is the analytic multi-horizon predictive law obtained by
propagating this joint Gaussian; no Monte Carlo and no learned predictive head.

Estimation is a block-coordinate EM. Given `Gamma`, the observation is `z_t = y_t - Gamma y_{t-1} = D s_t + e_t`; a
Kalman smoother on `z` gives the state moments; `A, B, Q` and `D, R` follow by regression, and `Gamma` follows by
regressing `y_t - D s_t` on `y_{t-1}`. The E-step and M-step alternate to convergence. The first frame of a window has
no `y_{t-1}`, so it is treated as `z=y` with the same `R`; this is a boundary approximation, recorded in the model card.

B5 is deployable: it sees only `y` and `u`. A separate privileged diagnostic can replace `Gamma` with the known
generator kinetics; that is labelled and never used in a deployable comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from .identification import LinearGaussianModel, _kalman_smoother, subspace_identify

__all__ = ['ObservationFilterModel', 'fit_observation_filter']


@dataclass
class ObservationFilterModel:
    A: np.ndarray
    B: np.ndarray
    Q: np.ndarray
    D: np.ndarray
    Gamma: np.ndarray
    R: np.ndarray
    n_s: int
    L: int = 8
    name: str = 'B5'
    meta: dict = field(default_factory=dict)
    P0: np.ndarray | None = None

    def __post_init__(self):
        self.A = np.asarray(self.A, float)
        self.B = np.asarray(self.B, float).reshape(self.A.shape[0], -1)
        self.Q = 0.5 * (np.asarray(self.Q, float) + np.asarray(self.Q, float).T)
        self.D = np.asarray(self.D, float)
        self.Gamma = np.asarray(self.Gamma, float)
        self.R = 0.5 * (np.asarray(self.R, float) + np.asarray(self.R, float).T)
        if self.P0 is None:
            try:
                self.P0 = solve_discrete_lyapunov(self.A, self.Q)
            except Exception:
                self.P0 = np.eye(self.A.shape[0])
        self.P0 = 0.5 * (self.P0 + self.P0.T) + 1e-8 * np.eye(self.A.shape[0])

    @property
    def m(self) -> int:
        return self.D.shape[0]

    def filter_window(self, Y: np.ndarray, U: np.ndarray, t: int, L: int | None = None) -> dict:
        L = self.L if L is None else L
        t0 = t - L + 1
        x = np.zeros(self.n_s)
        P = self.P0.copy()
        for j in range(L):
            if j > 0:
                u = float(U[t0 + j - 1])
                x = self.A @ x + self.B[:, 0] * u
                P = self.A @ P @ self.A.T + self.Q
                P = 0.5 * (P + P.T)
                z = Y[t0 + j] - self.Gamma @ Y[t0 + j - 1]
            else:
                z = Y[t0]
            S = self.D @ P @ self.D.T + self.R + 1e-10 * np.eye(self.m)
            K = P @ self.D.T @ np.linalg.inv(S)
            x = x + K @ (z - self.D @ x)
            P = (np.eye(self.n_s) - K @ self.D) @ P
            P = 0.5 * (P + P.T)
        return {'mean': x, 'cov': P}

    def _joint_matrices(self):
        n, m = self.n_s, self.m
        F = np.zeros((n + m, n + m))
        F[:n, :n] = self.A
        F[n:, :n] = self.D @ self.A
        F[n:, n:] = self.Gamma
        Ba = np.vstack([self.B, self.D @ self.B])
        Qa = np.zeros((n + m, n + m))
        Qa[:n, :n] = self.Q
        Qa[:n, n:] = self.Q @ self.D.T
        Qa[n:, :n] = self.D @ self.Q
        Qa[n:, n:] = self.D @ self.Q @ self.D.T + self.R
        return F, Ba, Qa

    def predict(self, Y: np.ndarray, U: np.ndarray, t: int, K: int, L: int | None = None) -> dict:
        post = self.filter_window(Y, U, t, L)
        F, Ba, Qa = self._joint_matrices()
        x = np.r_[post['mean'], Y[t]]
        P = np.zeros((self.n_s + self.m, self.n_s + self.m))
        P[:self.n_s, :self.n_s] = post['cov']
        means, covs = [], []
        C = np.zeros((self.m, self.n_s + self.m)); C[:, self.n_s:] = np.eye(self.m)
        for k in range(K):
            u = float(U[t + k])
            x = F @ x + Ba[:, 0] * u
            P = F @ P @ F.T + Qa
            P = 0.5 * (P + P.T)
            means.append(C @ x)
            covs.append(C @ P @ C.T + 1e-8 * np.eye(self.m))
        return {'mean': np.array(means), 'cov': np.array(covs)}


def _obs_filter_em(Y, U, init: LinearGaussianModel, iters=25, tol=1e-5, gamma_ridge=1e-6):
    """Block-coordinate EM for the observation-filter model. Y,U are standardized."""
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(-1, 1)
    T, m = Y.shape
    A, B, Q = init.A.copy(), init.B.copy(), init.Q.copy()
    D, R = init.C.copy(), init.R.copy()
    Gamma = np.zeros((m, m))
    ll_hist = []
    for it in range(iters):
        # E-step on z_t = y_t - Gamma y_{t-1}, t=1..T-1. The input aligned with the transition
        # from state t to t+1 is u_t, so the smoother sees U[1:].
        Z = Y[1:] - (Gamma @ Y[:-1].T).T
        Uz = U[1:]
        xs, Ps, Js, ll = _kalman_smoother(Z, Uz, A, B, D, Q, R,
                                          np.zeros(A.shape[0]),
                                          solve_discrete_lyapunov(A, Q) + 1e-6 * np.eye(A.shape[0]))
        ll_hist.append(ll)
        N = len(xs) - 1
        if N < 3:
            break
        n = A.shape[0]
        Sxx = np.zeros((n, n)); Sxu = np.zeros((n, 1)); Suu = np.zeros((1, 1))
        Snext_x = np.zeros((n, n)); Snext_u = np.zeros((n, 1)); Snextnext = np.zeros((n, n))
        for t in range(N):
            Sxx += Ps[t] + np.outer(xs[t], xs[t])
            Sxu += np.outer(xs[t], Uz[t])
            Suu += np.outer(Uz[t], Uz[t])
            cross = Ps[t + 1] @ Js[t].T + np.outer(xs[t + 1], xs[t])
            Snext_x += cross
            Snext_u += np.outer(xs[t + 1], Uz[t])
            Snextnext += Ps[t + 1] + np.outer(xs[t + 1], xs[t + 1])
        DTD = np.block([[Sxx, Sxu], [Sxu.T, Suu]])
        DTX = np.vstack([Snext_x.T, Snext_u.T])
        coef = np.linalg.solve(DTD + 1e-8 * np.eye(n + 1), DTX)
        A = coef[:n].T; B = coef[n:].T
        Q = (Snextnext - A @ Snext_x - B @ Snext_u.T - Snext_x.T @ A.T + A @ Sxx @ A.T
             + A @ Sxu @ B.T + B @ Sxu.T @ A.T + B @ Suu @ B.T) / N
        Q = 0.5 * (Q + Q.T)
        ev, V = np.linalg.eigh(Q)
        Q = V @ np.diag(np.maximum(ev, 1e-7)) @ V.T
        # D, R from z_t = D s_t + e
        Szx = np.zeros((m, n)); Sxx_all = np.zeros((n, n)); Szz = np.zeros((m, m))
        for t in range(len(xs)):
            Szx += np.outer(Z[t], xs[t])
            Sxx_all += Ps[t] + np.outer(xs[t], xs[t])
            Szz += np.outer(Z[t], Z[t])
        D = Szx @ np.linalg.inv(Sxx_all + 1e-8 * np.eye(n))
        R = (Szz - D @ Szx.T - Szx @ D.T + D @ Sxx_all @ D.T) / len(xs)
        R = 0.5 * (R + R.T)
        ev, V = np.linalg.eigh(R)
        R = V @ np.diag(np.maximum(ev, 1e-7)) @ V.T
        # Gamma from y_t - D s_t = Gamma y_{t-1} + e
        resid = Y[1:] - (D @ xs.T).T
        Gamma = (resid.T @ Y[:-1]) @ np.linalg.inv(Y[:-1].T @ Y[:-1] + gamma_ridge * np.eye(m))
        if it > 2 and abs(ll_hist[-1] - ll_hist[-2]) < tol * max(1.0, abs(ll_hist[-1])):
            break
    ev = np.linalg.eigvals(A)
    if np.max(np.abs(ev)) >= 0.999:
        A = A * (0.995 / np.max(np.abs(ev)))
    return ObservationFilterModel(A, B, Q, D, Gamma, R, n_s=n, meta={'loglik': ll_hist, 'iters': len(ll_hist)})


def fit_observation_filter(Y, U, n_s: int, init: LinearGaussianModel | None = None, iters: int = 25) -> ObservationFilterModel:
    if init is None:
        init = subspace_identify(Y, U, n_s)
    return _obs_filter_em(Y, U, init, iters=iters)
