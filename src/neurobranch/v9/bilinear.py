"""Exact time-varying Kalman filtering and RTS smoothing for the controlled bilinear model.

z_{t+1} = (A + sum_j u_{tj} N_j) z_t + B u_t + w_t,  w_t ~ N(0,Q)
y_t     = C z_t + v_t,                              v_t ~ N(0,R)

For a predetermined control sequence the model is conditionally linear-Gaussian, so these recursions are exact. The
functions return the posterior moments needed by the errors-in-variables M-step, including the lag-one cross-covariance
Cov(z_t, z_{t+1} | Y).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

__all__ = ['BilinearModel', 'kalman_smoother_bilinear', 'expected_phi_phi', 'expected_znext_phi',
           'expected_residual_cov', 'max_spectral_radius']


def _sym(P):
    return 0.5 * (P + P.T)


@dataclass
class BilinearModel:
    A: np.ndarray
    B: np.ndarray
    N: list
    C: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    L: int = 8
    m0: np.ndarray | None = None
    P0: np.ndarray | None = None
    name: str = 'J'
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.A = np.asarray(self.A, float)
        self.B = np.asarray(self.B, float).reshape(self.A.shape[0], -1)
        self.N = [np.asarray(N, float) for N in self.N]
        self.C = np.asarray(self.C, float)
        self.Q = _sym(np.asarray(self.Q, float))
        self.R = _sym(np.asarray(self.R, float))
        if len(self.N) != self.B.shape[1]:
            raise ValueError('one N_j per input channel is required')
        if self.P0 is None:
            try:
                self.P0 = solve_discrete_lyapunov(self.A, self.Q)
            except Exception:
                self.P0 = np.eye(self.d)
        self.P0 = _sym(self.P0) + 1e-9 * np.eye(self.d)
        if self.m0 is None:
            self.m0 = np.zeros(self.d)

    @property
    def d(self): return self.A.shape[0]

    @property
    def m(self): return self.C.shape[0]

    @property
    def k(self): return self.B.shape[1]

    def F(self, u):
        u = np.asarray(u, float).reshape(-1)
        out = self.A.copy()
        for j in range(self.k):
            out = out + u[j] * self.N[j]
        return out

    def filter_all(self, Y, U):
        Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), self.k)
        T = len(Y)
        xf = np.zeros((T, self.d)); Pf = np.zeros((T, self.d, self.d))
        xp = np.zeros((T, self.d)); Pp = np.zeros((T, self.d, self.d))
        ll = 0.0
        x, P = self.m0.copy(), self.P0.copy()
        for t in range(T):
            xp[t] = x; Pp[t] = P
            S = self.C @ P @ self.C.T + self.R + 1e-10 * np.eye(self.m)
            e = Y[t] - self.C @ x
            sign, logdet = np.linalg.slogdet(S)
            ll += -0.5 * (self.m * np.log(2 * np.pi) + logdet + e @ np.linalg.solve(S, e))
            K = P @ self.C.T @ np.linalg.inv(S)
            x = x + K @ e
            IKC = np.eye(self.d) - K @ self.C
            P = _sym(IKC @ P @ IKC.T + K @ self.R @ K.T)  # Joseph form
            xf[t] = x; Pf[t] = P
            if t < T - 1:
                F = self.F(U[t])
                x = F @ x + self.B @ U[t]
                P = _sym(F @ P @ F.T + self.Q)
        return {'xf': xf, 'Pf': Pf, 'xp': xp, 'Pp': Pp, 'loglik': float(ll)}

    def smoother(self, Y, U):
        Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), self.k)
        f = self.filter_all(Y, U)
        xf, Pf, xp, Pp = f['xf'], f['Pf'], f['xp'], f['Pp']
        T, d = xf.shape
        xs = xf.copy(); Ps = Pf.copy()
        J = np.zeros((max(T - 1, 0), d, d))
        cross = np.zeros((max(T - 1, 0), d, d))
        for t in range(T - 2, -1, -1):
            F = self.F(U[t])
            Jt = Pf[t] @ F.T @ np.linalg.inv(Pp[t + 1] + 1e-10 * np.eye(d))
            J[t] = Jt
            xs[t] = xf[t] + Jt @ (xs[t + 1] - xp[t + 1])
            Ps[t] = _sym(Pf[t] + Jt @ (Ps[t + 1] - Pp[t + 1]) @ Jt.T)
            cross[t] = Jt @ Ps[t + 1]  # Cov(z_t, z_{t+1} | Y)
        return {'xf': xf, 'Pf': Pf, 'xp': xp, 'Pp': Pp, 'xs': xs, 'Ps': Ps, 'J': J,
                'cross': cross, 'loglik': f['loglik']}

    def filter_window(self, Y, U, t, L=None):
        L = self.L if L is None else L
        Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), self.k)
        t0 = t - L + 1
        x, P = self.m0.copy(), self.P0.copy()
        for j in range(L):
            if j > 0:
                F = self.F(U[t0 + j - 1])
                x = F @ x + self.B @ U[t0 + j - 1]
                P = _sym(F @ P @ F.T + self.Q)
            S = self.C @ P @ self.C.T + self.R + 1e-10 * np.eye(self.m)
            K = P @ self.C.T @ np.linalg.inv(S)
            x = x + K @ (Y[t0 + j] - self.C @ x)
            IKC = np.eye(self.d) - K @ self.C
            P = _sym(IKC @ P @ IKC.T + K @ self.R @ K.T)
        return {'mean': x, 'cov': P}

    def predict(self, Y, U, t, K, L=None):
        post = self.filter_window(Y, U, t, L)
        x, P = post['mean'].copy(), post['cov'].copy()
        means, covs = [], []
        for k in range(K):
            F = self.F(U[t + k])
            x = F @ x + self.B @ U[t + k]
            P = _sym(F @ P @ F.T + self.Q)
            means.append(self.C @ x)
            covs.append(self.C @ P @ self.C.T + self.R)
        return {'mean': np.array(means), 'cov': np.array(covs)}

    def nll(self, Y, U, t, K, L=None):
        out = self.predict(Y, U, t, K, L)
        vals = []
        for k in range(K):
            S = out['cov'][k] + 1e-10 * np.eye(self.m)
            e = Y[t + k + 1] - out['mean'][k]
            sign, logdet = np.linalg.slogdet(S)
            vals.append(0.5 * (self.m * np.log(2 * np.pi) + logdet + e @ np.linalg.solve(S, e)))
        return np.array(vals)


def _phi(z, u):
    """phi = [z; u; u_1 z; ...; u_k z] for a single time point."""
    z = np.asarray(z, float).reshape(-1); u = np.asarray(u, float).reshape(-1)
    return np.concatenate([z, u] + [u[j] * z for j in range(len(u))])


def expected_phi_phi(m, P, u):
    """E[phi phi^T] under z ~ N(m,P)."""
    d = len(m); u = np.asarray(u, float).reshape(-1); k = len(u)
    M = P + np.outer(m, m)
    dim = d + k + k * d
    E = np.zeros((dim, dim))
    E[:d, :d] = M
    E[:d, d:d + k] = np.outer(m, u)
    E[d:d + k, :d] = E[:d, d:d + k].T
    E[d:d + k, d:d + k] = np.outer(u, u)
    for j in range(k):
        aj = d + k + j * d; bj = aj + d
        E[:d, aj:bj] = u[j] * M
        E[aj:bj, :d] = u[j] * M
        E[d:d + k, aj:bj] = np.outer(u, u[j] * m)
        E[aj:bj, d:d + k] = E[d:d + k, aj:bj].T
        for l in range(k):
            al = d + k + l * d; bl = al + d
            E[aj:bj, al:bl] = u[j] * u[l] * M
    return E


def expected_znext_phi(m_next, m, P_cross, u):
    """E[z_{t+1} phi_t^T] where Cov(z_t,z_{t+1})=P_cross (d x d)."""
    d = len(m); u = np.asarray(u, float).reshape(-1); k = len(u)
    C_ = P_cross.T + np.outer(m_next, m)  # E[z_{t+1} z_t^T]
    out = np.zeros((d, d + k + k * d))
    out[:, :d] = C_
    out[:, d:d + k] = np.outer(m_next, u)
    for j in range(k):
        out[:, d + k + j * d:d + k + (j + 1) * d] = u[j] * C_
    return out


def expected_residual_cov(m_next, P_next, m, P, P_cross, u, W):
    """E[(z_{t+1}-W phi)(...)^T] for one transition."""
    Ezz = P_next + np.outer(m_next, m_next)
    Epp = expected_phi_phi(m, P, u)
    Enp = expected_znext_phi(m_next, m, P_cross, u)
    return Ezz - W @ Enp.T - Enp @ W.T + W @ Epp @ W.T


def max_spectral_radius(model, lim=2.5, n=11):
    vals = []
    for u in np.linspace(-lim, lim, n):
        uu = np.full(model.k, u)
        vals.append(float(np.max(np.abs(np.linalg.eigvals(model.F(uu))))))
    return max(vals)
