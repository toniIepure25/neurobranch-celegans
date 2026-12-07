"""V8 synthetic controlled bilinear systems N1-N7 with exact conditional oracles.

    z_{t+1} = (A + sum_j u_{t,j} N_j) z_t + B u_t + w_t,   w_t ~ N(0, Q)
    y_t     = C z_t + v_t,                                  v_t ~ N(0, R)

For a predetermined input sequence the conditional law is exactly Gaussian: the transition is affine with a
time-varying matrix, so the Kalman recursion is exact. For a feedback policy the future inputs are not predetermined;
this module only exposes the predetermined-input oracle. Policy rollouts are handled separately.

Families N1-N7 are the primary V8 benchmark. N8-N10 (nonlinear autonomous dynamics, state-dependent innovation
covariance, switching) are registered but not implemented unless an earlier result requires them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ['BilinearControlled', 'FAMILIES', 'make_n', 'N_DIMS']


def _rand_orth(rng, n):
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return q


def _stable(A, rho):
    ev = np.max(np.abs(np.linalg.eigvals(A)))
    return A * (rho / max(ev, 1e-12))


@dataclass
class BilinearControlled:
    name: str
    A: np.ndarray
    B: np.ndarray                 # d x k
    N: list[np.ndarray]           # k matrices, d x d
    C: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    input_limit: float = 2.5
    note: str = ''
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def d(self):
        return self.A.shape[0]

    @property
    def m(self):
        return self.C.shape[0]

    @property
    def k(self):
        return self.B.shape[1]

    def F_at(self, u) -> np.ndarray:
        u = np.asarray(u, float).reshape(-1)
        F = self.A.copy()
        for j, Nj in enumerate(self.N):
            F = F + u[j] * Nj
        return F

    def check(self, n_grid: int = 7) -> dict:
        worst = 0.0
        # corners plus random points in the admissible box; a bilinear system's worst case is not always a corner
        rng = np.random.default_rng(0)
        points = [np.zeros(self.k)]
        for _ in range(n_grid):
            points.append(rng.uniform(-self.input_limit, self.input_limit, self.k))
        for bits in range(2 ** self.k):
            points.append(np.array([self.input_limit if (bits >> j) & 1 else -self.input_limit
                                    for j in range(self.k)]))
        for u in points:
            worst = max(worst, float(np.max(np.abs(np.linalg.eigvals(self.F_at(u))))))
        if worst >= 1.0:
            raise ValueError(f'{self.name}: unstable for a permitted input (max spectral radius {worst:.4f})')
        return {'max_spectral_radius': worst, 'input_limit': self.input_limit, 'd': self.d, 'm': self.m, 'k': self.k}

    def stationary(self) -> np.ndarray:
        if 'S' not in self._cache:
            S = np.eye(self.d)
            for _ in range(30000):
                Sn = self.A @ S @ self.A.T + self.Q
                if np.max(np.abs(Sn - S)) < 1e-13:
                    S = Sn
                    break
                S = Sn
            self._cache['S'] = 0.5 * (S + S.T)
        return self._cache['S']

    def simulate(self, T: int, U: np.ndarray | None = None, seed: int = 0, burn_in: int = 100,
                 z0: np.ndarray | None = None, return_states: bool = False):
        rng = np.random.default_rng(seed)
        UU = np.zeros((T, self.k)) if U is None else np.asarray(U, float).reshape(T, self.k)
        Lq = np.linalg.cholesky(self.Q + 1e-12 * np.eye(self.d))
        Lr = np.linalg.cholesky(self.R + 1e-12 * np.eye(self.m))
        z = rng.standard_normal(self.d) if z0 is None else np.asarray(z0, float).copy()
        for _ in range(burn_in):
            z = self.A @ z + Lq @ rng.standard_normal(self.d)
        Y = np.empty((T, self.m)); Z = np.empty((T, self.d))
        for t in range(T):
            Z[t] = z
            Y[t] = self.C @ z + Lr @ rng.standard_normal(self.m)
            z = self.F_at(UU[t]) @ z + self.B @ UU[t] + Lq @ rng.standard_normal(self.d)
        return (Y, Z) if return_states else Y

    # ---------------------------------------------------------------- exact oracle
    def filter_window(self, Y: np.ndarray, U: np.ndarray, t: int, L: int = 8) -> dict:
        """Causal posterior p(z_t | y_{t-L+1:t}, u_{t-L+1:t-1}) with a stationary passive prior."""
        Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), self.k)
        t0 = t - L + 1
        x = np.zeros(self.d)
        P = self.stationary()
        for j in range(L):
            if j > 0:
                x = self.F_at(U[t0 + j - 1]) @ x + self.B @ U[t0 + j - 1]
                P = self.F_at(U[t0 + j - 1]) @ P @ self.F_at(U[t0 + j - 1]).T + self.Q
                P = 0.5 * (P + P.T)
            S = self.C @ P @ self.C.T + self.R + 1e-12 * np.eye(self.m)
            K = P @ self.C.T @ np.linalg.inv(S)
            x = x + K @ (Y[t0 + j] - self.C @ x)
            P = (np.eye(self.d) - K @ self.C) @ P
            P = 0.5 * (P + P.T)
        return {'mean': x, 'cov': P}

    def predict(self, Y: np.ndarray, U: np.ndarray, t: int, K: int, L: int = 8) -> dict:
        """Exact predictive law for predetermined future inputs U[t:t+K]."""
        post = self.filter_window(Y, U, t, L)
        x, P = post['mean'].copy(), post['cov'].copy()
        means, covs = [], []
        for k in range(K):
            u = U[t + k]
            F = self.F_at(u)
            x = F @ x + self.B @ u
            P = F @ P @ F.T + self.Q
            P = 0.5 * (P + P.T)
            means.append(self.C @ x)
            covs.append(self.C @ P @ self.C.T + self.R)
        return {'mean': np.array(means), 'cov': np.array(covs)}

    def conditional_mc(self, Y, U, t, K, L=8, n=20000, seed=0) -> dict:
        """Independent check: sample the posterior, propagate future noise, compare mean/cov."""
        post = self.filter_window(Y, U, t, L)
        rng = np.random.default_rng(seed)
        Lp = np.linalg.cholesky(post['cov'] + 1e-12 * np.eye(self.d))
        Lq = np.linalg.cholesky(self.Q + 1e-12 * np.eye(self.d))
        Lr = np.linalg.cholesky(self.R + 1e-12 * np.eye(self.m))
        z = post['mean'] + rng.standard_normal((n, self.d)) @ Lp.T
        samples = np.empty((n, K, self.m))
        for k in range(K):
            u = U[t + k]
            z = z @ self.F_at(u).T + (self.B @ u)[None, :] + rng.standard_normal((n, self.d)) @ Lq.T
            samples[:, k, :] = z @ self.C.T + rng.standard_normal((n, self.m)) @ Lr.T
        return {'mean': samples.mean(axis=0), 'cov': np.array([np.cov(samples[:, k, :].T) for k in range(K)]),
                'samples': samples}


N_DIMS = {
    'N1': (5, 4, 1), 'N2': (4, 4, 1), 'N3': (5, 3, 1), 'N4': (5, 5, 1),
    'N5': (6, 3, 1), 'N6': (8, 4, 1), 'N7': (6, 4, 1),
}
FAMILIES = tuple(N_DIMS)


def _base_params(fam: str, seed: int):
    d, m, k = N_DIMS[fam]
    rng = np.random.default_rng(seed)
    A = _stable(rng.standard_normal((d, d)) / np.sqrt(d), 0.90)
    B = rng.standard_normal((d, k)) * 0.35
    Q = np.diag(rng.uniform(0.03, 0.08, d))
    R = np.diag(rng.uniform(0.04, 0.08, m))
    C = rng.standard_normal((m, d)) / np.sqrt(d)
    N = [np.zeros((d, d)) for _ in range(k)]
    note = ''
    if fam == 'N1':
        note = 'linear additive control; N_j = 0'
    elif fam == 'N2':
        A = _stable(rng.standard_normal((d, d)) / np.sqrt(d), 0.82)
        Q = np.diag(rng.uniform(0.008, 0.02, d)); R = np.diag(rng.uniform(0.01, 0.02, m))
        C = np.eye(d)[:m]
        N[0] = 0.55 * _rand_orth(rng, d)
        note = 'bilinear, fully observed state, strong state-dependent transition, low noise'
    elif fam == 'N3':
        A = _stable(rng.standard_normal((d, d)) / np.sqrt(d), 0.82)
        Q = np.diag(rng.uniform(0.008, 0.02, d)); R = np.diag(rng.uniform(0.01, 0.02, m))
        N[0] = 0.60 * _rand_orth(rng, d)
        note = 'bilinear, partially observed state, strong state-dependent transition, low noise'
    elif fam == 'N4':
        # last coordinate g is an observed effect modifier: passive-persistent, no direct input, couples to x through N
        A[-1, :] = 0.0; A[-1, -1] = 0.985
        A[:-1, -1] = 0.0
        C = np.eye(d)[:m]
        N[0] = np.zeros((d, d)); N[0][:-1, -1] = rng.uniform(0.45, 0.7, d - 1)
        note = 'observable intervention-effect modifier g; observed, passive-irrelevant'
    elif fam == 'N5':
        # g hidden: C sees only the first m coordinates
        A[-1, :] = 0.0; A[-1, -1] = 0.985
        A[:-1, -1] = 0.0
        C = rng.standard_normal((m, d)) / np.sqrt(d)
        C[:, -1] = 0.0
        N[0] = np.zeros((d, d)); N[0][:-1, -1] = rng.uniform(0.5, 0.8, d - 1)
        note = 'hidden intervention-effect modifier g; affects response, not directly observed'
    elif fam == 'N6':
        # 5 dynamical + 3 observation-filter coordinates; bilinear control acts on the dynamical block
        dz, dc = 5, 3
        Az = _stable(rng.standard_normal((dz, dz)) / np.sqrt(dz), 0.90)
        D = rng.standard_normal((dc, dz)) * 0.6
        Ac = np.diag(rng.uniform(0.75, 0.9, dc))
        A = np.zeros((d, d)); A[:dz, :dz] = Az; A[dz:, :dz] = D; A[dz:, dz:] = Ac
        C = np.zeros((m, d)); C[:, dz:] = np.eye(m, dc)
        Q = np.diag(np.r_[rng.uniform(0.03, 0.07, dz), 1e-4 * np.ones(dc)])
        B = np.zeros((d, k)); B[:dz] = rng.standard_normal((dz, k)) * 0.35
        N = [np.zeros((d, d)) for _ in range(k)]
        N[0][:dz, :dz] = 0.40 * _rand_orth(rng, dz)
        note = 'bilinear dynamics with a 3-state observation filter; exact oracle uses the augmented state'
    elif fam == 'N7':
        Q = np.diag(rng.uniform(0.008, 0.02, d)); R = np.diag(rng.uniform(0.01, 0.02, m))
        u0 = rng.standard_normal(d); v0 = rng.standard_normal(d)
        u0 /= np.linalg.norm(u0); v0 /= np.linalg.norm(v0)
        N[0] = 0.90 * np.outer(u0, v0)
        note = 'rank-1 state-dependent mechanism N = 0.90 u v^T'
    # structured edits can make the autonomous block unstable for some seeds; rescale only when needed
    if np.max(np.abs(np.linalg.eigvals(A))) >= 0.99:
        A = _stable(A, 0.90)
    return d, m, k, A, B, N, C, Q, R, note


def make_n(fam: str, seed: int, split: str = 'dev') -> BilinearControlled:
    if fam not in N_DIMS:
        raise ValueError(f'unknown family {fam}')
    off = 0 if split == 'dev' else 5000
    d, m, k, A, B, N, C, Q, R, note = _base_params(fam, seed + off)
    system = BilinearControlled(f'{fam}-{split}-{seed}', A, B, N, C, Q, R, note=note)
    # enforce the admissible-input stability bound by scaling only the state-dependent part
    for _ in range(30):
        try:
            chk = system.check()
            break
        except ValueError:
            system.N = [n * 0.5 for n in system.N]
    else:
        raise ValueError(f'{fam}: could not stabilise the state-dependent part')
    if chk['max_spectral_radius'] >= 0.98:
        for _ in range(10):
            system.N = [n * (0.95 / chk['max_spectral_radius']) for n in system.N]
            chk = system.check()
            if chk['max_spectral_radius'] < 0.98:
                break
    system._cache['check'] = chk
    return system
