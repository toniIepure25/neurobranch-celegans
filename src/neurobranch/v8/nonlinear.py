"""N8-N10 nonlinear / heteroscedastic / switching systems with particle-based conditional oracles.

These are extensions beyond the exact bilinear core. Their oracles are particle approximations, not exact Gaussian
conditionals; every reported number must carry that qualification. The systems are used to test whether the model
ladder can even represent the qualitative mechanism, not to claim exact probabilistic validation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ['NonlinearSS', 'HeteroscedasticSS', 'SwitchingSS', 'make_extended']


def _stable(A, rho=0.85):
    ev = np.max(np.abs(np.linalg.eigvals(A)))
    return A * (rho / max(ev, 1e-12))


def _resample(z, s, w, rng):
    n = len(w)
    pos = (rng.random() + np.arange(n)) / n
    idx = np.searchsorted(np.cumsum(w), pos)
    idx = np.minimum(idx, n - 1)
    return z[idx], (None if s is None else s[idx])


class _ParticleBase:
    d: int
    m: int
    k: int
    R: np.ndarray

    def step(self, z, s, u, rng):
        raise NotImplementedError

    def obs_mean(self, z, s):
        raise NotImplementedError

    def obs_cov(self, z, s):
        return self.R

    def prior_pool(self, n, seed=0):
        if getattr(self, '_pool', None) is None or len(self._pool[0]) < n:
            rng = np.random.default_rng(seed + 991)
            m = max(n, 2000)
            z = np.zeros((m, self.d)); s = None
            for _ in range(300):
                z, s = self.step(z, s, np.zeros(self.k), rng)
            for _ in range(200):
                z, s = self.step(z, s, np.zeros(self.k), rng)
            self._pool = (z, s)
        z, s = self._pool
        return z[:n], (None if s is None else s[:n])

    def simulate(self, T, U, seed=0, burn_in=100):
        rng = np.random.default_rng(seed)
        U = np.asarray(U, float).reshape(T, self.k)
        z = np.zeros(self.d); s = None
        for _ in range(burn_in):
            z, s = self.step(z[None, :], s, np.zeros(self.k), rng)
            z = z[0]
        Y = np.empty((T, self.m))
        for t in range(T):
            ss = None if s is None else np.asarray(s).reshape(-1)
            m = self.obs_mean(z[None, :], ss)[0]
            Robs = self.obs_cov(z[None, :], ss)
            Robs = Robs if Robs.ndim == 2 else Robs[0]
            Lr = np.linalg.cholesky(Robs + 1e-12 * np.eye(self.m))
            Y[t] = m + Lr @ rng.standard_normal(self.m)
            z, s = self.step(z[None, :], s, U[t], rng)
            z = z[0]
        return Y

    def particle_predict(self, Y, U, t, K, L=8, n=3000, seed=0):
        rng = np.random.default_rng(seed)
        Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), self.k)
        zpool, spool = self.prior_pool(max(n, 2000), seed=seed)
        idx = rng.choice(len(zpool), n, replace=False)
        z = zpool[idx].copy(); s = None if spool is None else spool[idx].copy()
        t0 = t - L + 1
        for j in range(L):
            if j > 0:
                z, s = self.step(z, s, U[t0 + j - 1], rng)
            mu = self.obs_mean(z, s)
            R = self.obs_cov(z, s)
            if R.ndim == 2:
                R = np.broadcast_to(R, (len(z), self.m, self.m))
            err = Y[t0 + j][None, :] - mu
            logw = -0.5 * np.einsum('ni,ni->n', err, np.linalg.solve(R, err[:, :, None])[:, :, 0])
            logw -= 0.5 * np.linalg.slogdet(R)[1]
            logw -= logw.max()
            w = np.exp(logw); w /= w.sum()
            ess = 1.0 / np.sum(w ** 2)
            if ess < 0.5 * n:
                z, s = _resample(z, s, w, rng)
        means, covs = [], []
        for k in range(K):
            z, s = self.step(z, s, U[t + k], rng)
            mu = self.obs_mean(z, s)
            R = self.obs_cov(z, s)
            if R.ndim == 2:
                R = np.broadcast_to(R, (len(z), self.m, self.m))
            Lr = np.linalg.cholesky(R + 1e-12 * np.eye(self.m))
            ys = mu + np.einsum('nij,nj->ni', Lr, rng.standard_normal((len(z), self.m)))
            means.append(ys.mean(axis=0))
            covs.append(np.cov(ys.T))
        return {'mean': np.array(means), 'cov': np.array(covs)}


@dataclass
class NonlinearSS(_ParticleBase):
    name: str
    A: np.ndarray
    W: np.ndarray
    V: np.ndarray
    B: np.ndarray
    C: np.ndarray
    Q: np.ndarray
    R: np.ndarray

    @property
    def d(self): return self.A.shape[0]

    @property
    def m(self): return self.C.shape[0]

    @property
    def k(self): return self.B.shape[1]

    def step(self, z, s, u, rng):
        u = np.asarray(u, float).reshape(-1)
        mean = z @ self.A.T + np.tanh(z @ self.V.T) @ self.W.T + u @ self.B.T
        Lq = np.linalg.cholesky(self.Q + 1e-12 * np.eye(self.d))
        return mean + rng.standard_normal((len(z), self.d)) @ Lq.T, None

    def obs_mean(self, z, s):
        return z @ self.C.T


@dataclass
class HeteroscedasticSS(_ParticleBase):
    name: str
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    q0: np.ndarray
    q1: np.ndarray
    R: np.ndarray

    @property
    def d(self): return self.A.shape[0]

    @property
    def m(self): return self.C.shape[0]

    @property
    def k(self): return self.B.shape[1]

    def q_scale(self, z):
        return np.log1p(np.exp(np.clip(self.q0[None, :] + z * self.q1[None, :], -20, 20)))

    def step(self, z, s, u, rng):
        u = np.asarray(u, float).reshape(-1)
        mean = z @ self.A.T + u @ self.B.T
        scale = np.sqrt(self.q_scale(z))
        return mean + rng.standard_normal((len(z), self.d)) * scale, None

    def obs_mean(self, z, s):
        return z @ self.C.T


@dataclass
class SwitchingSS(_ParticleBase):
    name: str
    A: list
    B: list
    C: list
    Q: list
    R: list
    P: np.ndarray

    @property
    def d(self): return self.A[0].shape[0]

    @property
    def m(self): return self.C[0].shape[0]

    @property
    def k(self): return self.B[0].shape[1]

    def step(self, z, s, u, rng):
        if s is None:
            s = np.zeros(len(z), dtype=int)
        else:
            s = np.asarray(s).reshape(-1)
        u = np.asarray(u, float).reshape(-1)
        s_next = (rng.random(len(s)) < self.P[s, 1]).astype(int)
        mean = np.empty_like(z)
        for r in (0, 1):
            idx = s_next == r
            if idx.any():
                mean[idx] = z[idx] @ self.A[r].T + u @ self.B[r].T
        for r in (0, 1):
            idx = s_next == r
            if idx.any():
                Lq = np.linalg.cholesky(self.Q[r] + 1e-12 * np.eye(self.d))
                mean[idx] = mean[idx] + rng.standard_normal((idx.sum(), self.d)) @ Lq.T
        return mean, s_next

    def obs_mean(self, z, s):
        if s is None:
            s = np.zeros(len(z), dtype=int)
        else:
            s = np.asarray(s).reshape(-1)
        out = np.empty((len(z), self.m))
        for r in (0, 1):
            idx = s == r
            if idx.any():
                out[idx] = z[idx] @ self.C[r].T
        return out

    def obs_cov(self, z, s):
        if s is None:
            s = np.zeros(len(z), dtype=int)
        else:
            s = np.asarray(s).reshape(-1)
        out = np.empty((len(z), self.m, self.m))
        for r in (0, 1):
            out[s == r] = self.R[r]
        return out


def make_extended(fam: str, seed: int = 0):
    rng = np.random.default_rng(seed)
    if fam == 'N8':
        d, m, k = 5, 4, 1
        A = _stable(rng.standard_normal((d, d)) / np.sqrt(d), 0.82)
        W = 0.45 * rng.standard_normal((d, d)) / np.sqrt(d)
        V = 1.1 * rng.standard_normal((d, d)) / np.sqrt(d)
        B = 0.35 * rng.standard_normal((d, k)); C = rng.standard_normal((m, d)) / np.sqrt(d)
        Q = np.diag(rng.uniform(0.02, 0.05, d)); R = np.diag(rng.uniform(0.03, 0.06, m))
        return NonlinearSS('N8', A, W, V, B, C, Q, R)
    if fam == 'N9':
        d, m, k = 5, 4, 1
        A = _stable(rng.standard_normal((d, d)) / np.sqrt(d), 0.86)
        B = 0.35 * rng.standard_normal((d, k)); C = rng.standard_normal((m, d)) / np.sqrt(d)
        q0 = np.log(np.expm1(rng.uniform(0.02, 0.04, d))); q1 = 0.25 * rng.standard_normal(d)
        R = np.diag(rng.uniform(0.03, 0.06, m))
        return HeteroscedasticSS('N9', A, B, C, q0, q1, R)
    if fam == 'N10':
        d, m, k = 4, 3, 1
        A = [_stable(rng.standard_normal((d, d)) / np.sqrt(d), 0.88),
             _stable(rng.standard_normal((d, d)) / np.sqrt(d), 0.92)]
        B = [0.4 * rng.standard_normal((d, k)), 0.15 * rng.standard_normal((d, k))]
        C = [rng.standard_normal((m, d)) / np.sqrt(d) for _ in range(2)]
        Q = [np.diag(rng.uniform(0.02, 0.05, d)) for _ in range(2)]
        R = [np.diag(rng.uniform(0.03, 0.06, m)) for _ in range(2)]
        P = np.array([[0.96, 0.04], [0.05, 0.95]])
        return SwitchingSS('N10', A, B, C, Q, R, P)
    raise ValueError(fam)
