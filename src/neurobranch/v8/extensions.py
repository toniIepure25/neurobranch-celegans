"""M3-M7: structured, heteroscedastic, switching, residual-nonlinear and neural extensions.

These rungs are deliberately compact. They exist to test whether a specific missing ingredient changes the V8
conclusion, not to claim state-of-the-art estimators. The exact bilinear core remains M2; every extension is labelled
with its approximation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from neurobranch.v8.baseline import subspace_identify
from neurobranch.v8.models import BilinearLatent, fit_m2, smooth_bilinear

__all__ = ['fit_m3', 'HeteroscedasticLatent', 'fit_m4', 'SwitchingBilinear', 'fit_m5',
           'ResidualNonlinear', 'fit_m6', 'NeuralLatent', 'fit_m7']


# --------------------------------------------------------------------------- M3
def fit_m3(Y, U, r=6, q=1, base=None) -> BilinearLatent:
    """Fit M2, truncate each N_j to rank q, then refit A/B with the truncated N fixed."""
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), -1)
    m2 = fit_m2(Y, U, r=r, base=base)
    Ntr = []
    for Nj in m2.N:
        u, s, vt = np.linalg.svd(Nj, full_matrices=False)
        Ntr.append((u[:, :q] * s[:q]) @ vt[:q])
    X = np.stack([m2.meta['base_model'].filter_window(Y, U, t, 8)['mean'] for t in range(7, len(Y))])
    Ua = U[7:len(Y) - 1]
    target = X[1:].copy()
    for j in range(m2.k):
        target = target - Ua[:, [j]] * (X[:-1] @ Ntr[j].T)
    D = np.hstack([X[:-1], Ua])
    coef = np.linalg.solve(D.T @ D + 1e-4 * np.eye(D.shape[1]), D.T @ target)
    A = coef[:r].T; B = coef[r:r + m2.k].T
    Q = np.cov((target - D @ coef).T) + 1e-6 * np.eye(r)
    model = BilinearLatent(A, B, Ntr, m2.C, Q, m2.R, L=8)
    model.meta = {'fit': 'm3_low_rank', 'rank': q}
    return model


# --------------------------------------------------------------------------- M4
@dataclass
class HeteroscedasticLatent(BilinearLatent):
    q0: np.ndarray | None = None
    q1: np.ndarray | None = None
    name: str = 'M4-heteroscedastic'

    def Q_at(self, x):
        scale = np.exp(np.clip(self.q0 + self.q1 * x, -12, 6))
        return np.diag(scale)

    def filter_window(self, Y, U, t, L=None):
        L = self.L if L is None else L
        Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), self.k)
        t0 = t - L + 1
        x = self.m0.copy(); P = self.P0.copy()
        for j in range(L):
            if j > 0:
                F = self.F_at(U[t0 + j - 1])
                x = F @ x + self.B @ U[t0 + j - 1]
                P = F @ P @ F.T + self.Q_at(x)
                P = 0.5 * (P + P.T)
            S = self.C @ P @ self.C.T + self.R + 1e-12 * np.eye(self.m)
            K = P @ self.C.T @ np.linalg.inv(S)
            x = x + K @ (Y[t0 + j] - self.C @ x)
            P = (np.eye(self.d) - K @ self.C) @ P
            P = 0.5 * (P + P.T)
        return {'mean': x, 'cov': P}

    def predict(self, Y, U, t, K, L=None):
        post = self.filter_window(Y, U, t, L)
        x, P = post['mean'].copy(), post['cov'].copy()
        means, covs = [], []
        for k in range(K):
            u = U[t + k]
            F = self.F_at(u)
            x = F @ x + self.B @ u
            P = F @ P @ F.T + self.Q_at(x)
            P = 0.5 * (P + P.T)
            means.append(self.C @ x)
            covs.append(self.C @ P @ self.C.T + self.R)
        return {'mean': np.array(means), 'cov': np.array(covs)}


def fit_m4(Y, U, r=6, base=None) -> HeteroscedasticLatent:
    m2 = fit_m2(Y, U, r=r, base=base)
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), -1)
    X = np.stack([m2.meta['base_model'].filter_window(Y, U, t, 8)['mean'] for t in range(7, len(Y))])
    Ua = U[7:len(Y) - 1]
    pred = X[1:] - X[:-1] @ m2.A.T - Ua @ m2.B.T
    for j in range(m2.k):
        pred = pred - Ua[:, [j]] * (X[:-1] @ m2.N[j].T)
    F = np.hstack([np.ones((len(X) - 1, 1)), X[:-1], Ua])
    coef = np.linalg.solve(F.T @ F + 1e-3 * np.eye(F.shape[1]), F.T @ np.log(pred ** 2 + 1e-6))
    q0 = coef[0]; q1 = coef[1:1 + r].T
    model = HeteroscedasticLatent(m2.A, m2.B, m2.N, m2.C, m2.Q, m2.R, L=8, q0=q0, q1=q1)
    model.meta = {'fit': 'm4_heteroscedastic', 'q0': q0.tolist(), 'q1': q1.tolist()}
    return model


# --------------------------------------------------------------------------- M5
def _window_loglik(model, Y, U, t, L=8):
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), model.k)
    t0 = t - L + 1
    x = model.m0.copy(); P = model.P0.copy(); ll = 0.0
    for j in range(L):
        if j > 0:
            F = model.F_at(U[t0 + j - 1])
            x = F @ x + model.B @ U[t0 + j - 1]
            P = F @ P @ F.T + model.Q
            P = 0.5 * (P + P.T)
        S = model.C @ P @ model.C.T + model.R + 1e-12 * np.eye(model.m)
        e = Y[t0 + j] - model.C @ x
        ll += -0.5 * (e @ np.linalg.solve(S, e) + np.linalg.slogdet(S)[1])
        K = P @ model.C.T @ np.linalg.inv(S)
        x = x + K @ e
        P = (np.eye(model.d) - K @ model.C) @ P
        P = 0.5 * (P + P.T)
    return float(ll)


@dataclass
class SwitchingBilinear:
    models: list
    P: np.ndarray
    pi: np.ndarray
    L: int = 8
    name: str = 'M5-switching'
    meta: dict = field(default_factory=dict)

    @property
    def m(self): return self.models[0].m

    def predict(self, Y, U, t, K, L=8):
        lls = np.array([_window_loglik(m, Y, U, t, L) for m in self.models])
        logw = np.log(np.maximum(self.pi, 1e-12)) + lls
        logw -= logw.max()
        w = np.exp(logw); w /= w.sum()
        preds = [m.predict(Y, U, t, K, L) for m in self.models]
        mean = sum(wi * p['mean'] for wi, p in zip(w, preds))
        cov = np.zeros_like(preds[0]['cov'])
        for wi, p in zip(w, preds):
            d = p['mean'] - mean
            cov += wi * (p['cov'] + np.einsum('ki,kj->kij', d, d))
        return {'mean': mean, 'cov': cov, 'regime_weights': w}


def fit_m5(Y, U, r=6, base=None, iters=3, seed=0) -> SwitchingBilinear:
    base = base or subspace_identify(Y, U, r)
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), -1)
    X = np.stack([base.filter_window(Y, U, t, 8)['mean'] for t in range(7, len(Y))])
    Ua = U[7:len(Y) - 1]; Xn = X[1:]
    from sklearn.cluster import KMeans
    labels = KMeans(n_clusters=2, n_init=5, random_state=seed).fit_predict(X[:-1])
    models = []
    for _ in range(iters):
        models = []
        for rr in (0, 1):
            idx = labels == rr
            if idx.sum() < r + 2:
                models.append(fit_m2(Y, U, r=r, base=base))
                continue
            D = np.hstack([X[:-1][idx], Ua[idx]] + [Ua[idx][:, [j]] * X[:-1][idx] for j in range(U.shape[1])])
            coef = np.linalg.solve(D.T @ D + 1e-4 * np.eye(D.shape[1]), D.T @ Xn[idx])
            A = coef[:r].T; B = coef[r:r + U.shape[1]].T
            N = [coef[r + U.shape[1] + j * r:r + U.shape[1] + (j + 1) * r].T for j in range(U.shape[1])]
            Q = np.cov((Xn[idx] - D @ coef).T) + 1e-6 * np.eye(r)
            models.append(BilinearLatent(A, B, N, base.C, Q, base.R, L=8))
        # reassign by one-step likelihood under the regime's Q
        logp = np.empty((len(X) - 1, 2))
        for rr, m in enumerate(models):
            e = Xn - (X[:-1] @ m.A.T + Ua @ m.B.T)
            for j in range(m.k):
                e = e - Ua[:, [j]] * (X[:-1] @ m.N[j].T)
            logp[:, rr] = -0.5 * np.einsum('ni,ni->n', e, np.linalg.solve(m.Q, e[:, :, None])[:, :, 0])
        labels = logp.argmax(1)
    # transition matrix with Laplace smoothing
    P = np.full((2, 2), 0.5)
    for a, b in zip(labels[:-1], labels[1:]):
        P[a, b] += 1
    P /= P.sum(1, keepdims=True)
    pi = np.bincount(labels, minlength=2).astype(float); pi /= pi.sum()
    model = SwitchingBilinear(models, P, pi)
    model.meta = {'fit': 'm5_hard_assignment', 'iters': iters}
    return model


# --------------------------------------------------------------------------- M6
@dataclass
class ResidualNonlinear:
    base: BilinearLatent
    coef: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    L: int = 8
    name: str = 'M6-residual-nonlinear'
    meta: dict = field(default_factory=dict)

    @property
    def m(self): return self.base.m

    def _feat(self, x, u):
        x = np.asarray(x, float); u = np.asarray(u, float).reshape(-1)
        parts = [np.ones(1), x, u]
        parts.append(np.array([x[i] * x[j] for i in range(len(x)) for j in range(i, len(x))]))
        parts.append(np.kron(u, x))
        return np.concatenate(parts)

    def predict(self, Y, U, t, K, L=8):
        post = self.base.filter_window(Y, U, t, L)
        x = post['mean'].copy()
        means, covs = [], []
        for k in range(K):
            u = U[t + k]
            F = self.base.F_at(u)
            x = F @ x + self.base.B @ u
            z = (self._feat(x, u) - self.mu) / self.sd
            x = x + z @ self.coef
            means.append(self.base.C @ x)
            covs.append(self.base.C @ (post['cov'] + 0.25 * self.base.Q) @ self.base.C.T + self.base.R)
        return {'mean': np.array(means), 'cov': np.array(covs)}


def fit_m6(Y, U, r=6, base=None) -> ResidualNonlinear:
    base = base or subspace_identify(Y, U, r)
    m2 = fit_m2(Y, U, r=r, base=base)
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), -1)
    X = np.stack([base.filter_window(Y, U, t, 8)['mean'] for t in range(7, len(Y))])
    Ua = U[7:len(Y) - 1]
    lin = X[:-1] @ m2.A.T + Ua @ m2.B.T
    for j in range(m2.k):
        lin = lin + Ua[:, [j]] * (X[:-1] @ m2.N[j].T)
    target = X[1:] - lin
    F = np.stack([ResidualNonlinear(m2, np.zeros(1), np.zeros(1), np.ones(1))._feat(X[i], Ua[i])
                  for i in range(len(X) - 1)])
    mu = F.mean(0); sd = F.std(0); sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    coef = np.linalg.solve(Z.T @ Z + 1e-3 * np.eye(Z.shape[1]), Z.T @ target)
    model = ResidualNonlinear(m2, coef, mu, sd)
    model.meta = {'fit': 'm6_polynomial_residual'}
    return model


# --------------------------------------------------------------------------- M7
@dataclass
class NeuralLatent:
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    L: int = 8
    n_particles: int = 300
    name: str = 'M7-neural-latent'
    meta: dict = field(default_factory=dict)

    @property
    def d(self): return self.A.shape[0]

    @property
    def m(self): return self.C.shape[0]

    @property
    def k(self): return self.B.shape[1]

    def _mlp(self, x, u):
        x = np.asarray(x, float); u = np.asarray(u, float).reshape(-1)
        if x.ndim == 2:
            u = np.broadcast_to(u, (len(x), len(u)))
        inp = np.hstack([x, u])
        return np.tanh(inp @ self.W1.T + self.b1) @ self.W2.T

    def _step(self, x, u):
        return x @ self.A.T + u @ self.B.T + self._mlp(x, u)

    def predict(self, Y, U, t, K, L=8, seed=0):
        # linear approximate posterior from the same A/B/C/Q/R (no MLP in the filter)
        m2 = BilinearLatent(self.A, self.B, [np.zeros_like(self.A) for _ in range(self.k)],
                            self.C, self.Q, self.R, L=L)
        post = m2.filter_window(Y, U, t, L)
        rng = np.random.default_rng(seed)
        Lp = np.linalg.cholesky(post['cov'] + 1e-12 * np.eye(self.d))
        Lq = np.linalg.cholesky(self.Q + 1e-12 * np.eye(self.d))
        X = post['mean'] + rng.standard_normal((self.n_particles, self.d)) @ Lp.T
        means, covs = [], []
        for k in range(K):
            u = U[t + k]
            X = X @ self.A.T + u @ self.B.T + self._mlp(X, u)
            X = X + rng.standard_normal((self.n_particles, self.d)) @ Lq.T
            ys = X @ self.C.T + rng.standard_normal((self.n_particles, self.m)) @ np.linalg.cholesky(self.R + 1e-12 * np.eye(self.m)).T
            means.append(ys.mean(0)); covs.append(np.cov(ys.T))
        return {'mean': np.array(means), 'cov': np.array(covs)}


def fit_m7(Y, U, r=6, base=None, hidden=16, epochs=200, seed=0) -> NeuralLatent:
    base = base or subspace_identify(Y, U, r)
    m2 = fit_m2(Y, U, r=r, base=base)
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), -1)
    X = np.stack([base.filter_window(Y, U, t, 8)['mean'] for t in range(7, len(Y))])
    Ua = U[7:len(Y) - 1]
    lin = X[:-1] @ m2.A.T + Ua @ m2.B.T
    target = X[1:] - lin
    rng = np.random.default_rng(seed)
    W1 = rng.standard_normal((hidden, r + m2.k)) / np.sqrt(r + m2.k)
    b1 = np.zeros(hidden); W2 = rng.standard_normal((r, hidden)) / np.sqrt(hidden)
    lr = 0.02
    for _ in range(epochs):
        inp = np.hstack([X[:-1], Ua])
        h = np.tanh(inp @ W1.T + b1)
        pred = h @ W2.T
        err = pred - target
        gW2 = err.T @ h / len(inp) + 1e-4 * W2
        gh = (err @ W2) * (1 - h ** 2)
        gW1 = gh.T @ inp / len(inp) + 1e-4 * W1
        gb1 = gh.mean(0)
        W2 -= lr * gW2; W1 -= lr * gW1; b1 -= lr * gb1
    model = NeuralLatent(m2.A, m2.B, m2.C, m2.Q, m2.R, W1, b1, W2)
    model.meta = {'fit': 'm7_mlp_residual', 'hidden': hidden, 'epochs': epochs}
    return model
