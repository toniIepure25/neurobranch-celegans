"""Common quadratic Lyapunov certificate search (nonconvex, sufficient only)."""

from __future__ import annotations

import itertools

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize


def vertices(k):
    return [np.array(u, float) for u in itertools.product([-1.0, 1.0], repeat=k)]


def _L_from_x(x, d):
    L = np.zeros((d, d)); idx = 0
    for i in range(d):
        for j in range(i + 1):
            L[i, j] = x[idx]; idx += 1
        L[i, i] = np.exp(x[idx - 1])
    return L


def _x_from_L(L):
    d = L.shape[0]; x = []
    for i in range(d):
        for j in range(i + 1):
            x.append(float(L[i, j]) if i != j else float(np.log(max(L[i, i], 1e-8))))
    return np.array(x)


def max_contraction(P, Fs):
    vals = []
    for F in Fs:
        ev = eigh(F.T @ P @ F, P, eigvals_only=True)
        vals.append(float(np.max(ev)))
    return float(np.sqrt(max(vals)))


def objective(x, Fs):
    L = _L_from_x(x, Fs[0].shape[0])
    P = L @ L.T
    g = max_contraction(P, Fs)
    cond = float(np.linalg.cond(P))
    return g + 1e-6 * max(0.0, np.log(cond) - np.log(1e6)) ** 2


def find_certificate(model, lim=1.0, target=0.98, restarts=6, seed=0):
    Fs = [model.F(u) for u in vertices(model.k)]
    d = Fs[0].shape[0]
    rng = np.random.default_rng(seed)
    inits = [np.eye(d)]
    # inverse covariance of the average vertex, a natural metric
    avg = sum(Fs) / len(Fs)
    try:
        inits.append(np.linalg.cholesky(np.linalg.inv(avg.T @ avg + 1e-3 * np.eye(d))))
    except np.linalg.LinAlgError:
        pass
    for _ in range(restarts):
        R = np.eye(d) + 0.3 * rng.normal(size=(d, d)); P = R @ R.T + 0.1 * np.eye(d)
        inits.append(np.linalg.cholesky(P))
    best = None
    for L0 in inits:
        x0 = _x_from_L(L0)
        res = minimize(objective, x0, args=(Fs,), method='Nelder-Mead',
                       options={'maxiter': 3000, 'xatol': 1e-9, 'fatol': 1e-12})
        L = _L_from_x(res.x, d)
        g = max_contraction(L @ L.T, Fs)
        if best is None or g < best[0]:
            best = (g, L, res)
    g, L, res = best
    P = L @ L.T
    P = P * (d / np.trace(P))
    # recompute with normalized P
    Ln = np.linalg.cholesky(P)
    g = max_contraction(P, Fs)
    residuals = []
    for F in Fs:
        M = F.T @ P @ F - g * g * P
        residuals.append(float(np.max(np.linalg.eigvalsh(0.5 * (M + M.T)))))
    return {'P': P, 'L': Ln, 'gamma': float(g), 'target': target,
            'vertices': [u.tolist() for u in vertices(model.k)],
            'residual_max': float(max(residuals)), 'condition': float(np.linalg.cond(P)),
            'trace': float(np.trace(P)), 'success': bool(g <= target and max(residuals) <= 1e-9),
            'method': 'Nelder-Mead nonconvex common-Lyapunov search; sufficient, not necessary',
            'optimizer_success': bool(res.success)}
