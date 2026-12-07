"""Posterior-moment EM / ECM for the controlled bilinear model.

The E-step is the exact time-varying Kalman smoother in `bilinear.py`. The M-step uses posterior sufficient statistics:

    W = (sum_t E[z_{t+1} phi_t^T]) (sum_t E[phi_t phi_t^T])^{-1}
    Q = (1/N) sum_t E[(z_{t+1}-W phi_t)(...)^T]

with the full cross terms retained. Observation parameters are held at the B4 gauge anchor by default so that the
latent coordinate does not drift during transition-only refinement; `update_observation=True` enables the exact C/R
M-step. Covariance constraints are explicit and may break unpenalized monotonicity, which is why the objective is
tracked and reported.
"""

from __future__ import annotations

import numpy as np

from neurobranch.v9.bilinear import (BilinearModel, expected_phi_phi, expected_residual_cov,
                                      expected_znext_phi)

__all__ = ['pack_W', 'unpack_W', 'regularize_Q', 'em_step', 'fit_joint_em', 'fit_eiv_moment',
           'fit_mean_regression']


def pack_W(A, B, N):
    return np.hstack([np.asarray(A, float), np.asarray(B, float).reshape(A.shape[0], -1)]
                     + [np.asarray(n, float) for n in N])


def unpack_W(W, d, k):
    W = np.asarray(W, float)
    A = W[:, :d]
    B = W[:, d:d + k]
    N = [W[:, d + k + j * d:d + k + (j + 1) * d] for j in range(k)]
    return A, B, N


def regularize_Q(Q, kind='full', rank=1, shrink=0.2, floor=1e-7):
    Q = 0.5 * (np.asarray(Q, float) + np.asarray(Q, float).T)
    d = Q.shape[0]
    if kind == 'diag':
        Q = np.diag(np.maximum(np.diag(Q), floor))
    elif kind == 'shrink':
        Q = (1 - shrink) * Q + shrink * np.diag(np.maximum(np.diag(Q), floor))
    elif kind == 'lowrank':
        ev, V = np.linalg.eigh(Q)
        order = np.argsort(ev)[::-1]
        keep = max(1, min(rank, d))
        tail = max(float(np.mean(ev[order[keep:]])), floor) if keep < d else floor
        ev2 = np.full(d, tail)
        ev2[order[:keep]] = np.maximum(ev[order[:keep]], floor)
        Q = V @ np.diag(ev2) @ V.T
    elif kind == 'floor':
        ev, V = np.linalg.eigh(Q)
        Q = V @ np.diag(np.maximum(ev, floor)) @ V.T
    elif kind != 'full':
        raise ValueError(kind)
    return 0.5 * (Q + Q.T)


def _observation_moments(Y, xs, Ps):
    T, m = Y.shape
    Syx = np.zeros((m, xs.shape[1])); Syy = np.zeros((m, m)); Sxx = np.zeros((xs.shape[1], xs.shape[1]))
    for t in range(T):
        Sxx += Ps[t] + np.outer(xs[t], xs[t])
        Syx += np.outer(Y[t], xs[t])
        Syy += np.outer(Y[t], Y[t])
    return Syx, Syy, Sxx


def em_step(model: BilinearModel, Y, U, q_kind='full', q_rank=1, q_shrink=0.2,
            update_observation=False, n_ridge=0.0):
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), model.k)
    s = model.smoother(Y, U)
    d, k = model.d, model.k
    Epp = np.zeros((d + k + k * d, d + k + k * d))
    Enp = np.zeros((d, d + k + k * d))
    for t in range(len(Y) - 1):
        m, P = s['xs'][t], s['Ps'][t]
        mn = s['xs'][t + 1]
        Epp += expected_phi_phi(m, P, U[t])
        Enp += expected_znext_phi(mn, m, s['cross'][t], U[t])
    Epp += 1e-8 * np.eye(Epp.shape[0])
    W = Enp @ np.linalg.inv(Epp)
    if n_ridge:
        # ridge penalty on N blocks only, expressed as a modified normal equation is not exact here; apply a
        # post-update shrinkage and record it as a fixed-point step, not as exact EM.
        Nscale = 1.0 / (1.0 + n_ridge)
        for j in range(k):
            W[:, d + k + j * d:d + k + (j + 1) * d] *= Nscale
    A, B, N = unpack_W(W, d, k)
    Q = np.zeros((d, d))
    for t in range(len(Y) - 1):
        Q += expected_residual_cov(s['xs'][t + 1], s['Ps'][t + 1], s['xs'][t], s['Ps'][t],
                                   s['cross'][t], U[t], W)
    Q = regularize_Q(Q / max(len(Y) - 1, 1), q_kind, rank=q_rank, shrink=q_shrink)
    C, R = model.C, model.R
    if update_observation:
        Syx, Syy, Sxx = _observation_moments(Y, s['xs'], s['Ps'])
        C = Syx @ np.linalg.inv(Sxx + 1e-8 * np.eye(d))
        R = (Syy - C @ Syx.T - Syx @ C.T + C @ Sxx @ C.T) / len(Y)
        R = 0.5 * (R + R.T)
        ev, V = np.linalg.eigh(R)
        R = V @ np.diag(np.maximum(ev, 1e-7)) @ V.T
    new = BilinearModel(A, B, N, C, Q, R, L=model.L, m0=s['xs'][0].copy(), P0=s['Ps'][0].copy())
    return new, s['loglik']


def fit_joint_em(init: BilinearModel, Y, U, iters=25, tol=1e-5, q_kind='full', q_rank=1,
                 q_shrink=0.2, update_observation=False, n_ridge=0.0):
    model = init
    hist = []
    for it in range(iters):
        new, ll = em_step(model, Y, U, q_kind=q_kind, q_rank=q_rank, q_shrink=q_shrink,
                          update_observation=update_observation, n_ridge=n_ridge)
        hist.append({'iter': it, 'loglik_before': ll, 'q_cond': float(np.linalg.cond(new.Q)),
                     'q_min': float(np.min(np.linalg.eigvalsh(new.Q)))})
        model = new
        if it >= 2 and abs(hist[-1]['loglik_before'] - hist[-2]['loglik_before']) < tol * max(1.0, abs(hist[-1]['loglik_before'])):
            break
    # final observed-data likelihood
    final = model.filter_all(Y, U)['loglik']
    model.meta = {'loglik_history': [h['loglik_before'] for h in hist],
                  'final_loglik': float(final), 'iters': len(hist), 'q_kind': q_kind}
    return model


def _as_v9(base):
    return BilinearModel(base.A, base.B, [np.zeros_like(base.A)], base.C, base.Q, base.R,
                         L=getattr(base, 'L', 8), m0=base.m0, P0=base.P0)


def fit_mean_regression(base, Y, U, ridge=1e-4):
    """J3: replace every latent variable by its smoothed posterior mean."""
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), -1)
    s = _as_v9(base).smoother(Y, U)
    X = s['xs']; Ua = U[:-1]
    D = [X[:-1], Ua] + [Ua[:, [j]] * X[:-1] for j in range(U.shape[1])]
    D = np.hstack(D)
    coef = np.linalg.solve(D.T @ D + ridge * np.eye(D.shape[1]), D.T @ X[1:])
    A = coef[:base.d].T; B = coef[base.d:base.d + U.shape[1]].T
    N = [coef[base.d + U.shape[1] + j * base.d:base.d + U.shape[1] + (j + 1) * base.d].T
         for j in range(U.shape[1])]
    Q = np.cov((X[1:] - D @ coef).T) + 1e-6 * np.eye(base.d)
    return BilinearModel(A, B, N, base.C, Q, base.R, L=base.L)


def fit_eiv_moment(base, Y, U, q_kind='full', q_rank=1, q_shrink=0.2):
    """J4: one posterior-moment-corrected transition update, observation anchored at B4."""
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), -1)
    s = _as_v9(base).smoother(Y, U)
    d, k = base.A.shape[0], U.shape[1]
    Epp = np.zeros((d + k + k * d, d + k + k * d)); Enp = np.zeros((d, d + k + k * d))
    for t in range(len(Y) - 1):
        Epp += expected_phi_phi(s['xs'][t], s['Ps'][t], U[t])
        Enp += expected_znext_phi(s['xs'][t + 1], s['xs'][t], s['cross'][t], U[t])
    W = Enp @ np.linalg.inv(Epp + 1e-8 * np.eye(Epp.shape[0]))
    A, B, N = unpack_W(W, d, k)
    Q = np.zeros((d, d))
    for t in range(len(Y) - 1):
        Q += expected_residual_cov(s['xs'][t + 1], s['Ps'][t + 1], s['xs'][t], s['Ps'][t],
                                   s['cross'][t], U[t], W)
    Q = regularize_Q(Q / max(len(Y) - 1, 1), q_kind, rank=q_rank, shrink=q_shrink)
    model = BilinearModel(A, B, N, base.C, Q, base.R, L=base.L)
    model.meta = {'fit': 'j4_eiv_moment', 'q_kind': q_kind}
    return model
