"""Diagnostic EM with a corrected process-noise M-step.

The frozen V7 `em_identify` computes

    Q = S_nn - A S_nx - B S_nu^T - S_nx^T A^T + A S_xx A^T + A S_xu B^T + B S_xu^T A^T + B S_uu B^T

where `S_nx = E[x_{t+1} x_t^T]`. The expansion of `E[(x_{t+1}-A x_t-Bu)(...)^T]` requires
`- A S_nx^T - S_nx A^T`, not `- A S_nx - S_nx^T A^T`. The two differ unless `A S_nx` is symmetric. This module
implements the corrected M-step for a bounded audit; the frozen V7 file is not modified.
"""

from __future__ import annotations

import numpy as np

from neurobranch.v8.baseline import LinearGaussianModel, _kalman_smoother


def em_identify_corrected(Y: np.ndarray, U: np.ndarray, r: int, init: LinearGaussianModel | None = None,
                          iters: int = 25, seed: int = 0, tol: float = 1e-5) -> LinearGaussianModel:
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(-1, 1)
    T, m = Y.shape
    rng = np.random.default_rng(seed)
    if init is None:
        A = np.diag(rng.uniform(0.45, 0.9, r))
        B = rng.normal(scale=0.05, size=(r, 1))
        C = rng.normal(scale=0.3, size=(m, r))
        Q = np.eye(r) * 0.2
        R = np.eye(m) * 0.2
        m0 = np.zeros(r); P0 = np.eye(r)
    else:
        A, B, C = init.A.copy(), init.B.copy(), init.C.copy()
        Q, R = init.Q.copy(), init.R.copy()
        m0, P0 = init.m0.copy(), init.P0.copy()
    ll_hist = []
    for it in range(iters):
        xs, Ps, Js, ll = _kalman_smoother(Y, U, A, B, C, Q, R, m0, P0)
        ll_hist.append(ll)
        N = T - 1
        Sxx = np.zeros((r, r)); Sxu = np.zeros((r, 1)); Suu = np.zeros((1, 1))
        Snextnext = np.zeros((r, r)); Snext_x = np.zeros((r, r)); Snext_u = np.zeros((r, 1))
        for t in range(N):
            Sxx += Ps[t] + np.outer(xs[t], xs[t])
            Sxu += np.outer(xs[t], U[t])
            Suu += np.outer(U[t], U[t])
            cross = Ps[t + 1] @ Js[t].T + np.outer(xs[t + 1], xs[t])
            Snext_x += cross
            Snext_u += np.outer(xs[t + 1], U[t])
            Snextnext += Ps[t + 1] + np.outer(xs[t + 1], xs[t + 1])
        DTD = np.block([[Sxx, Sxu], [Sxu.T, Suu]])
        DTX = np.vstack([Snext_x.T, Snext_u.T])
        coef = np.linalg.solve(DTD + 1e-8 * np.eye(r + 1), DTX)
        A = coef[:r].T; B = coef[r:].T
        # corrected cross terms: -A S_nx^T - S_nx A^T - B S_nu^T - S_nu B^T
        Q = (Snextnext - A @ Snext_x.T - Snext_x @ A.T - B @ Snext_u.T - Snext_u @ B.T
             + A @ Sxx @ A.T + A @ Sxu @ B.T + B @ Sxu.T @ A.T + B @ Suu @ B.T) / N
        Q = 0.5 * (Q + Q.T)
        ev, V = np.linalg.eigh(Q)
        Q = V @ np.diag(np.maximum(ev, 1e-6)) @ V.T
        Syx = np.zeros((m, r)); Syy = np.zeros((m, m))
        for t in range(T):
            Syx += np.outer(Y[t], xs[t])
            Syy += np.outer(Y[t], Y[t])
        SxxT = Sxx + Ps[T - 1] + np.outer(xs[T - 1], xs[T - 1])
        C = Syx @ np.linalg.inv(SxxT + 1e-8 * np.eye(r))
        R = (Syy - C @ Syx.T - Syx @ C.T + C @ SxxT @ C.T) / T
        R = 0.5 * (R + R.T)
        ev, V = np.linalg.eigh(R)
        R = V @ np.diag(np.maximum(ev, 1e-6)) @ V.T
        m0, P0 = xs[0].copy(), Ps[0].copy()
        if it > 2 and abs(ll_hist[-1] - ll_hist[-2]) < tol * max(1.0, abs(ll_hist[-1])):
            break
    ev = np.linalg.eigvals(A)
    if np.max(np.abs(ev)) >= 0.999:
        A = A * (0.995 / np.max(np.abs(ev)))
    return LinearGaussianModel(A, B, C, Q, R, r, name='B4-em-corrected',
                               meta={'loglik': ll_hist, 'iters': len(ll_hist), 'q_fix': True})
