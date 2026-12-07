"""V10 stability-constrained joint bilinear estimation."""

from __future__ import annotations

import numpy as np

from neurobranch.v9.bilinear import BilinearModel, max_spectral_radius
from neurobranch.v9.em import em_step


def project_stable(model, target=0.99, lim=1.0, n=17):
    """Scale A and N uniformly until the input-grid spectral radius is below target.

    This is a real constraint on the dynamics, not a similarity transform: it changes F(u), the predicted law and the
    likelihood. The effect is reported. B, C, Q, R are unchanged; the projection therefore weakens both the autonomous
    decay and the modifier response.
    """
    rho = max_spectral_radius(model, lim=lim, n=n)
    if not np.isfinite(rho) or rho <= target:
        return model, 1.0
    c = target / rho
    new = BilinearModel(c * model.A, model.B.copy(), [c * N for N in model.N], model.C.copy(),
                        model.Q.copy(), model.R.copy(), L=model.L, m0=model.m0.copy(),
                        P0=model.P0.copy(), name=model.name,
                        meta=dict(model.meta, projection_scale=float(c), rho_before=float(rho)))
    return new, float(c)


def fit_stable_em(base, Y, U, iters=15, q_kind='diag', n_ridge=0.05, target=0.99, mode='S2'):
    """S1 final projection, S2 constrained iteration, S3 accepted-only constrained iteration."""
    init = BilinearModel(base.A, base.B, [np.zeros_like(base.A) for _ in range(U.shape[1])],
                         base.C, base.Q, base.R, L=getattr(base, 'L', 8))
    model = init
    hist = []
    for it in range(iters):
        new, ll = em_step(model, Y, U, q_kind=q_kind, n_ridge=n_ridge)
        if mode in ('S2', 'S3'):
            proj, c = project_stable(new, target=target)
            if mode == 'S3':
                # accept only when the projected candidate's observed-data likelihood is not worse
                ll_new = proj.filter_all(Y, U)['loglik']
                ll_old = model.filter_all(Y, U)['loglik']
                if ll_new < ll_old:
                    proj = model
                    c = 1.0
            new = proj
        else:
            c = 1.0
        hist.append({'iter': it, 'loglik_before': float(ll), 'scale': float(c),
                     'rho': float(max_spectral_radius(new, lim=1.0, n=17))})
        model = new
        if it >= 2 and abs(hist[-1]['loglik_before'] - hist[-2]['loglik_before']) < 1e-5 * max(1.0, abs(hist[-1]['loglik_before'])):
            break
    if mode == 'S1':
        model, c = project_stable(model, target=target)
        hist.append({'iter': len(hist), 'loglik_before': float(model.filter_all(Y, U)['loglik']),
                     'scale': float(c), 'rho': float(max_spectral_radius(model, lim=1.0, n=17))})
    final = model.filter_all(Y, U)['loglik']
    model.meta = {'fit': f'stable_{mode}', 'loglik_history': [h['loglik_before'] for h in hist],
                  'final_loglik': float(final), 'iters': len(hist), 'target_rho': target,
                  'projection_scales': [h['scale'] for h in hist]}
    return model


def stability_report(model, lim=1.0, n=17):
    vals = []
    for u in np.linspace(-lim, lim, n):
        F = model.F(np.full(model.k, u))
        vals.append(float(np.max(np.abs(np.linalg.eigvals(F)))))
    # random 20-step products over the domain
    rng = np.random.default_rng(0)
    growth = []
    for _ in range(50):
        P = np.eye(model.d)
        for _ in range(20):
            u = rng.uniform(-lim, lim, model.k)
            P = model.F(u) @ P
        growth.append(float(np.linalg.norm(P, 2)))
    return {'max_rho_grid': float(max(vals)), 'rho_grid': vals,
            'max_product_norm_20': float(np.max(growth)),
            'mean_product_norm_20': float(np.mean(growth))}
