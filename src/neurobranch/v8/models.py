"""V8 model ladder: M1 observed-state bilinear ARX and M2 learned bilinear latent state space.

Both models see only permitted observations and inputs. M2 is initialised from the frozen B4 latent representation;
the bilinear operators are then estimated by ridge regression on B4's causal latent means. This is the simplest valid
fitting route; posterior-mean error is acknowledged and is not treated as exact observed state.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from neurobranch.v8.baseline import subspace_identify

__all__ = ['BilinearARX', 'BilinearLatent', 'fit_m1', 'fit_m2', 'fit_m2_ecm', 'smooth_bilinear',
           'calibrate_predictive']


# --------------------------------------------------------------------------- M1
@dataclass
class BilinearARX:
    L: int
    m: int
    k: int
    coef: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    name: str = 'M1-ARX-bilinear'
    alpha: np.ndarray | None = None

    def _features(self, hist: np.ndarray, u: np.ndarray) -> np.ndarray:
        # hist is chronological (L, m); flatten newest-first
        h = hist[::-1].reshape(-1)
        parts = [h, np.asarray(u, float).reshape(-1)]
        for j in range(self.k):
            parts.append(u[j] * h)
        return np.concatenate(parts)

    def predict(self, Y, U, t, K, L=None):
        L = self.L if L is None else L
        Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), self.k)
        hist = Y[t - L + 1:t + 1].copy()
        means, covs = [], []
        # one-step residual covariance is used as a constant predictive covariance; it does not grow with horizon
        for k in range(K):
            f = self._features(hist, U[t + k])
            z = (f - self.mu) / self.sd
            z = np.r_[z, 1.0]
            yhat = z @ self.coef
            means.append(yhat)
            a = 1.0 if self.alpha is None else float(self.alpha[k])
            covs.append(a * self.sigma)
            hist = np.vstack([hist[1:], yhat])
        return {'mean': np.array(means), 'cov': np.array(covs)}


def fit_m1(Y: np.ndarray, U: np.ndarray, L: int = 8, ridge: float = 1e-4) -> BilinearARX:
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), -1)
    T, m = Y.shape; k = U.shape[1]
    rows, feats = [], []
    for t in range(L - 1, T - 1):
        h = Y[t - L + 1:t + 1][::-1].reshape(-1)
        f = [h, U[t]]
        for j in range(k):
            f.append(U[t, j] * h)
        feats.append(np.concatenate(f)); rows.append(Y[t + 1])
    F = np.array(feats); Yn = np.array(rows)
    mu = F.mean(axis=0); sd = F.std(axis=0); sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    Z = np.hstack([Z, np.ones((len(Z), 1))])
    coef = np.linalg.solve(Z.T @ Z + ridge * np.eye(Z.shape[1]), Z.T @ Yn)
    resid = Yn - Z @ coef
    model = BilinearARX(L, m, k, coef, mu, sd)
    model.sigma = np.cov(resid.T) + 1e-6 * np.eye(m)
    return model


# --------------------------------------------------------------------------- M2
@dataclass
class BilinearLatent:
    A: np.ndarray
    B: np.ndarray
    N: list
    C: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    L: int = 8
    name: str = 'M2-bilinear-latent'
    meta: dict = field(default_factory=dict)
    alpha: np.ndarray | None = None

    def __post_init__(self):
        self.A = np.asarray(self.A, float)
        self.B = np.asarray(self.B, float).reshape(self.A.shape[0], -1)
        self.N = [np.asarray(n, float) for n in self.N]
        self.C = np.asarray(self.C, float)
        self.Q = 0.5 * (np.asarray(self.Q, float) + np.asarray(self.Q, float).T)
        self.R = 0.5 * (np.asarray(self.R, float) + np.asarray(self.R, float).T)
        self.P0 = solve_discrete_lyapunov(self.A, self.Q)
        self.m0 = np.zeros(self.A.shape[0])

    @property
    def d(self):
        return self.A.shape[0]

    @property
    def m(self):
        return self.C.shape[0]

    @property
    def k(self):
        return self.B.shape[1]

    def F_at(self, u):
        u = np.asarray(u, float).reshape(-1)
        F = self.A.copy()
        for j, Nj in enumerate(self.N):
            F = F + u[j] * Nj
        return F

    def filter_window(self, Y, U, t, L=None):
        L = self.L if L is None else L
        Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), self.k)
        t0 = t - L + 1
        x = self.m0.copy(); P = self.P0.copy()
        for j in range(L):
            if j > 0:
                F = self.F_at(U[t0 + j - 1])
                x = F @ x + self.B @ U[t0 + j - 1]
                P = F @ P @ F.T + self.Q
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
            P = F @ P @ F.T + self.Q
            P = 0.5 * (P + P.T)
            means.append(self.C @ x)
            a = 1.0 if self.alpha is None else float(self.alpha[k])
            covs.append(a * (self.C @ P @ self.C.T + self.R))
        return {'mean': np.array(means), 'cov': np.array(covs)}


def fit_m2(Y: np.ndarray, U: np.ndarray, r: int = 6, L: int = 8, ridge: float = 1e-4,
           base=None, smooth: bool = False) -> BilinearLatent:
    """Fit M2 using B4's latent means, then one bilinear regression and one observation refit.

    `smooth=True` uses B4's offline smoother for the training regressors. Future observations are permitted during
    training; the deployed filter remains causal. This reduces attenuation from filtered-state error but does not
    eliminate errors-in-variables bias.
    """
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), -1)
    T, m = Y.shape; k = U.shape[1]
    if base is None:
        base = subspace_identify(Y, U, r)
    if smooth:
        from neurobranch.v8.baseline import _kalman_smoother
        xs, _, _, _ = _kalman_smoother(Y, U, base.A, base.B, base.C, base.Q, base.R, base.m0, base.P0)
        X = np.asarray(xs)[L - 1:T]
    else:
        # causal B4 means aligned with y_t for t = L-1 .. T-1
        X = np.stack([base.filter_window(Y, U, t, L)['mean'] for t in range(L - 1, T)])
    Ualign = U[L - 1:T - 1]
    Xn = X[1:]
    D = [X[:-1], Ualign]
    for j in range(k):
        D.append(Ualign[:, [j]] * X[:-1])
    D = np.hstack(D)
    coef = np.linalg.solve(D.T @ D + ridge * np.eye(D.shape[1]), D.T @ Xn)
    A = coef[:r].T
    B = coef[r:r + k].T
    N = [coef[r + k + j * r:r + k + (j + 1) * r].T for j in range(k)]
    resid = Xn - D @ coef
    Q = np.cov(resid.T) + 1e-6 * np.eye(r)
    # refit C and R in the learned latent gauge
    C = np.linalg.lstsq(X, Y[L - 1:], rcond=None)[0].T
    resy = Y[L - 1:] - X @ C.T
    R = np.cov(resy.T) + 1e-6 * np.eye(m)
    ev = np.max(np.abs(np.linalg.eigvals(A)))
    if ev >= 0.999:
        A = A * (0.995 / ev)
    model = BilinearLatent(A, B, N, C, Q, R, L=L)
    model.meta = {'base_model': base, 'latent_r': r, 'fit': 'ridge_on_B4_means', 'smooth': smooth,
                  'latent_mean_error': 'posterior means are noisy regressors; attenuation is not corrected in M2.0'}
    return model


def smooth_bilinear(model: BilinearLatent, Y: np.ndarray, U: np.ndarray) -> dict:
    """Exact RTS smoother for the bilinear model given the input record (F_t is known)."""
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), model.k)
    T = len(Y)
    mf = np.empty((T, model.d)); Pf = np.empty((T, model.d, model.d))
    mp = np.empty((T, model.d)); Pp = np.empty((T, model.d, model.d)); Fs = np.empty((T - 1, model.d, model.d))
    m, P = model.m0.copy(), model.P0.copy()
    for t in range(T):
        if t == 0:
            m_pred, P_pred = m, P
        else:
            F = model.F_at(U[t - 1]); Fs[t - 1] = F
            m_pred = F @ m + model.B @ U[t - 1]
            P_pred = F @ P @ F.T + model.Q
        mp[t], Pp[t] = m_pred, P_pred
        S = model.C @ P_pred @ model.C.T + model.R + 1e-12 * np.eye(model.m)
        K = P_pred @ model.C.T @ np.linalg.inv(S)
        m = m_pred + K @ (Y[t] - model.C @ m_pred)
        P = (np.eye(model.d) - K @ model.C) @ P_pred
        P = 0.5 * (P + P.T)
        mf[t], Pf[t] = m, P
    ms = mf.copy(); Ps = Pf.copy()
    for t in range(T - 2, -1, -1):
        J = Pf[t] @ Fs[t].T @ np.linalg.inv(Pp[t + 1] + 1e-12 * np.eye(model.d))
        ms[t] = mf[t] + J @ (ms[t + 1] - mp[t + 1])
        Ps[t] = Pf[t] + J @ (Ps[t + 1] - Pp[t + 1]) @ J.T
        Ps[t] = 0.5 * (Ps[t] + Ps[t].T)
    return {'mean': ms, 'cov': Ps, 'filtered_mean': mf, 'filtered_cov': Pf}


def fit_m2_ecm(Y: np.ndarray, U: np.ndarray, r: int = 6, L: int = 8, ridge: float = 1e-4,
               base=None, iters: int = 5, smooth_init: bool = True) -> tuple[BilinearLatent, list]:
    """ECM refinement: exact time-varying E-step, regression M-step on smoothed means.

    The M-step ignores the smoothed lag covariance, so this is an ECM approximation, not exact EM. It is used to test
    whether iterative refinement helps before any more expensive inference is attempted.
    """
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), -1)
    model = fit_m2(Y, U, r=r, L=L, ridge=ridge, base=base, smooth=smooth_init)
    history = []
    for it in range(iters):
        sm = smooth_bilinear(model, Y, U)
        X, Xn, Ua = sm['mean'][:-1], sm['mean'][1:], U[:-1]
        D = [X, Ua] + [Ua[:, [j]] * X for j in range(model.k)]
        D = np.hstack(D)
        coef = np.linalg.solve(D.T @ D + ridge * np.eye(D.shape[1]), D.T @ Xn)
        A = coef[:r].T; B = coef[r:r + model.k].T
        N = [coef[r + model.k + j * r:r + model.k + (j + 1) * r].T for j in range(model.k)]
        resid = Xn - D @ coef
        Q = np.cov(resid.T) + 1e-6 * np.eye(r)
        C = np.linalg.lstsq(sm['mean'], Y, rcond=None)[0].T
        R = np.cov((Y - sm['mean'] @ C.T).T) + 1e-6 * np.eye(model.m)
        ev = np.max(np.abs(np.linalg.eigvals(A)))
        if ev >= 0.999:
            A = A * (0.995 / ev)
        model = BilinearLatent(A, B, N, C, Q, R, L=L)
        history.append({'iter': it + 1, 'A_rho': float(np.max(np.abs(np.linalg.eigvals(A)))),
                        'Q_cond': float(np.linalg.cond(Q))})
    model.meta = {'fit': 'ecm_smoothed_means', 'iters': iters, 'history': history,
                  'note': 'M-step ignores smoothed lag covariance; approximate ECM, not exact EM'}
    return model, history


def calibrate_predictive(model, Y: np.ndarray, U: np.ndarray, K: int = 8, stride: int = 5):
    """Per-horizon variance calibration on held-out validation data.

    Solves the scalar factor that makes the predictive second moment match the realised squared error,
    `alpha_h = mean(e_h^T Sigma_h^{-1} e_h) / m`. This is calibration of a probabilistic forecast, not a change to the
    mean model. It is fitted on validation data only.
    """
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(len(Y), -1)
    L = model.L
    mahal = [[] for _ in range(K)]
    for t in range(L - 1, len(Y) - K, stride):
        p = model.predict(Y, U, t, K)
        for h in range(K):
            e = Y[t + h] - p['mean'][h]
            S = p['cov'][h]
            mahal[h].append(float(e @ np.linalg.solve(S, e)))
    alpha = np.array([np.mean(v) / Y.shape[1] for v in mahal])
    model.alpha = np.maximum(alpha, 1e-3)
    model.meta = dict(getattr(model, 'meta', {}))
    model.meta['calibration'] = {'alpha': model.alpha.tolist(), 'fitted_on': 'validation', 'stride': stride}
    return model
