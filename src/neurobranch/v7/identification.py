"""Learned linear-Gaussian state-space identification for V7 resume steps R2-R4.

Two estimators, both deployable under the same information contract (permitted observations `y` and inputs `u` only):

* `subspace_identify` — a CCA/Hankel subspace estimate. A state sequence is extracted from the canonical variates
  between a past window `[y; u]` and a future output window; `A, B, C` follow by least squares, `Q, R` from residuals.
  This is the registered primary B4 route.
* `em_identify` — maximum-likelihood EM for a linear-Gaussian state-space model, initialised either from the subspace
  estimate or from a stable random model. This is the registered fallback; it is used when the subspace estimate fails
  its validation ratio, and the failure is reported rather than hidden.

`fit_b4` compares registered latent dimensions on a *validation trajectory* from the same system, never on the
evaluation trajectories, and returns the selected model plus the selection table.

The state coordinate is a gauge choice. Nothing here compares `A` or `C` entrywise with the generating matrices;
evaluation is on predictive laws and response functionals.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

__all__ = ['Scaler', 'LinearGaussianModel', 'subspace_identify', 'em_identify', 'fit_b4', 'VAR1Model',
           'true_kf_predict', 'evaluate_model', 'window_rows']


# ---------------------------------------------------------------------------- data handling
@dataclass
class Scaler:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, Y: np.ndarray) -> 'Scaler':
        return cls(Y.mean(0), Y.std(0) + 1e-12)

    def apply(self, Y: np.ndarray) -> np.ndarray:
        return (np.asarray(Y) - self.mean) / self.scale

    def inverse(self, Y: np.ndarray) -> np.ndarray:
        return np.asarray(Y) * self.scale + self.mean


def window_rows(T: int, L: int, K: int, stride: int = 5) -> np.ndarray:
    return np.arange(L - 1, T - K - 1, stride, dtype=int)


# ---------------------------------------------------------------------------- model
@dataclass
class LinearGaussianModel:
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    latent_dim: int
    L: int = 8
    name: str = 'B4'
    meta: dict = field(default_factory=dict)
    P0: np.ndarray | None = None
    m0: np.ndarray | None = None

    def __post_init__(self):
        self.A = np.asarray(self.A, float)
        self.B = np.asarray(self.B, float).reshape(self.A.shape[0], -1)
        self.C = np.asarray(self.C, float)
        self.Q = 0.5 * (np.asarray(self.Q, float) + np.asarray(self.Q, float).T)
        self.R = 0.5 * (np.asarray(self.R, float) + np.asarray(self.R, float).T)
        if self.P0 is None:
            try:
                self.P0 = solve_discrete_lyapunov(self.A, self.Q)
            except Exception:
                self.P0 = np.eye(self.A.shape[0])
        self.P0 = 0.5 * (self.P0 + self.P0.T) + 1e-8 * np.eye(self.A.shape[0])
        if self.m0 is None:
            self.m0 = np.zeros(self.A.shape[0])

    @property
    def d(self) -> int:
        return self.A.shape[0]

    @property
    def m(self) -> int:
        return self.C.shape[0]

    def filter_window(self, Y: np.ndarray, U: np.ndarray, t: int, L: int | None = None) -> dict:
        L = self.L if L is None else L
        t0 = t - L + 1
        x = self.m0.copy()
        P = self.P0.copy()
        for j in range(L):
            if j > 0:
                u = float(U[t0 + j - 1])
                x = self.A @ x + self.B[:, 0] * u
                P = self.A @ P @ self.A.T + self.Q
                P = 0.5 * (P + P.T)
            S = self.C @ P @ self.C.T + self.R + 1e-10 * np.eye(self.m)
            K = P @ self.C.T @ np.linalg.inv(S)
            x = x + K @ (Y[t0 + j] - self.C @ x)
            P = (np.eye(self.d) - K @ self.C) @ P
            P = 0.5 * (P + P.T)
        return {'mean': x, 'cov': P}

    def predict(self, Y: np.ndarray, U: np.ndarray, t: int, K: int, L: int | None = None) -> dict:
        post = self.filter_window(Y, U, t, L)
        x, P = post['mean'].copy(), post['cov'].copy()
        means, covs = [], []
        for k in range(K):
            u = float(U[t + k])
            x = self.A @ x + self.B[:, 0] * u
            P = self.A @ P @ self.A.T + self.Q
            P = 0.5 * (P + P.T)
            means.append(self.C @ x)
            covs.append(self.C @ P @ self.C.T + self.R)
        return {'mean': np.array(means), 'cov': np.array(covs)}

    def nll(self, Y: np.ndarray, U: np.ndarray, t: int, K: int) -> np.ndarray:
        out = self.predict(Y, U, t, K)
        vals = []
        for k in range(K):
            S = out['cov'][k] + 1e-10 * np.eye(self.m)
            e = Y[t + k + 1] - out['mean'][k]
            sign, logdet = np.linalg.slogdet(S)
            vals.append(0.5 * (self.m * np.log(2 * np.pi) + logdet + e @ np.linalg.solve(S, e)))
        return np.array(vals)


# ---------------------------------------------------------------------------- subspace
def subspace_identify(Y: np.ndarray, U: np.ndarray, r: int, past: int = 8, future: int = 8,
                      ridge: float = 1e-6) -> LinearGaussianModel:
    """CCA/Hankel subspace estimate in the standardized coordinates of Y, U."""
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(-1, 1)
    T, m = Y.shape
    P, F = [], []
    for t in range(past, T - future):
        P.append(np.concatenate([Y[t - past:t][::-1].reshape(-1), U[t - past:t][::-1].reshape(-1)]))
        F.append(Y[t:t + future].reshape(-1))
    P = np.array(P); F = np.array(F)
    Sp = np.cov(P.T) + ridge * np.eye(P.shape[1])
    Sf = np.cov(F.T) + ridge * np.eye(F.shape[1])
    Spf = np.cov(P.T, F.T)[:P.shape[1], P.shape[1]:]
    ep, Up = np.linalg.eigh(Sp)
    ep = np.maximum(ep, ridge)
    Wp = Up @ np.diag(1 / np.sqrt(ep)) @ Up.T
    ef, Uf = np.linalg.eigh(Sf)
    ef = np.maximum(ef, ridge)
    Wf = Uf @ np.diag(1 / np.sqrt(ef)) @ Uf.T
    Uu, s, Vt = np.linalg.svd(Wp @ Spf @ Wf, full_matrices=False)
    W = (Wp @ Uu[:, :r]).T
    X = P @ W.T
    # align: X[j] is an estimate of the state at time past + j
    D = np.hstack([X[:-1], U[past:past + len(X) - 1]])
    coef = np.linalg.lstsq(D, X[1:], rcond=None)[0]
    A = coef[:r].T
    B = coef[r:].T
    C = np.linalg.lstsq(X, Y[past:past + len(X)], rcond=None)[0].T
    # stabilise the identified transition (finite-sample subspace estimates can be mildly unstable)
    ev = np.linalg.eigvals(A)
    if np.max(np.abs(ev)) >= 0.995:
        A = A * (0.99 / np.max(np.abs(ev)))
    resx = X[1:] - D @ coef
    Q = np.cov(resx.T) + 1e-6 * np.eye(r)
    resy = Y[past:past + len(X)] - X @ C.T
    R = np.cov(resy.T) + 1e-6 * np.eye(m)
    return LinearGaussianModel(A, B, C, Q, R, r, name='B4-subspace',
                               meta={'canonical_correlations': s[:max(r, 6)].tolist()})


# ---------------------------------------------------------------------------- EM
def _kalman_smoother(Y, U, A, B, C, Q, R, m0, P0):
    T, m = Y.shape
    r = A.shape[0]
    xf = np.zeros((T, r)); Pf = np.zeros((T, r, r))
    xp = np.zeros((T, r)); Pp = np.zeros((T, r, r))
    ll = 0.0
    x, P = m0.copy(), P0.copy()
    for t in range(T):
        xp[t] = x; Pp[t] = P
        S = C @ P @ C.T + R + 1e-10 * np.eye(m)
        Kg = P @ C.T @ np.linalg.inv(S)
        x = x + Kg @ (Y[t] - C @ x)
        P = (np.eye(r) - Kg @ C) @ P
        P = 0.5 * (P + P.T)
        xf[t] = x; Pf[t] = P
        sign, logdet = np.linalg.slogdet(S)
        e = Y[t] - C @ xp[t]
        ll += -0.5 * (m * np.log(2 * np.pi) + logdet + e @ np.linalg.solve(S, e))
        if t < T - 1:
            x = A @ x + B @ U[t]
            P = A @ P @ A.T + Q
    xs = np.zeros_like(xf); Ps = np.zeros_like(Pf)
    xs[-1] = xf[-1]; Ps[-1] = Pf[-1]
    Js = np.zeros((T - 1, r, r))
    for t in range(T - 2, -1, -1):
        J = Pf[t] @ A.T @ np.linalg.inv(Pp[t + 1] + 1e-10 * np.eye(r))
        Js[t] = J
        xs[t] = xf[t] + J @ (xs[t + 1] - xp[t + 1])
        Ps[t] = Pf[t] + J @ (Ps[t + 1] - Pp[t + 1]) @ J.T
        Ps[t] = 0.5 * (Ps[t] + Ps[t].T)
    return xs, Ps, Js, float(ll)


def em_identify(Y: np.ndarray, U: np.ndarray, r: int, init: LinearGaussianModel | None = None,
                iters: int = 25, seed: int = 0, tol: float = 1e-5) -> LinearGaussianModel:
    """EM for x_{t+1}=A x_t+B u_t+w, y_t=C x_t+v. Standardized coordinates, zero-mean stationary initial state."""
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
        Q = (Snextnext - A @ Snext_x - B @ Snext_u.T - Snext_x.T @ A.T + A @ Sxx @ A.T
             + A @ Sxu @ B.T + B @ Sxu.T @ A.T + B @ Suu @ B.T) / N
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
    return LinearGaussianModel(A, B, C, Q, R, r, name='B4-em',
                               meta={'loglik': ll_hist, 'iters': len(ll_hist)})


# ---------------------------------------------------------------------------- selection
def _validation_mse(model: LinearGaussianModel, Y, U, K: int = 5, stride: int = 7) -> float:
    err = []
    for t in window_rows(len(Y), model.L, K, stride):
        out = model.predict(Y, U, t, K)
        for k in range(K):
            err.append(np.sum((out['mean'][k] - Y[t + k + 1]) ** 2))
    return float(np.mean(err))


def fit_b4(Y: np.ndarray, U: np.ndarray, val_Y: np.ndarray, val_U: np.ndarray,
           r_grid=(2, 4, 6), restarts: int = 2, iters: int = 25) -> dict:
    """Compare latent dimensions on a validation trajectory; return the selected model and the table.

    The unrefined subspace estimate is itself a candidate. EM is a fallback, not an assumed improvement: on some
    systems the subspace residual covariances calibrate the predictive law better than the EM likelihood optimum, and
    selecting by validation MSE keeps the better deployable model rather than the higher training likelihood.
    """
    U = np.asarray(U, float).reshape(-1, 1)
    val_U = np.asarray(val_U, float).reshape(-1, 1)
    table = []
    best = None
    for r in r_grid:
        sub = None
        try:
            sub = subspace_identify(Y, U, r)
            vm = _validation_mse(sub, val_Y, val_U)
            table.append({'r': r, 'init': 'subspace_raw', 'val_mse': vm,
                          'canonical_correlations': sub.meta.get('canonical_correlations')})
            if best is None or vm < best[0]:
                best = (vm, sub, {'r': r, 'init': 'subspace_raw'})
        except Exception as exc:
            table.append({'r': r, 'init': 'subspace_raw', 'error': repr(exc)})
        candidates = []
        if sub is not None:
            candidates.append(('subspace_em', sub))
        for s in range(restarts):
            candidates.append((f'random{s + 1}', None))
        for name, init in candidates:
            try:
                model = em_identify(Y, U, r, init=init, seed=100 + r * 10 + len(table), iters=iters)
                vm = _validation_mse(model, val_Y, val_U)
                table.append({'r': r, 'init': name, 'val_mse': vm,
                              'loglik': model.meta.get('loglik', [])[-1] if model.meta.get('loglik') else None})
                if best is None or vm < best[0]:
                    best = (vm, model, {'r': r, 'init': name})
            except Exception as exc:
                table.append({'r': r, 'init': name, 'error': repr(exc)})
    if best is None:
        raise RuntimeError('no B4 candidate fitted')
    return {'model': best[1], 'val_mse': best[0], 'selected': best[2], 'table': table}


# ---------------------------------------------------------------------------- baselines
@dataclass
class VAR1Model:
    A: np.ndarray
    B: np.ndarray
    Q: np.ndarray
    m: int
    name: str = 'B2-VAR1'

    def predict(self, Y, U, t, K, L: int = 8) -> dict:
        x = Y[t].copy()
        Q = self.Q.copy()
        means, covs = [], []
        for k in range(K):
            u = float(U[t + k])
            x = self.A @ x + self.B[:, 0] * u
            Q = self.A @ Q @ self.A.T + self.Q
            means.append(x)
            covs.append(Q)
        return {'mean': np.array(means), 'cov': np.array(covs)}


def fit_var1(Y, U):
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(-1, 1)
    X = np.hstack([Y[:-1], U[:-1]])
    coef = np.linalg.lstsq(X, Y[1:], rcond=None)[0]
    res = Y[1:] - X @ coef
    return VAR1Model(coef[:Y.shape[1]].T, coef[Y.shape[1]:].T, np.cov(res.T) + 1e-8 * np.eye(Y.shape[1]), Y.shape[1])


# ---------------------------------------------------------------------------- exact benchmark
def true_kf_predict(system, Y, U, t, K: int, L: int = 8) -> dict:
    """Exact predictive law with the generating parameters (diagnostic only, never deployable)."""
    if hasattr(system, 'prior_sequence'):
        priors = system.prior_sequence(np.asarray(U, float)[:t + 1])
        hist = Y[t - L + 1:t + 1][::-1].reshape(-1)
        return system.predict(hist, np.asarray(U, float), t, np.asarray(U, float)[t:t + K], K,
                              prior=priors[t - L + 1])
    x = np.zeros(system.d)
    P = solve_discrete_lyapunov(system.F, system.Qw)
    t0 = t - L + 1
    for j in range(L):
        if j > 0:
            u = float(U[t0 + j - 1])
            x = system.F @ x + system.B[:, 0] * u
            P = system.F @ P @ system.F.T + system.Qw
        S = system.H @ P @ system.H.T + system.R
        Kg = P @ system.H.T @ np.linalg.inv(S)
        x = x + Kg @ (Y[t0 + j] - system.H @ x)
        P = (np.eye(system.d) - Kg @ system.H) @ P
    means, covs = [], []
    for k in range(K):
        u = float(U[t + k])
        x = system.F @ x + system.B[:, 0] * u
        P = system.F @ P @ system.F.T + system.Qw
        means.append(system.H @ x)
        covs.append(system.H @ P @ system.H.T + system.R)
    return {'mean': np.array(means), 'cov': np.array(covs)}


# ---------------------------------------------------------------------------- evaluation
def evaluate_model(model, Y, U, K: int = 8, stride: int = 5, L: int | None = None) -> dict:
    """Predictive metrics on independent trajectories. Returns per-horizon MSE, NLL and coverage."""
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(-1, 1)
    L = getattr(model, 'L', 8) if L is None else L
    rows = window_rows(len(Y), L, K, stride)
    m = Y.shape[1]
    se = np.zeros((len(rows), K)); nl = np.zeros((len(rows), K)); cov = np.zeros((len(rows), K))
    for i, t in enumerate(rows):
        out = model.predict(Y, U, t, K, L) if isinstance(model, LinearGaussianModel) else model.predict(Y, U, t, K, L)
        for k in range(K):
            e = out['mean'][k] - Y[t + k + 1]
            se[i, k] = np.sum(e ** 2)
            S = out['cov'][k] + 1e-10 * np.eye(m)
            sign, logdet = np.linalg.slogdet(S)
            nl[i, k] = 0.5 * (m * np.log(2 * np.pi) + logdet + e @ np.linalg.solve(S, e))
            # 90% marginal coverage using a chi-square quantile
            from scipy.stats import chi2
            cov[i, k] = float(e @ np.linalg.solve(S, e) <= chi2.ppf(0.9, m))
    return {'n_windows': len(rows), 'mse': se.mean(0).tolist(), 'nll': nl.mean(0).tolist(),
            'coverage90': cov.mean(0).tolist(), 'mse_by_window': se}
