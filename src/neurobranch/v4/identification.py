"""Workstream C: the dynamical-system-identification ladder, M0-M7.

Every model exposes the same three things, which is what makes the comparison a comparison rather than a
collection:

    fit(X_train)                 -> self
    n_params                     -> int
    step(x_hist)                 -> one-step conditional mean, shape (N,)
    simulate(x0, T, rng)         -> autonomous trajectory, shape (T, N)
    residual_cov(X)              -> innovation covariance from training residuals

The spectral radius of the transition operator is reported for every model that has one, because V3's P2 finding
says a one-step-optimal operator need not generate: a model can fit residuals well and still diverge when run
freely, and that must be visible in the same table as its likelihood.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _lag_stack(X: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows: [x_t, x_{t-1}, ..., x_{t-p+1}] -> next value x_{t+1}. Returns (P, Y)."""
    T, N = X.shape
    rows = T - p
    P = np.empty((rows, N * p))
    for j in range(p):
        P[:, j * N:(j + 1) * N] = X[p - j - 1:T - j - 1]
    Y = X[p:]
    return P, Y


def _ridge(A: np.ndarray, Y: np.ndarray, lam: float) -> np.ndarray:
    G = A.T @ A + lam * np.eye(A.shape[1])
    return np.linalg.solve(G, A.T @ Y)


def _shrink_cov(E: np.ndarray, lam: float = 0.1) -> np.ndarray:
    C = np.cov(E, rowvar=False) if E.shape[1] > 1 else np.array([[E.var()]])
    C = np.atleast_2d(C)
    d = np.diag(np.diag(C))
    return (1 - lam) * C + lam * d + 1e-9 * np.eye(C.shape[0])


@dataclass
class Model:
    N: int
    p: int = 2
    name: str = 'base'
    A: np.ndarray | None = None
    Q: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    @property
    def n_params(self) -> int:
        raise NotImplementedError

    def fit(self, X: np.ndarray) -> 'Model':
        raise NotImplementedError

    def step(self, hist: np.ndarray) -> np.ndarray:
        """hist: (p, N) most recent frames, oldest first."""
        raise NotImplementedError

    def residual_cov(self, X: np.ndarray) -> np.ndarray:
        P, Y = _lag_stack(X, self.p)
        E = Y - np.array([self.step(P[i].reshape(self.p, self.N)[::-1]) for i in range(len(P))])
        return _shrink_cov(E)

    def simulate(self, x0: np.ndarray, T: int, rng: np.random.Generator) -> np.ndarray:
        hist = np.tile(x0, (self.p, 1))
        out = np.empty((T, self.N))
        for t in range(T):
            nxt = self.step(hist) + rng.multivariate_normal(np.zeros(self.N), self.Q)
            out[t] = nxt
            hist = np.vstack([hist[1:], nxt])
        return out

    def spectral_radius(self) -> float:
        if self.A is None:
            return float('nan')
        return float(np.max(np.abs(np.linalg.eigvals(self.A))))


class IndependentAR(Model):
    """M0: one AR(p) per neuron. Cannot model cross-neuron coupling at all."""

    name = 'M0_indep_ar'

    @property
    def n_params(self) -> int:
        return self.N * self.p

    def fit(self, X: np.ndarray) -> 'IndependentAR':
        # OWN lags only: an "independent AR" that reads other neurons' history is a full VAR and must not be
        # labelled M0 (it scored identically to M1 before this fix, which is exactly how the bug was caught)
        P, Y = _lag_stack(X, self.p)
        N = self.N
        own = np.hstack([P[:, j * N + np.arange(N)[:, None]] for j in range(self.p)]).reshape(len(P), -1)
        self.coef = np.zeros((N, N * self.p))
        for j in range(N):
            Pj = np.column_stack([P[:, j + k * N] for k in range(self.p)])
            self.coef[j, [j + k * N for k in range(self.p)]] = _ridge(Pj, Y[:, j:j + 1], 1.0)[:, 0]
        self.Q = _shrink_cov(Y - P @ self.coef.T)
        self.A = self.coef[:, :N]
        return self

    def step(self, hist: np.ndarray) -> np.ndarray:
        return self.coef @ hist[::-1].reshape(-1)


def innovation_cov(model: 'Model', blocks: list[np.ndarray]) -> np.ndarray:
    """One-step prediction residual covariance on training blocks, pooled per recording, shrunk.

    Every rung is scored with its OWN innovation covariance computed this way, so no model is penalised or
    rewarded for how its `Q` happened to be parameterised during fitting.
    """
    Es = []
    for X in blocks:
        P, Y = _lag_stack(X, model.p)
        Pred = np.array([model.step(P[i].reshape(model.p, model.N)[::-1]) for i in range(len(P))])
        Es.append(Y - Pred)
    return _shrink_cov(np.vstack(Es))


class Var(Model):
    """M1: full VAR(p) with ridge; and M5 uses the same class with a projected state."""

    name = 'M1_var'

    @property
    def n_params(self) -> int:
        return self.N * self.N * self.p

    def fit(self, X: np.ndarray, lam: float = 1.0) -> 'Var':
        P, Y = _lag_stack(X, self.p)
        self.W = _ridge(P, Y, lam)
        self.A = self.W[:self.N].T
        self.Q = _shrink_cov(Y - P @ self.W)
        return self

    def step(self, hist: np.ndarray) -> np.ndarray:
        return hist[::-1].reshape(-1) @ self.W


class ReducedRankVar(Model):
    """M2: A = B C. Fitted by reduced-rank regression: B from the top-r singular directions of the fitted VAR."""

    name = 'M2_rrr_var'

    def __init__(self, N, p=2, rank=4):
        super().__init__(N=N, p=p)
        self.rank = rank

    @property
    def n_params(self) -> int:
        return self.rank * (self.N + self.N * self.p)

    def fit(self, X: np.ndarray, lam: float = 1.0) -> 'ReducedRankVar':
        P, Y = _lag_stack(X, self.p)
        W_full = _ridge(P, Y, lam)                       # (Np, N)
        U, S, Vt = np.linalg.svd(W_full, full_matrices=False)
        r = min(self.rank, len(S))
        self.B = U[:, :r]                                # (Np, r)
        self.C = np.diag(S[:r]) @ Vt[:r]                 # (r, N)
        self.W = self.B @ self.C
        self.A = self.W[:self.N].T
        self.Q = _shrink_cov(Y - P @ self.W)
        return self

    def step(self, hist: np.ndarray) -> np.ndarray:
        return hist[::-1].reshape(-1) @ self.W


class FactorVar(Model):
    """M3: x = D z + e with a VAR(p) on the factors. Factors from PCA on the training block."""

    name = 'M3_factor_var'

    def __init__(self, N, p=2, k=4):
        super().__init__(N=N, p=p)
        self.k = k

    @property
    def n_params(self) -> int:
        return self.N * self.k + self.k * self.k * self.p + self.N

    def fit(self, X: np.ndarray) -> 'FactorVar':
        self.mu = X.mean(axis=0)
        Xc = X - self.mu
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        k = min(self.k, len(S))
        self.D = Vt[:k].T                                # (N, k) loadings
        Z = Xc @ Vt[:k].T                                # (T, k) factors
        P, Y = _lag_stack(Z, self.p)
        self.Wz = _ridge(P, Y, 1e-3)
        self.Qz = _shrink_cov(Y - P @ self.Wz)
        recon = Z @ self.D.T
        self.Q = _shrink_cov(Xc - recon)
        self.A = self.Wz[:k].T
        return self

    def step(self, hist: np.ndarray) -> np.ndarray:
        # project each lag separately: (p, N) -> (p, k), flattening in the same lag-major order `_lag_stack` used
        Zlap = (hist[::-1] - self.mu) @ self.D
        z_next = Zlap.reshape(-1) @ self.Wz
        return self.mu + z_next @ self.D.T


class StateSpace(Model):
    """M4: identified linear Gaussian state space, x_t = C s_t + v_t, s_{t+1} = A s_t + w_t.

    Identified by projecting onto the leading singular directions of the lag-1 cross-covariance, then fitting the
    projected dynamics. Scored by an actual Kalman filter: predict then update, with the covariance propagated
    through the process noise. The filter state is reset at every block so nothing carries across recordings.
    """

    name = 'M4_statespace'

    def __init__(self, N, p=2, n_x=4):
        super().__init__(N=N, p=p)
        self.n_x = n_x

    @property
    def n_params(self) -> int:
        return self.n_x ** 2 + 2 * self.n_x * self.N + self.N

    def fit(self, X: np.ndarray) -> 'StateSpace':
        self.mu = X.mean(axis=0)
        Xc = X - self.mu
        S1 = Xc[:-1].T @ Xc[1:] / (len(Xc) - 1)
        Us, Ss, Vs = np.linalg.svd(S1)
        n = int(min(self.n_x, self.N))
        self.n_x_eff = n
        self.C = Us[:, :n] * np.sqrt(Ss[:n])                  # (N, n)
        Z = Xc @ Us[:, :n] / np.sqrt(Ss[:n])                  # (T, n) projected latent
        # standardise the state: a diagonal similarity transform, so the model is unchanged but the filter is
        # conditioned (otherwise Qz inflates until the filter ignores the observation entirely)
        self.z_scale = Z.std(axis=0) + 1e-9
        Z = (Z - Z.mean(axis=0)) / self.z_scale
        self.C = self.C * self.z_scale                        # absorb the scaling into the observation map
        Pz, Yz = _lag_stack(Z, 1)
        self.A = _ridge(Pz, Yz, 1e-2)                          # (n, n)
        resid_z = Yz - Pz @ self.A
        self.Qz = _shrink_cov(resid_z)                         # process noise
        self.R = _shrink_cov(Xc - Z @ self.C.T)                # observation noise
        self.n_x_eff = n
        self.reset(X[:1])
        return self

    def reset(self, hist: np.ndarray) -> None:
        n = self.C.shape[1]
        self.z = np.linalg.pinv(self.C) @ (hist[-1] - self.mu)
        self.P = np.eye(n)

    def _predict(self):
        z_pred = self.A @ self.z
        P_pred = self.A @ self.P @ self.A.T + self.Qz
        return z_pred, P_pred

    def step(self, hist: np.ndarray) -> np.ndarray:
        """State held between calls is s_t. Update with the observation at t, predict once, return E[x_{t+1}]."""
        n = self.C.shape[1]
        y = hist[-1] - self.mu
        # update s_t with the observation available at prediction time
        Sz = self.C @ self.P @ self.C.T + self.R
        K = self.P @ self.C.T @ np.linalg.pinv(Sz)
        z_upd = self.z + K @ (y - self.C @ self.z)
        P_upd = (np.eye(n) - K @ self.C) @ self.P
        # predict s_{t+1} and keep it as the state for the next call
        self.z = self.A @ z_upd
        self.P = self.A @ P_upd @ self.A.T + self.Qz
        return self.mu + self.C @ self.z


class SharedLocal(Model):
    """M6: shared factor dynamics plus a local autoregressive residual on each neuron.

        z(t+1) = A_z z(t) + eta
        r(t+1) = A_r r(t) + C z(t) + xi
        x(t)   = D z(t) + r(t)

    Treated as a candidate decomposition, not as a biology claim. Fitted by alternating: factors from PCA, local
    residuals by projection, then the residual AR on the residual process.
    """

    name = 'M6_shared_local'

    def __init__(self, N, p=2, k=4):
        super().__init__(N=N, p=p)
        self.k = k

    @property
    def n_params(self) -> int:
        return self.N * self.k + self.k * self.k * self.p + self.N * self.p + self.N * self.k

    def fit(self, X: np.ndarray) -> 'SharedLocal':
        self.mu = X.mean(axis=0)
        Xc = X - self.mu
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        k = min(self.k, len(S))
        self.D = Vt[:k].T
        Z = Xc @ Vt[:k].T
        P, Y = _lag_stack(Z, self.p)
        self.Wz = _ridge(P, Y, 1e-3)
        self.Az = self.Wz[:k].T
        R = Xc - Z @ self.D.T                             # local residual process
        Pr, Yr = _lag_stack(R, self.p)
        self.Wr = _ridge(Pr, Yr, 1e-1)
        self.Ar = self.Wr[:self.N].T
        self.Q = _shrink_cov(Xc - (Z @ self.D.T))
        self.Qz = _shrink_cov(Y - P @ self.Wz)
        self.A = self.Az
        return self

    def step(self, hist: np.ndarray) -> np.ndarray:
        hc = hist[::-1] - self.mu                 # (p, N), most recent first
        Zlap = hc @ self.D                        # (p, k)
        z_next = Zlap.reshape(-1) @ self.Wz
        r_hist = hc - Zlap @ self.D.T             # (p, N) local residual at each lag
        r_next = r_hist.reshape(-1) @ self.Wr
        return self.mu + z_next @ self.D.T + r_next


LADDER = {
    'M0': IndependentAR,
    'M1': Var,
    'M2': ReducedRankVar,
    'M3': FactorVar,
    'M4': StateSpace,
    'M6': SharedLocal,
}


def one_step_nll(model: Model, X: np.ndarray, Q: np.ndarray) -> float:
    """Gaussian one-step NLL per frame per neuron, with the shared shrunk innovation covariance."""
    if hasattr(model, 'reset'):
        model.reset(X[:model.p])      # a filter that carries state across recordings would leak and mis-score
    P, Y = _lag_stack(X, model.p)
    Pred = np.empty_like(Y)
    for i in range(len(P)):
        Pred[i] = model.step(P[i].reshape(model.p, model.N)[::-1])
    E = Y - Pred
    n, N = E.shape
    sign, logdet = np.linalg.slogdet(Q)
    if sign <= 0:
        Q = Q + 1e-6 * np.eye(N)
        sign, logdet = np.linalg.slogdet(Q)
    maha = np.einsum('ij,jk,ik->i', E, np.linalg.pinv(Q), E)
    return float((0.5 * (maha.sum() + n * logdet + n * N * np.log(2 * np.pi))) / (n * N))


def rollout(model: Model, X_init: np.ndarray, H: int) -> np.ndarray:
    """Conditional rollout: given the first p frames of a held-out block, predict H steps ahead (means only)."""
    hist = X_init[-model.p:].copy()
    out = []
    for _ in range(H):
        nxt = model.step(hist)
        out.append(nxt)
        hist = np.vstack([hist[1:], nxt])
    return np.array(out)


def acf_error(model: Model, X: np.ndarray, max_lag: int = 10, n_sim: int = 1, seed: int = 0,
              T_sim: int = 800) -> float:
    """Mean absolute autocorrelation difference (per neuron) between data and a free simulation."""
    rng = np.random.default_rng(seed)
    sim = model.simulate(X[0], T_sim, rng)
    errs = []
    for j in range(model.N):
        xd, xs = X[:, j] - X[:, j].mean(), sim[:, j] - sim[:, j].mean()
        for lag in range(1, max_lag + 1):
            cd = np.corrcoef(xd[:-lag], xd[lag:])[0, 1] if np.std(xd[:-lag]) > 0 else 0.0
            cs = np.corrcoef(xs[:-lag], xs[lag:])[0, 1] if np.std(xs[:-lag]) > 0 else 0.0
            errs.append(abs(cd - cs))
    return float(np.mean(errs))
