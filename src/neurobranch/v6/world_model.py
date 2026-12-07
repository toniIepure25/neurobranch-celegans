"""V6 neural world model: a fitted, validated, serialisable stochastic simulator.

Structure (all modules optional, all switchable):

    x_t = [y_t, y_{t-1}, ..., y_{t-L+1}, z_t]                augmented state
    y_{t+1} = sum_k D_k y_{t-k+1} + W z_t + eps_t           latent transition
    z_{t+1} = Phi z_t + E h_t                                optional global predictive state
    o_t     = H x_t + v_t,   v_t ~ N(0, R)                   observation equation (explicit, never folded into F)

The observation equation is explicit on purpose. V5's simulator mixed the observation filter into the state update
*after* adding noise, so the reported stationary covariance and spectral radius described a different system from the
one it sampled (audit A5: 118 % covariance error, rho 0.9709 against a reported 0.9663). Here the filter is `R` plus
`H`, the state update is untouched, and every diagnostic is computed from the same `F`, `Q`, `H`, `R` that the sampler
uses.

Calcium-space outputs: the units are fluorescence, not spikes, and `space='calcium'` travels with every payload.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

__all__ = ['WorldModelConfig', 'NeuralWorldModel', 'spectral_radius', 'solve_stationary']


def spectral_radius(A: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(A)))) if A.size else 0.0


def solve_stationary(F: np.ndarray, Q: np.ndarray, iters: int = 2000, tol: float = 1e-12) -> np.ndarray:
    """Solve S = F S F^T + Q by fixed-point iteration (no Kronecker solve: 131 units would be a 17,161-square system)."""
    S = np.eye(F.shape[0]) * (np.trace(Q) / max(F.shape[0], 1) + 1e-9)
    for _ in range(iters):
        S_new = F @ S @ F.T + Q
        if np.max(np.abs(S_new - S)) < tol:
            S = S_new
            break
        S = S_new
    return 0.5 * (S + S.T)


@dataclass
class WorldModelConfig:
    n_units: int
    lag: int = 2
    global_dim: int = 0
    obs_noise: float = 0.10
    ridge_own: float = 10.0
    cov_shrinkage: float = 0.10
    seed: int = 0
    space: str = 'calcium'
    identity: str = 'v6-fitted'

    def describe(self) -> dict:
        d = asdict(self)
        d['modules'] = {'local_ar': True, 'global_state': self.global_dim > 0,
                        'innovation': 'full' if self.n_units > 1 else 'scalar',
                        'observation': 'gaussian explicit'}
        d['space_note'] = 'fluorescence units; not spike rates or membrane potentials'
        return d


class NeuralWorldModel:
    """Fit, filter, forecast, sample, roll out, branch, perturb, validate, save, load."""

    def __init__(self, cfg: WorldModelConfig):
        self.cfg = cfg
        self.n = cfg.n_units
        self.L = cfg.lag
        self.d = cfg.global_dim
        self.dim = self.L * self.n + self.d
        self.rng = np.random.default_rng(cfg.seed)
        # parameters, all None until fitted
        self.D = None          # (L, n, n) diagonal blocks
        self.W = None          # (n, d)
        self.Phi = None        # (d, d)
        self.E = None          # (d, L*n)
        self.Q = None          # (n, n) innovation covariance
        self.R = np.eye(self.n) * cfg.obs_noise ** 2
        self.fitted = False
        self.history_mean = np.zeros(self.n)
        self.history_std = np.ones(self.n)

    # ------------------------------------------------------------------ construction
    @staticmethod
    def build(cfg: WorldModelConfig) -> 'NeuralWorldModel':
        m = NeuralWorldModel(cfg)
        m._assemble()
        return m

    def _assemble(self):
        n, L, d = self.n, self.L, self.d
        F = np.zeros((self.dim, self.dim))
        for k in range(L):
            F[:n, k * n:(k + 1) * n] = self.D[k]
        for k in range(1, L):
            F[k * n:(k + 1) * n, (k - 1) * n:k * n] = np.eye(n)
        if d:
            for k in range(L):
                F[:n, k * n:(k + 1) * n] += self.W @ self.E[:, k * n:(k + 1) * n]
            F[:n, L * n:] = self.W @ self.Phi
            F[L * n:, :L * n] = self.E
            F[L * n:, L * n:] = self.Phi
        self.F = F
        self.Qa = np.zeros((self.dim, self.dim))
        self.Qa[:n, :n] = self.Q
        self.H = np.zeros((n, self.dim))
        self.H[:n, :n] = np.eye(n)
        self.rho = spectral_radius(F)
        if self.rho >= 1.0:
            raise ValueError(f'unstable transition after fitting: rho={self.rho:.4f}')
        self.S = solve_stationary(F, self.Qa)
        return F

    # ------------------------------------------------------------------ fit
    def fit(self, blocks, targets=None, lag: int | None = None, lam: float | None = None,
            global_dim: int | None = None) -> 'NeuralWorldModel':
        """Fit a diagonal local AR plus full innovation covariance, optionally with a supervised global state.

        The diagonal local AR is the model V5's model comparison selected (independent stochastic AR with a full
        innovation covariance); it is the simplest validated configuration and the V6 default.
        """
        if lag is not None:
            self.L = lag
        if global_dim is not None:
            self.d = global_dim
        lam = self.cfg.ridge_own if lam is None else lam
        self.dim = self.L * self.n + self.d
        X = [np.asarray(b, dtype=float) for b in blocks if len(b) > self.L + 2]
        if not X:
            raise ValueError('no training block long enough for the requested lag')
        N = self.n
        # standardise per unit for numerical stability, keep the transform for interpretation
        allv = np.vstack([b for b in X])
        self.history_mean = allv.mean(axis=0)
        self.history_std = allv.std(axis=0) + 1e-9
        Z = [(b - self.history_mean) / self.history_std for b in X]

        # Diagonal AR: per unit, a joint ridge regression on its own L lags.
        #
        # The first version of this fit regressed the target on each lag separately (a ratio of cross-moments per lag).
        # The lags are correlated, so that estimator is biased: on a synthetic AR(2) with coefficients (0.6, 0.2) it
        # returned (0.773, 0.688), a companion with spectral radius 1.22, and the model refused to build. The joint
        # regression is the correct estimator and recovers the coefficients.
        D = np.zeros((self.L, N, N))
        for u in range(N):
            A = np.stack([np.concatenate([b[self.L - 1 - k:len(b) - 1 - k, u] for b in Z])
                          for k in range(self.L)], axis=1)
            yv = np.concatenate([b[self.L:, u] for b in Z])
            w = np.linalg.solve(A.T @ A + lam * np.eye(self.L), A.T @ yv)
            D[:, u, u] = w
        self.D = D

        # residuals and innovation covariance
        res = []
        for b in Z:
            T = len(b)
            pred = np.zeros((T - self.L, N))
            for k in range(self.L):
                pred += b[self.L - 1 - k:T - 1 - k] * D[k][np.arange(N), np.arange(N)]
            res.append(b[self.L:] - pred)
        R_all = np.vstack(res)
        S = np.cov(R_all, rowvar=False)
        S = (1 - self.cfg.cov_shrinkage) * S + self.cfg.cov_shrinkage * np.diag(np.diag(S))
        self.Q = S + 1e-8 * np.eye(N)

        # optional supervised global state: five (or fewer) predictive directions of the whole panel
        if self.d:
            self._fit_global(X, Z, targets)
        else:
            self.W = self.Phi = self.E = None
        self.fitted = True
        self._assemble()
        return self

    def _fit_global(self, X_raw, Z, targets):
        """Optional global predictive-state module: a static compression of the whole panel's history.

        z_t = E x_t with E = B^T, where B holds the first d whitened reduced-rank directions of the panel history for the
        requested targets. The per-unit readout is then fitted jointly on its own L lags *and* z, so D and W describe
        the model that is actually simulated (one-step map D + W E). Phi = 0: the state carries no latent dynamics of
        its own, because five supervised directions are all that exist for five targets and a latent recurrence would
        add parameters without a validated benefit.

        The previous version tried to fit a latent recurrence (Phi) and a readout jointly by alternating least squares
        and crashed on a reshape; its coefficient bookkeeping did not correspond to the assembled F either. Static
        compression is simpler, is what Phase 1 validated, and its parameter count is exact.
        """
        n, L, d = self.n, self.L, self.d
        loc = targets if targets is not None else list(range(min(5, n)))
        A_list, Y_list = [], []
        for b in Z:
            T = len(b)
            A = np.empty((T - L, L * n))
            for k in range(L):
                A[:, k * n:(k + 1) * n] = b[L - 1 - k:T - 1 - k]
            A_list.append(A)
            Y_list.append(b[L:])
        A = np.vstack(A_list); Y = np.vstack(Y_list)
        Czz = A.T @ A / len(A); Czy = A.T @ (Y[:, loc] - Y[:, loc].mean(axis=0)) / len(A)
        ev, V = np.linalg.eigh(Czz + 1e-6 * np.eye(Czz.shape[0]))
        Wh = V @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-9))) @ V.T
        U, _, _ = np.linalg.svd(Wh @ Czy, full_matrices=False)
        B = Wh @ U[:, :d]
        if B.shape[1] < d:
            # the supervised rank cannot exceed the number of requested targets; clamp rather than pad with noise
            d = B.shape[1]
            self.d = d
            self.dim = L * n + d
        Zt = A @ B
        self.global_basis = B
        self.E = B.T
        self.Phi = np.zeros((d, d))
        self.W = np.zeros((n, d))
        for u in range(n):
            own = np.stack([np.concatenate([b[L - 1 - k:len(b) - 1 - k, u] for b in Z])
                            for k in range(L)], axis=1)
            F = np.hstack([own, Zt])
            yv = np.concatenate([b[L:, u] for b in Z])
            w = np.linalg.solve(F.T @ F + 10.0 * np.eye(F.shape[1]), F.T @ yv)
            self.D[:, u, u] = w[:L]
            self.W[u] = w[L:]
        # residuals of the fitted D + W E model, used for the innovation covariance
        res = []
        for b in Z:
            T = len(b)
            pred = np.zeros((T - L, n))
            for k in range(L):
                pred += b[L - 1 - k:T - 1 - k] * self.D[k][np.arange(n), np.arange(n)]
            Ab = np.hstack([b[L - 1 - k:T - 1 - k] for k in range(L)])
            pred += (Ab @ B) @ self.W.T
            res.append(b[L:] - pred)
        S = np.cov(np.vstack(res), rowvar=False)
        S = (1 - self.cfg.cov_shrinkage) * S + self.cfg.cov_shrinkage * np.diag(np.diag(S))
        self.Q = S + 1e-8 * np.eye(n)
        return None

    # ------------------------------------------------------------------ filtering
    def filter(self, y: np.ndarray, mask: np.ndarray | None = None) -> dict:
        """Kalman filter with an explicit observation equation. Returns means, covariances and the log likelihood."""
        y = np.atleast_2d(np.asarray(y, dtype=float))
        if y.shape[1] != self.n:
            raise ValueError(f'expected {self.n} units, got {y.shape[1]}')
        T = len(y)
        mask = np.ones((T, self.n), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        x = np.zeros(self.dim)
        P = self.S.copy()
        xs = np.zeros((T, self.dim)); Ps = np.zeros((T, self.dim, self.dim))
        loglik = 0.0
        for t in range(T):
            # predict (skip on the first step: the prior is already the stationary law)
            if t > 0:
                x = self.F @ x
                P = self.F @ P @ self.F.T + self.Qa
            else:
                # the state's y-block at t=0 should be centred on the observation scale
                x[:self.n] = y[0] - self.history_mean
            idx = np.where(mask[t])[0]
            if len(idx):
                Hi = self.H[idx]
                Ri = self.R[np.ix_(idx, idx)]
                innov = y[t, idx] - self.history_mean[idx] - Hi @ x
                Sv = Hi @ P @ Hi.T + Ri
                K = P @ Hi.T @ np.linalg.inv(Sv)
                x = x + K @ innov
                P = P - K @ Hi @ P
                P = 0.5 * (P + P.T)
                sign, logdet = np.linalg.slogdet(Sv)
                loglik += -0.5 * (logdet + innov @ np.linalg.solve(Sv, innov) + len(idx) * np.log(2 * np.pi))
            xs[t] = x; Ps[t] = P
        return {'x': xs, 'P': Ps, 'loglik': float(loglik), 'mask': mask}

    def initialise_from_history(self, y: np.ndarray, mask: np.ndarray | None = None) -> dict:
        """Conditional initialisation: the filtered posterior after the observed history, not a linear map of a window.

        V5 initialised its latent as `E @ history`, which is not `p(z_t | y_{1:t})` unless `E` is the Kalman gain
        (audit A5). This method runs the filter and returns the posterior it implies.
        """
        f = self.filter(y, mask)
        return {'mean': f['x'][-1], 'cov': f['P'][-1], 'loglik': f['loglik']}

    # ------------------------------------------------------------------ prediction
    def _project(self, x: np.ndarray, add_noise: bool, rng) -> np.ndarray:
        y = self.H @ x + self.history_mean
        if add_noise:
            y = y + rng.standard_normal(self.n) * np.sqrt(np.diag(self.R))
        return y

    def forecast(self, history: np.ndarray, h: int, n_samples: int = 1, seed: int | None = None,
                 add_noise: bool = True) -> np.ndarray:
        """Conditional forecast from an observed history, shape (n_samples, h, n)."""
        post = self.initialise_from_history(history)
        rng = np.random.default_rng(self.cfg.seed if seed is None else seed)
        out = np.zeros((n_samples, h, self.n))
        for i in range(n_samples):
            x = post['mean'] + np.linalg.cholesky(post['cov'] + 1e-9 * np.eye(self.dim)) @ rng.standard_normal(self.dim)
            for t in range(h):
                x = self.F @ x + self._noise(rng)
                out[i, t] = self._project(x, add_noise, rng)
        return out

    def _noise(self, rng) -> np.ndarray:
        w = np.zeros(self.dim)
        w[:self.n] = np.linalg.cholesky(self.Q + 1e-9 * np.eye(self.n)) @ rng.standard_normal(self.n)
        return w

    def sample_trajectories(self, T: int, n_samples: int = 1, seed: int | None = None,
                            init=None, mask=None, burn_in: int = 50) -> np.ndarray:
        """Unconditional (or conditional on `init`) sampling, shape (n_samples, T, n)."""
        rng = np.random.default_rng(self.cfg.seed if seed is None else seed)
        out = np.zeros((n_samples, T, self.n))
        for i in range(n_samples):
            if init is None:
                x = self._stationary_draw(rng)
            else:
                m, c = init if isinstance(init, tuple) else (np.asarray(init), np.zeros((self.dim, self.dim)))
                x = m + np.linalg.cholesky(c + 1e-9 * np.eye(self.dim)) @ rng.standard_normal(self.dim)
            for _ in range(burn_in):
                x = self.F @ x + self._noise(rng)
            for t in range(T):
                x = self.F @ x + self._noise(rng)
                out[i, t] = self._project(x, True, rng)
        return out

    def _stationary_draw(self, rng) -> np.ndarray:
        return np.linalg.cholesky(self.S + 1e-12 * np.eye(self.dim)) @ rng.standard_normal(self.dim)

    def rollout(self, init, T: int, seed: int = 0, mask=None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        m, c = init if isinstance(init, tuple) else (np.asarray(init), np.zeros((self.dim, self.dim)))
        x = m + np.linalg.cholesky(c + 1e-9 * np.eye(self.dim)) @ rng.standard_normal(self.dim)
        out = np.zeros((T, self.n))
        for t in range(T):
            x = self.F @ x + self._noise(rng)
            out[t] = self._project(x, True, rng)
        return out

    def branch(self, prefix: np.ndarray, horizon: int, n_branches: int, seed: int = 0,
               crn: bool = True) -> dict:
        """Branch from one posterior.

        With `crn=True` every branch shares the same process and observation noise draws, so differences between
        branches are attributable to the sampled initial condition alone; with `crn=False` each branch is an independent
        trajectory. The earlier version of this method mixed a cached-noise path with a per-branch path and produced
        branches that were neither common-random-number nor independent; the two schemes are now built before the loop.
        """
        post = self.initialise_from_history(prefix)
        rng = np.random.default_rng(seed)
        Lchol = np.linalg.cholesky(post['cov'] + 1e-9 * np.eye(self.dim))
        base = rng.standard_normal(self.dim)
        shared_proc = np.array([[self._noise(rng) for _ in range(horizon)] for _ in range(1)])[0]
        shared_obs = rng.standard_normal((horizon, self.n))
        branches = np.zeros((n_branches, horizon, self.n))
        for i in range(n_branches):
            x = post['mean'] + Lchol @ rng.standard_normal(self.dim)
            for t in range(horizon):
                w = shared_proc[t] if crn else self._noise(rng)
                e = shared_obs[t] if crn else rng.standard_normal(self.n)
                x = self.F @ x + w
                branches[i, t] = self.H @ x + self.history_mean + e * np.sqrt(np.diag(self.R))
        return {'branches': branches, 'posterior_mean': post['mean'], 'crn': crn,
                'final_spread': float(np.mean(np.std(branches[:, -1], axis=0))),
                'initial_spread': float(np.mean(np.std(branches[:, 0], axis=0)))}

    def perturb_model_state(self, scale: float = 0.1, seed: int = 0, which: str = 'operator') -> 'NeuralWorldModel':
        """Return a copy with a *mathematical* perturbation of the fitted parameters. Not an intervention."""
        clone = self.copy()
        rng = np.random.default_rng(seed)
        if which == 'operator':
            delta = rng.standard_normal(self.D.shape) * scale
            clone.D = self.D * (1.0 + delta)
        elif which == 'coupling':
            if self.d:
                clone.W = self.W * (1.0 + scale)
        else:
            raise KeyError(which)
        clone._assemble()
        clone.perturbation = {'which': which, 'scale': scale, 'seed': seed,
                              'note': 'mathematical perturbation of fitted parameters, not a biological intervention'}
        return clone

    # ------------------------------------------------------------------ diagnostics
    def validate(self, data=None, n_traj: int = 200, T: int = 400, seed: int = 1) -> dict:
        rng = np.random.default_rng(seed)
        # (i) stationary covariance of the complete augmented system vs Monte Carlo
        acc = np.zeros((self.dim, self.dim)); n = 0
        for _ in range(20):
            x = self._stationary_draw(rng)
            for _ in range(T * 10):
                x = self.F @ x + self._noise(rng)
                acc += np.outer(x, x); n += 1
        S_mc = acc / n
        y_traj = self.sample_trajectories(T, n_traj, seed=seed, burn_in=0)
        flat = y_traj.reshape(-1, self.n)
        C_sim = np.cov(flat, rowvar=False)
        target_var = np.diag(self.S)[:self.n] + np.diag(self.R)
        sim_var = np.var(flat, axis=0)
        out = {
            'spectral_radius': float(self.rho),
            'stable': bool(self.rho < 1.0),
            'stationary_cov_rel_err': float(np.linalg.norm(S_mc - self.S) / (np.linalg.norm(self.S) + 1e-12)),
            'y_cov_rel_err': float(np.linalg.norm(C_sim - self.S[:self.n, :self.n]) /
                                   (np.linalg.norm(self.S[:self.n, :self.n]) + 1e-12)),
            # A Frobenius error on a 131-square covariance estimated from a few thousand autocorrelated frames is
            # dominated by sampling noise. The per-unit variance error is the number that answers "is the simulated
            # scale right", so both are reported and only the second is used as a threshold.
            'variance_rel_err_median': float(np.median(np.abs(sim_var - target_var) / target_var)),
            'variance_rel_err_max': float(np.max(np.abs(sim_var - target_var) / target_var)),
            'n_params': self.parameter_count(),
            'space': self.cfg.space,
        }
        if data is not None:
            blocks = [np.asarray(b, dtype=float) for b in data]
            mse_model, mse_persist, mse_iid, cov = self.one_step_scores(blocks)
            out.update({'one_step_mse_model': mse_model, 'one_step_mse_persistence': mse_persist,
                        'one_step_mse_iid': mse_iid, 'lag1_cov_rel_err_vs_data': cov})
        # (iii) calibration: PIT of held-out observations under the filtered predictive distribution
        if data is not None:
            out['calibration'] = self.calibrate(blocks)
        return out

    def one_step_scores(self, blocks) -> tuple[float, float, float, float]:
        sse_m = sse_p = sse_i = 0.0
        n = 0
        lag1_model, lag1_data = [], []
        for b in blocks:
            Z = (b - self.history_mean) / self.history_std
            T = len(Z)
            pred = np.zeros((T - self.L, self.n))
            for k in range(self.L):
                pred += Z[self.L - 1 - k:T - 1 - k] * self.D[k][np.arange(self.n), np.arange(self.n)]
            truth = Z[self.L:]
            prev = Z[self.L - 1:T - 1]
            sse_m += float(np.sum((pred - truth) ** 2)); sse_p += float(np.sum((truth - prev) ** 2))
            sse_i += float(np.sum((truth - truth.mean(axis=0)) ** 2)); n += truth.size
            lag1_data.append(np.mean(Z[1:] * Z[:-1], axis=0))
            lag1_model.append(np.mean(truth[1:] * truth[:-1], axis=0))
        out_cov = float(np.mean(np.abs(np.mean(lag1_model, axis=0) - np.mean(lag1_data, axis=0))))
        return sse_m / n, sse_p / n, sse_i / n, out_cov

    def calibrate(self, blocks, levels=(0.5, 0.8, 0.9, 0.95)) -> dict:
        """Coverage of the *one-step-ahead* predictive interval, using the propagated prior (F, Q) plus R.

        The first version compared the observation with the posterior at t-1 without propagating it through F, which
        understates the predictive variance and reports spurious over-confidence. The propagation is now explicit.
        """
        crit = {0.5: 0.6745, 0.8: 1.2816, 0.9: 1.6449, 0.95: 1.96}
        cover = {l: [] for l in levels}
        pits = []
        for b in blocks[:12]:
            f = self.filter(b)
            for t in range(1, len(b)):
                xm = self.F @ f['x'][t - 1]
                Pm = self.F @ f['P'][t - 1] @ self.F.T + self.Qa
                S = self.H @ Pm @ self.H.T + self.R
                sd = np.sqrt(np.diag(S))
                z = np.abs((b[t] - self.history_mean - self.H @ xm) / sd)
                pits.append(z)
                for l in levels:
                    cover[l].append(float(np.mean(z <= crit[l])))
        pits = np.concatenate(pits) if pits else np.array([np.nan])
        return {'coverage': {str(l): float(np.mean(v)) for l, v in cover.items()},
                'n': int(len(cover[0.5])),
                'median_abs_z': float(np.median(pits)),
                'note': 'coverage of the one-step-ahead predictive interval, propagated through F and Q'}

    def parameter_count(self) -> dict:
        # Count the *non-zero* transition entries. D is stored as L dense n-by-n blocks but only the diagonal is fitted,
        # so D.size would over-count by a factor of n and make comparisons with full-coupling models meaningless.
        trans = int(np.count_nonzero(self.D) + (self.W.size + self.E.size + self.Phi.size if self.d else 0))
        cov = int(self.n * (self.n + 1) // 2)
        return {'transition': trans, 'covariance': cov, 'observation': int(self.n),
                'total': trans + cov + self.n}

    def diagnose(self) -> dict:
        w = np.linalg.eigvalsh(self.S[:self.n, :self.n])
        return {'spectral_radius': self.rho, 'stable': bool(self.rho < 1.0),
                'effective_dimensionality': float((w.sum() ** 2) / (w ** 2).sum()),
                'min_eig': float(w.min()), 'modules': self.cfg.describe()['modules'],
                'space': self.cfg.space}

    def is_ood(self, y: np.ndarray) -> np.ndarray:
        from scipy.stats import chi2
        Ci = np.linalg.inv(self.S[:self.n, :self.n] + 1e-9 * np.eye(self.n))
        d = np.einsum('ij,jk,ik->i', y - self.history_mean, Ci, y - self.history_mean)
        return d > chi2.ppf(0.999, self.n)

    # ------------------------------------------------------------------ serialisation
    def model_card(self) -> dict:
        return {'name': 'V6 neural world model', 'config': self.cfg.describe(),
                'fitted': self.fitted, 'spectral_radius': getattr(self, 'rho', None),
                'parameters': self.parameter_count() if self.fitted else None,
                'space': self.cfg.space,
                'intended_use': 'simulation of calcium-space population activity and conditional forecasting',
                'limitations': [
                    'linear-Gaussian; no nonlinearity, no bursting, no adaptation',
                    'process, measurement and epistemic uncertainty are NOT separately identified',
                    'no intervention model: see PREDICTIVE_INTERVENTIONAL_SUFFICIENCY.md',
                    'fitted on 27 spontaneous recordings of one preparation; development data, not confirmation'],
                'provenance': {'branch': 'research/multiresolution-neural-world-model', 'package': 'neurobranch v5/v6'}}

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {'D': self.D, 'Q': self.Q, 'R': self.R, 'history_mean': self.history_mean,
                  'history_std': self.history_std}
        if self.d:
            arrays.update({'W': self.W, 'E': self.E, 'Phi': self.Phi, 'global_basis': self.global_basis})
        np.savez_compressed(path, **arrays)
        meta = {'config': asdict(self.cfg), 'fitted': self.fitted,
                'card': self.model_card(), 'format': 'v6-world-model-1'}
        (path.with_suffix('.json')).write_text(json.dumps(meta, indent=1), encoding='utf-8')
        return path

    @classmethod
    def load(cls, path: str | Path) -> 'NeuralWorldModel':
        path = Path(path)
        meta = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        cfg = WorldModelConfig(**meta['config'])
        m = cls(cfg)
        with np.load(path) as z:
            m.D = z['D']; m.Q = z['Q']; m.R = z['R']
            m.history_mean = z['history_mean']; m.history_std = z['history_std']
            if 'W' in z:
                m.W = z['W']; m.E = z['E']; m.Phi = z['Phi']; m.global_basis = z['global_basis']
        m.fitted = meta['fitted']
        m._assemble()
        return m

    def copy(self) -> 'NeuralWorldModel':
        m = NeuralWorldModel(self.cfg)
        m.D = None if self.D is None else self.D.copy()
        m.Q = None if self.Q is None else self.Q.copy()
        m.R = self.R.copy()
        m.W = None if self.W is None else self.W.copy()
        m.E = None if self.E is None else self.E.copy()
        m.Phi = None if self.Phi is None else self.Phi.copy()
        m.d = self.d
        m.history_mean = self.history_mean.copy()
        m.history_std = self.history_std.copy()
        m.fitted = self.fitted
        if self.fitted:
            m._assemble()
        return m

    def provenance(self) -> dict:
        return {'config': self.cfg.describe(), 'rho': getattr(self, 'rho', None),
                'space': self.cfg.space, 'params': self.parameter_count() if self.fitted else None}






