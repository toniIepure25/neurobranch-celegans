"""Genuinely state-dependent controlled systems (S11) and their time-varying analytic oracle.

The V7 laboratory's S9 is a *linear surrogate* for state-dependent gain; this module supplies the nonlinear object the
programme actually needed:

    s_{t+1} = A s_t + B0 u_t + u_t B1 s_t + w_t,      w_t ~ N(0, Qw)
    y_t     = C s_t + v_t,                            v_t ~ N(0, R)

For a fixed permitted control sequence, `F_t = A + u_t B1` is known, so the system is conditionally linear-Gaussian and
an exact predictive law exists. The oracle conditions on exactly the permitted information: the L-frame observation
window, the known past input sequence, and the prior implied by the record's stationary passive start. It never uses the
true state, a future observation, or knowledge of an unobserved modifier.

Two registrations, deliberately not conflated:

* `S11a` — an **unobservable effect modifier** `h_t`: its column in `C` is zero and it is not coupled to the observed
  states through `A`, so no permitted observation identifies it. Passive histories with different `h` are identical in
  law but have different intervention responses; the oracle's response distribution is broad because of it. This is
  observation-induced ambiguity, not representation loss.
* `S11b` — an **observable effect modifier** `z_t`: it is an observed coordinate, it is dynamically irrelevant under
  passive input (`A_zz = 0`, no coupling to the observed block), so it does not improve spontaneous prediction, but it
  multiplies the input and therefore changes the intervention response at the decision time. A representation selected
  only for observational prediction discards it; that is the representation-induced loss the S11 design can measure.

Supersession S3 in `SUPERSESSIONS_7B.md` is respected: the earlier `y = s1**2` diagnostic is not reused here and the
S11b mechanism is not described as evidence for the failed H2 hypothesis.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ['BilinearSS', 's11_hidden_modifier', 's11_observable_modifier', 'S11_FAMILIES',
           'make_s11', 'conditional_monte_carlo', 'ensemble_selfcheck']


def _stable_random_A(rng: np.random.Generator, n: int, rho: float = 0.9) -> np.ndarray:
    A = rng.uniform(-0.25, 0.25, (n, n))
    np.fill_diagonal(A, rng.uniform(0.45, 0.75, n))
    return rho * A / max(abs(np.linalg.eigvals(A)))


@dataclass
class BilinearSS:
    """A bilinear controlled system with scalar input and an exact conditional oracle."""

    name: str
    A: np.ndarray
    B0: np.ndarray
    B1: np.ndarray
    C: np.ndarray
    Qw: np.ndarray
    R: np.ndarray
    family: str = 'S11'
    note: str = ''
    L: int = 8
    input_limit: float = 3.0
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def d(self) -> int:
        return self.A.shape[0]

    @property
    def m(self) -> int:
        return self.C.shape[0]

    # ------------------------------------------------------------------ structure
    def F_at(self, u: float) -> np.ndarray:
        return self.A + float(u) * self.B1

    def check(self) -> dict:
        worst = 0.0
        grid = np.linspace(-self.input_limit, self.input_limit, 121)
        for u in grid:
            worst = max(worst, float(np.max(np.abs(np.linalg.eigvals(self.F_at(u))))))
        if worst >= 1.0:
            raise ValueError(f'{self.name}: unstable for a permitted input (max spectral radius {worst:.4f})')
        return {'max_spectral_radius': worst, 'input_limit': self.input_limit, 'd': self.d, 'm': self.m}

    def stationary(self) -> np.ndarray:
        """Stationary covariance of the *passive* system (u = 0)."""
        if 'S' not in self._cache:
            S = np.eye(self.d)
            for _ in range(20000):
                Sn = self.A @ S @ self.A.T + self.Qw
                if np.max(np.abs(Sn - S)) < 1e-13:
                    S = Sn
                    break
                S = Sn
            self._cache['S'] = 0.5 * (S + S.T)
        return self._cache['S']

    # ------------------------------------------------------------------ simulation
    def simulate(self, T: int, u: np.ndarray | None = None, seed: int = 0, burn_in: int = 100,
                 z0: np.ndarray | None = None) -> np.ndarray:
        """Simulate y_0..y_{T-1}. The burn-in is passive, so s_0 has the stationary passive law."""
        rng = np.random.default_rng(seed)
        uu = np.zeros(T) if u is None else np.asarray(u, dtype=float).reshape(-1)
        if uu.size != T:
            raise ValueError(f'u must have length {T}, got {uu.size}')
        Lq = np.linalg.cholesky(self.Qw + 1e-12 * np.eye(self.d))
        Lr = np.linalg.cholesky(self.R + 1e-12 * np.eye(self.m))
        z = rng.standard_normal(self.d) if z0 is None else np.asarray(z0, dtype=float).copy()
        for _ in range(burn_in):
            z = self.A @ z + Lq @ rng.standard_normal(self.d)
        Y = np.empty((T, self.m))
        for t in range(T):
            Y[t] = self.C @ z + Lr @ rng.standard_normal(self.m)
            F = self.F_at(uu[t])
            z = F @ z + self.B0[:, 0] * uu[t] + Lq @ rng.standard_normal(self.d)
        return Y

    def deterministic_state(self, U: np.ndarray, j: int) -> np.ndarray:
        """Mean state at time j given the input history and a zero initial mean at time 0."""
        U = np.asarray(U, dtype=float).reshape(-1)
        m = np.zeros(self.d)
        for s in range(j):
            m = self.F_at(U[s]) @ m + self.B0[:, 0] * U[s]
        return m

    # ------------------------------------------------------------------ oracle
    def prior_sequence(self, U: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Exact (m_j, P_j) of s_j given inputs u_0..u_{j-1} and a stationary passive state at time 0.

        The simulator burns in passively, so this prior is exact for the generated record, not an approximation. It uses
        only the known input sequence and the declared passive start; no observation is used.
        """
        U = np.asarray(U, dtype=float).reshape(-1)
        T = U.size
        m = np.zeros(self.d)
        P = self.stationary().copy()
        out = [(m.copy(), P.copy())]
        for j in range(T):
            F = self.F_at(U[j])
            m = F @ m + self.B0[:, 0] * U[j]
            P = F @ P @ F.T + self.Qw
            out.append((m.copy(), 0.5 * (P + P.T)))
        return out

    def _window_moments(self, m0: np.ndarray, P0: np.ndarray, U: np.ndarray, t0: int,
                        L: int) -> tuple[np.ndarray, np.ndarray]:
        """Joint mean and covariance of [s_{t0+L-1}; y_{t0}; ...; y_{t0+L-1}] given the window-start prior."""
        d, m = self.d, self.m
        # propagate means and transition products
        Phi = [np.eye(d)]
        means = [m0.copy()]
        for j in range(1, L):
            F = self.F_at(U[t0 + j - 1])
            Phi.append(F @ Phi[-1])
            means.append(F @ means[-1] + self.B0[:, 0] * U[t0 + j - 1])
        # transfer[j][i] = F_{j-1} ... F_{i+1} for i < j; transfer[j][j-1] = I
        transfer = [[None] * (L - 1) for _ in range(L)]
        for j in range(1, L):
            transfer[j][j - 1] = np.eye(d)
            for i in range(j - 2, -1, -1):
                # transfer[j][i] = F_{j-1} ... F_{i+1}; multiplying the previous *row* keeps the order right
                transfer[j][i] = self.F_at(U[t0 + j - 1]) @ transfer[j - 1][i]

        n_xi = d + (L - 1) * d + L * m
        Mx = []
        for j in range(L):
            M = np.zeros((d, n_xi))
            M[:, :d] = Phi[j]
            for i in range(j):
                M[:, d + i * d:d + (i + 1) * d] = transfer[j][i]
            Mx.append(M)
        Mys = []
        for j in range(L):
            My = np.zeros((m, n_xi))
            My[:, :] = self.C @ Mx[j]
            My[:, d + (L - 1) * d + j * m:d + (L - 1) * d + (j + 1) * m] = np.eye(m)
            Mys.append(My)
        Mall = np.vstack([Mx[L - 1]] + Mys)
        Sxi = np.zeros((n_xi, n_xi))
        Sxi[:d, :d] = P0
        for i in range(L - 1):
            Sxi[d + i * d:d + (i + 1) * d, d + i * d:d + (i + 1) * d] = self.Qw
        off = d + (L - 1) * d
        for j in range(L):
            Sxi[off + j * m:off + (j + 1) * m, off + j * m:off + (j + 1) * m] = self.R
        Cov = Mall @ Sxi @ Mall.T
        mean = np.concatenate([means[L - 1]] + [self.C @ means[j] for j in range(L)])
        return mean, 0.5 * (Cov + Cov.T)

    def posterior(self, history: np.ndarray, prior: tuple[np.ndarray, np.ndarray],
                  U: np.ndarray, t: int) -> dict:
        """Exact p(s_t | L-frame history, known past inputs) for the bilinear system.

        `history` follows the lab convention: [y_t, y_{t-1}, ..., y_{t-L+1}] flattened. `prior` is the window-start
        prior (m_{t-L+1}, P_{t-L+1}); `U` is the full input record and `t` the decision time.
        """
        L, m = min(self.L, len(np.asarray(history).reshape(-1)) // self.m), self.m
        y = np.asarray(history, dtype=float).reshape(L, m)[::-1]  # chronological
        t0 = t - L + 1
        if t0 < 0:
            raise ValueError('history window starts before time 0')
        mean, Cov = self._window_moments(prior[0], prior[1], U, t0, L)
        idx = 0
        Czz = Cov[idx:idx + self.d, idx:idx + self.d]
        Czy = Cov[idx:idx + self.d, self.d:]
        Cyy = Cov[self.d:, self.d:] + 1e-10 * np.eye(L * m)
        Cyz = Cov[self.d:, idx:idx + self.d]
        K = Czy @ np.linalg.inv(Cyy)
        resid = y.reshape(-1) - mean[self.d:]
        post_mean = mean[idx:idx + self.d] + K @ resid
        post_cov = Czz - K @ Cyz
        post_cov = 0.5 * (post_cov + post_cov.T)
        return {'mean': post_mean, 'cov': post_cov, 'gain': K, 'window_mean': mean[self.d:].reshape(L, m),
                'window_cov': Cyy}

    def predictive_from_posterior(self, post: dict, future_u: np.ndarray, K: int) -> dict:
        """Exact predictive law of y_{t+1..t+K} given p(s_t) and the future input sequence."""
        seq = np.asarray(future_u, dtype=float).reshape(-1)
        if seq.size < K:
            seq = np.concatenate([seq, np.zeros(K - seq.size)])
        mean = post['mean'].copy()
        cov = post['cov'].copy()
        means, covs = [], []
        for k in range(K):
            F = self.F_at(seq[k])
            mean = F @ mean + self.B0[:, 0] * seq[k]
            cov = F @ cov @ F.T + self.Qw
            cov = 0.5 * (cov + cov.T)
            means.append(self.C @ mean)
            covs.append(self.C @ cov @ self.C.T + self.R)
        return {'mean': np.array(means), 'cov': np.array(covs)}

    def predict(self, history: np.ndarray, U: np.ndarray, t: int, future_u: np.ndarray, K: int,
                prior: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
        """Convenience: posterior at t from the window, then the exact future predictive law."""
        if prior is None:
            prior = self.prior_sequence(U[:t + 1])[t - self.L + 1]
        post = self.posterior(history, prior, U, t)
        out = self.predictive_from_posterior(post, future_u, K)
        out['posterior'] = post
        return out

    def response_mean(self, post: dict, u: float) -> np.ndarray:
        """E[y_{t+1} | history] under input u: C[(A+uB1) m_t + B0 u]."""
        return self.C @ (self.F_at(u) @ post['mean'] + self.B0[:, 0] * u)

    def response_cov(self, post: dict, u: float) -> np.ndarray:
        F = self.F_at(u)
        return self.C @ (F @ post['cov'] @ F.T + self.Qw) @ self.C.T + self.R


# ---------------------------------------------------------------------------- registrations
def s11_hidden_modifier(seed: int = 0, rho_h: float = 0.99, sigma_h: float = 0.6) -> BilinearSS:
    """S11a: an unobservable, slowly varying effect modifier.

    The modifier column is absent from `C` and is not coupled into the observed block by `A`; under passive input it has
    no effect on any observed law. It multiplies the input, so two trajectories with identical observations can have
    different responses to the same future input.
    """
    rng = np.random.default_rng(seed)
    A_x = _stable_random_A(rng, 3)
    A = np.zeros((4, 4))
    A[:3, :3] = A_x
    A[3, 3] = rho_h
    C = np.zeros((3, 4))
    C[:, :3] = np.eye(3)
    B0 = np.zeros((4, 1)); B0[0, 0] = 1.0
    B1 = np.zeros((4, 4))
    B1[:3, 3] = np.array([0.8, -0.55, 0.35]) * rng.uniform(0.9, 1.1, 3)
    # no direct observed-state self-gain: it would make A + u B1 unstable at the permitted input limit. The state
    # dependence is carried by the modifier and remains genuine.
    Qw = np.zeros((4, 4))
    Qw[:3, :3] = np.eye(3) * 0.04
    Qw[3, 3] = sigma_h ** 2 * (1 - rho_h ** 2)
    return BilinearSS('S11a', A, B0, B1, C, Qw, np.eye(3) * 0.05, 'S11a',
                      note='unobservable effect modifier; observation-induced response ambiguity')


def s11_observable_modifier(seed: int = 0, sigma_z: float = 0.7) -> BilinearSS:
    """S11b: an observable modifier that is dynamically irrelevant but changes the intervention response.

    `z_t` is observed, has no persistence (`A_zz = 0`) and no coupling into the observed block, so it cannot improve
    spontaneous prediction of y_{t+1}. It multiplies u_t, so the response to an input at t depends on z_t, which is in
    the permitted history. A representation that keeps only observationally predictive directions discards z.
    """
    rng = np.random.default_rng(seed)
    A_x = _stable_random_A(rng, 3)
    A = np.zeros((4, 4))
    A[:3, :3] = A_x
    C = np.eye(4)
    B0 = np.zeros((4, 1)); B0[0, 0] = 1.0
    B1 = np.zeros((4, 4))
    B1[:3, 3] = np.array([0.9, -0.6, 0.4]) * rng.uniform(0.9, 1.1, 3)
    Qw = np.zeros((4, 4))
    Qw[:3, :3] = np.eye(3) * 0.04
    Qw[3, 3] = sigma_z ** 2
    return BilinearSS('S11b', A, B0, B1, C, Qw, np.eye(4) * 0.05, 'S11b',
                      note='observable effect modifier irrelevant under passive input; representation-loss test')


S11_FAMILIES = {
    'S11a': s11_hidden_modifier,
    'S11b': s11_observable_modifier,
}


def make_s11(family: str = 'S11a', seed: int = 0) -> BilinearSS:
    return S11_FAMILIES[family](seed)


# ---------------------------------------------------------------------------- validation helpers
def conditional_monte_carlo(system: BilinearSS, history: np.ndarray, U: np.ndarray, t: int,
                            future_u: np.ndarray, K: int, n: int = 4000, seed: int = 0) -> dict:
    """Independent check of the analytic predictive law by propagating posterior draws.

    Draws s_t from the analytic posterior, then propagates the *nonlinear* update with the same future inputs and fresh
    process noise. This uses only the posterior object, not the analytic predictive formula.
    """
    rng = np.random.default_rng(seed)
    prior = system.prior_sequence(U[:t + 1])[t - system.L + 1]
    post = system.posterior(history, prior, U, t)
    Lq = np.linalg.cholesky(system.Qw + 1e-12 * np.eye(system.d))
    Lr = np.linalg.cholesky(system.R + 1e-12 * np.eye(system.m))
    draws = rng.multivariate_normal(post['mean'], post['cov'] + 1e-12 * np.eye(system.d), size=n)
    seq = np.asarray(future_u, dtype=float).reshape(-1)
    ys = np.empty((n, K, system.m))
    for i in range(n):
        s = draws[i]
        for k in range(K):
            u = seq[k] if k < seq.size else 0.0
            s = system.F_at(u) @ s + system.B0[:, 0] * u + Lq @ rng.standard_normal(system.d)
            ys[i, k] = system.C @ s + Lr @ rng.standard_normal(system.m)
    analytic = system.predictive_from_posterior(post, seq, K)
    emp_mean = ys.mean(0)
    emp_cov = np.array([np.cov(ys[:, k, :].T) for k in range(K)])
    # standardised mean error: (analytic - empirical) in analytic sd units, averaged over horizons and outputs
    sd = np.sqrt(np.array([np.diag(c) for c in analytic['cov']]))
    mean_err = np.abs(analytic['mean'] - emp_mean) / np.maximum(sd, 1e-9)
    trace_ratio = np.array([np.trace(analytic['cov'][k]) / max(np.trace(emp_cov[k]), 1e-12) for k in range(K)])
    return {'mean_standardised_error': float(mean_err.mean()), 'max_standardised_error': float(mean_err.max()),
            'trace_ratio': trace_ratio.tolist(), 'n': n}


def ensemble_selfcheck(system: BilinearSS, T: int = 400, n_traj: int = 40, seed0: int = 500,
                       K: int = 1, input_scale: float = 1.0) -> dict:
    """Ensemble ratio E[predicted variance] / E[realised squared error] over independent trajectories."""
    ratios = []
    for i in range(n_traj):
        rng = np.random.default_rng(seed0 + i)
        U = rng.standard_normal(T) * input_scale
        Y = system.simulate(T, U, seed=seed0 + 1000 + i)
        priors = system.prior_sequence(U)
        num = den = 0.0
        for t in range(system.L - 1, T - K):
            hist = Y[t - system.L + 1:t + 1][::-1].reshape(-1)
            out = system.predict(hist, U, t, U[t:t + K], K, prior=priors[t - system.L + 1])
            num += np.trace(out['cov'][K - 1])
            den += np.sum((out['mean'][K - 1] - Y[t + K]) ** 2)
        ratios.append(num / max(den, 1e-12))
    ratios = np.array(ratios)
    return {'mean_ratio': float(ratios.mean()), 'se': float(ratios.std(ddof=1) / np.sqrt(len(ratios))),
            'sd': float(ratios.std(ddof=1)), 'n_traj': n_traj}
