"""Controlled linear-Gaussian systems with analytic oracles (V7 synthetic laboratory, families S1-S10).

One generic form covers every system in the lab:

    z_{t+1} = F z_t + B u_t + w_t,      w_t ~ N(0, Qw)
    y_t     = H z_t + v_t,              v_t ~ N(0, R)

`z` is the latent state (it may itself contain a calcium-filter state), `u` is an exogenous input on named units, and an
"intervention" is a specified input sequence. The observation equation is explicit, so partial observability and
observation filtering are both expressible without special cases.

Oracles, all exact:

    S = F S F^T + Qw                                   stationary latent covariance
    Cov(z_t, y_{t-k}) = S (F^T)^k H^T                  for k >= 0
    posterior(z_t | h_t) = Gaussian with mean Cov(z,h) Cov(h)^{-1} h and covariance S - Cov(z,h) Cov(h)^{-1} Cov(h,z)
    E[y_{t+k} | h_t, u] = H [ F^k m_t + sum_j F^{k-1-j} B u_{t+j} ]
    Var[y_{t+k} | h_t, u] = H [ F^k P_t F^{kT} + sum_j F^j Qw F^{jT} ] H^T + R

Intervention semantics are declared per system and per input: an *additive external input* here. Hard clamps and
mechanism replacement are separate semantics and are represented by a modified system (a changed `F` or `B`), never by
silently reinterpreting the same input vector.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ['LinearSS', 'Family', 'FAMILIES', 'make_system', 'observational_equivalence_pair']


def lyapunov(F: np.ndarray, Q: np.ndarray, iters: int = 20000, tol: float = 1e-13) -> np.ndarray:
    S = np.eye(F.shape[0])
    for _ in range(iters):
        S_new = F @ S @ F.T + Q
        if np.max(np.abs(S_new - S)) < tol:
            return 0.5 * (S_new + S_new.T)
        S = S_new
    return 0.5 * (S + S.T)


@dataclass
class LinearSS:
    """A controlled linear-Gaussian state-space system."""

    name: str
    F: np.ndarray
    B: np.ndarray
    H: np.ndarray
    Qw: np.ndarray
    R: np.ndarray
    family: str = ''
    intervention_semantics: str = 'additive_external_input'
    note: str = ''
    L: int = 8
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def d(self) -> int:
        return self.F.shape[0]

    @property
    def m(self) -> int:
        return self.H.shape[0]

    def check(self, stable: bool = True) -> dict:
        rho = float(np.max(np.abs(np.linalg.eigvals(self.F))))
        out = {'spectral_radius': rho, 'stable': rho < 1.0, 'd': self.d, 'm': self.m,
               'controllable_rank': int(np.linalg.matrix_rank(self.B)) if self.B.size else 0}
        if stable and rho >= 1.0:
            raise ValueError(f'{self.name}: unstable with rho={rho:.4f}')
        return out

    # ------------------------------------------------------------------ stationary structure
    def stationary(self) -> np.ndarray:
        if 'S' not in self._cache:
            self._cache['S'] = lyapunov(self.F, self.Qw)
        return self._cache['S']

    def history_covariance(self) -> dict:
        """Joint moments of (z_t, h_t) with h_t = [y_t, ..., y_{t-L+1}]."""
        if 'hist' in self._cache:
            return self._cache['hist']
        S, H, m, L = self.stationary(), self.H, self.m, self.L
        Shh = np.zeros((L * m, L * m))
        Syy = H @ S @ H.T + self.R
        for a in range(L):
            for b in range(L):
                if a == b:
                    block = Syy
                else:
                    # block (a, b) is Cov(y_{t-a}, y_{t-b}); when a < b the row time is the later one, so the block is
                    # Cov(later, earlier) = H F^{b-a} S H^T without a transpose
                    k = abs(a - b)
                    cross = H @ np.linalg.matrix_power(self.F, k) @ S @ H.T
                    block = cross if a < b else cross.T
                Shh[a * m:(a + 1) * m, b * m:(b + 1) * m] = block
        # Cov(z_t, z_{t-k}) = F^k S (not S (F^T)^k: S is symmetric but F S is not)
        Szh = np.hstack([np.linalg.matrix_power(self.F, k) @ S @ H.T for k in range(L)])
        Sxz = Szh.T
        Shh = 0.5 * (Shh + Shh.T) + 1e-12 * np.eye(L * m)
        out = {'Szz': S, 'Shh': Shh, 'Szh': Szh, 'Sxz': Sxz}
        self._cache['hist'] = out
        return out

    def posterior(self, history: np.ndarray) -> dict:
        """Exact p(z_t | h_t) from the stationary joint moments."""
        hc = self.history_covariance()
        h = np.asarray(history, dtype=float).reshape(-1)
        if h.size != self.L * self.m:
            raise ValueError(f'history must have {self.L * self.m} entries, got {h.size}')
        K = hc['Szh'] @ np.linalg.inv(hc['Shh'])
        mean = K @ h
        cov = hc['Szz'] - K @ hc['Sxz']
        return {'mean': mean, 'cov': 0.5 * (cov + cov.T), 'gain': K}

    def predictive(self, history: np.ndarray, k: int = 1, inputs: np.ndarray | None = None) -> dict:
        """Exact p(y_{t+k} | h_t, u_{t..t+k-1}) under an additive-input intervention."""
        post = self.posterior(history)
        F, H, Qw = self.F, self.H, self.Qw
        mean = np.linalg.matrix_power(F, k) @ post['mean']
        if inputs is not None and self.B.size:
            u = np.asarray(inputs, dtype=float).reshape(k, -1) if np.ndim(inputs) > 1 else np.asarray(inputs).reshape(1, -1)
            for j in range(min(k, len(u))):
                mean = mean + np.linalg.matrix_power(F, k - 1 - j) @ (self.B @ u[j])
        P = np.linalg.matrix_power(F, k) @ post['cov'] @ np.linalg.matrix_power(F.T, k)
        for j in range(k):
            P = P + np.linalg.matrix_power(F, j) @ Qw @ np.linalg.matrix_power(F.T, j)
        cov = H @ P @ H.T + self.R
        return {'mean': H @ mean, 'cov': 0.5 * (cov + cov.T)}

    def impulse_response(self, k: int = 10) -> np.ndarray:
        """Response of y to a unit impulse: H F^{j-1} B for j = 1..k."""
        return np.stack([self.H @ np.linalg.matrix_power(self.F, j - 1) @ self.B for j in range(1, k + 1)])

    # ------------------------------------------------------------------ simulation
    def simulate(self, T: int, u: np.ndarray | None = None, seed: int = 0, burn_in: int = 100,
                 z0: np.ndarray | None = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        Lq = np.linalg.cholesky(self.Qw + 1e-12 * np.eye(self.d))
        Lr = np.linalg.cholesky(self.R + 1e-12 * np.eye(self.m))
        z = rng.standard_normal(self.d) if z0 is None else z0.copy()
        for _ in range(burn_in):
            z = self.F @ z + Lq @ rng.standard_normal(self.d)
        Y = np.empty((T, self.m))
        for t in range(T):
            # y_t = H z_t + v_t, then z_{t+1} = F z_t + B u_t + w_t: the observation uses the state at the same index,
            # as the model and the oracle do
            Y[t] = self.H @ z + Lr @ rng.standard_normal(self.m)
            z = self.F @ z
            if u is not None and self.B.size:
                z = z + self.B @ np.asarray(u[t], dtype=float)
            z = z + Lq @ rng.standard_normal(self.d)
        return Y

    def with_matrices(self, **kw) -> 'LinearSS':
        """Return a copy with replaced matrices: mechanism replacement and parameter changes live here, not in inputs."""
        params = dict(name=self.name, F=self.F, B=self.B, H=self.H, Qw=self.Qw, R=self.R, family=self.family,
                      intervention_semantics=self.intervention_semantics, note=self.note, L=self.L)
        params.update(kw)
        return LinearSS(**params)


# ---------------------------------------------------------------------------- families
@dataclass
class Family:
    """A named family with a parameterised draw: one configuration per seed."""

    name: str
    build: object
    description: str
    intervention_semantics: str = 'additive_external_input'
    dev: bool = True


def _obs_filter_state(Gamma, D, A, n, m) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Augment a latent system with a calcium-like observation filter c_{t+1} = Gamma c_t + D s_{t+1}."""
    d, q = A.shape[0], Gamma.shape[0]
    F = np.zeros((d + q, d + q))
    F[:d, :d] = A
    F[d:, :d] = D @ A
    F[d:, d:] = Gamma
    return F, d, q, None


def s1_independent(seed: int = 0, n: int = 4) -> LinearSS:
    rng = np.random.default_rng(seed)
    A = np.diag(rng.uniform(0.3, 0.8, n))
    C = np.eye(n)
    Q = np.eye(n) * 0.05
    return LinearSS('S1', A, np.zeros((n, 0)), C, Q, np.eye(n) * 0.05, 'S1', note='independent local dynamics')


def s2_coupled(seed: int = 0, n: int = 5, density: float = 0.5) -> LinearSS:
    rng = np.random.default_rng(seed)
    A = rng.uniform(-0.3, 0.3, (n, n)) * (rng.random((n, n)) < density)
    np.fill_diagonal(A, rng.uniform(0.4, 0.7, n))
    A = 0.9 * A / max(abs(np.linalg.eigvals(A)))
    B = np.zeros((n, 1)); B[0, 0] = 1.0
    return LinearSS('S2', A, B, np.eye(n), np.eye(n) * 0.05, np.eye(n) * 0.05, 'S2', note='coupled population')


def s3_low_rank(seed: int = 0, n: int = 6, rank: int = 2) -> LinearSS:
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((n, rank)); V = rng.standard_normal((rank, n)) * 0.3
    A = np.eye(n) * 0.5 + U @ V / n
    A = 0.9 * A / max(abs(np.linalg.eigvals(A)))
    B = np.zeros((n, 1)); B[0, 0] = 1.0
    return LinearSS('S3', A, B, np.eye(n), np.eye(n) * 0.04, np.eye(n) * 0.05, 'S3', note='low-rank shared latent')


def s4_hidden_driver(seed: int = 0, n: int = 5) -> LinearSS:
    """One strong driver that is never observed."""
    rng = np.random.default_rng(seed)
    A = np.eye(n) * 0.5
    A[:n - 1, n - 1] = rng.uniform(0.25, 0.45, n - 1)
    A[n - 1, n - 1] = 0.9
    C = np.eye(n)[:n - 1]
    B = np.zeros((n, 1)); B[n - 1, 0] = 1.0
    return LinearSS('S4', A, B, C, np.eye(n) * 0.04, np.eye(n - 1) * 0.05, 'S4', note='hidden common driver')


def s5_partial(seed: int = 0, n: int = 5) -> LinearSS:
    base = s2_coupled(seed, n)
    keep = [0, 2, 4]
    return LinearSS('S5', base.F, base.B, base.H[keep], base.Qw, base.R[keep][:, keep], 'S5',
                    note='partially observed coupled population')


def s6_equivalent(seed: int = 0, n: int = 4) -> tuple[LinearSS, LinearSS]:
    """Two systems with identical spontaneous dynamics and different input operators (observation-equivalent pair)."""
    rng = np.random.default_rng(seed)
    A = rng.uniform(-0.2, 0.2, (n, n)); np.fill_diagonal(A, 0.6)
    A = 0.85 * A / max(abs(np.linalg.eigvals(A)))
    C = np.eye(n)
    B1 = np.zeros((n, 1)); B1[0, 0] = 1.0
    B2 = np.zeros((n, 1)); B2[2, 0] = 1.0
    a = LinearSS('S6a', A, B1, C, np.eye(n) * 0.05, np.eye(n) * 0.05, 'S6')
    b = LinearSS('S6b', A, B2, C, np.eye(n) * 0.05, np.eye(n) * 0.05, 'S6')
    return a, b


def s7_timescales(seed: int = 0) -> LinearSS:
    A = np.diag([0.97, 0.85, 0.4, 0.3])
    A[2, 0] = 0.2
    B = np.zeros((4, 1)); B[0, 0] = 1.0
    return LinearSS('S7', A, B, np.eye(4), np.diag([0.02, 0.05, 0.1, 0.2]), np.eye(4) * 0.05, 'S7',
                    note='slow and fast timescales')


def s8_same_dynamics_different_b(seed: int = 0, n: int = 5) -> tuple[LinearSS, LinearSS]:
    """Identical A, C, Q, R; B differs. The observational law is identical by construction."""
    rng = np.random.default_rng(seed)
    A = rng.uniform(-0.2, 0.25, (n, n)); np.fill_diagonal(A, rng.uniform(0.5, 0.7, n))
    A = 0.9 * A / max(abs(np.linalg.eigvals(A)))
    C = rng.standard_normal((3, n))
    B1 = np.zeros((n, 1)); B1[1, 0] = 1.0
    B2 = np.zeros((n, 1)); B2[3, 0] = 1.0
    a = LinearSS('S8a', A, B1, C, np.eye(n) * 0.04, np.eye(3) * 0.05, 'S8')
    b = LinearSS('S8b', A, B2, C, np.eye(n) * 0.04, np.eye(3) * 0.05, 'S8')
    return a, b


def s9_state_dependent(seed: int = 0, n: int = 4) -> LinearSS:
    """A linear *approximation* of state-dependent input gain, delivered as a declared mechanism change.

    The true nonlinear system is s_{t+1} = A s_t + (B + kappa * s_t[0]) u_t + e. Here the lab provides the linear system
    used for the "mechanism replacement" comparison and flags that the nonlinear evaluation lives in Phase 1's extension.
    """
    rng = np.random.default_rng(seed)
    A = rng.uniform(-0.2, 0.2, (n, n)); np.fill_diagonal(A, 0.55)
    A = 0.9 * A / max(abs(np.linalg.eigvals(A)))
    B = np.zeros((n, 1)); B[0, 0] = 1.0
    return LinearSS('S9', A, B, np.eye(n), np.eye(n) * 0.04, np.eye(n) * 0.05, 'S9',
                    note='linear surrogate for state-dependent input gain; nonlinear version evaluated separately')


def s10_calcium(seed: int = 0, n: int = 4, tau: float = 0.8) -> LinearSS:
    rng = np.random.default_rng(seed)
    A = rng.uniform(-0.2, 0.2, (n, n)); np.fill_diagonal(A, 0.6)
    A = 0.9 * A / max(abs(np.linalg.eigvals(A)))
    Gamma = np.eye(n) * tau
    D = np.eye(n) * (1 - tau)
    F = np.zeros((2 * n, 2 * n))
    F[:n, :n] = A
    F[n:, :n] = D @ A
    F[n:, n:] = Gamma
    Q = np.zeros((2 * n, 2 * n))
    Q[:n, :n] = np.eye(n) * 0.04
    Q[n:, n:] = D @ np.eye(n) * 0.04 @ D.T
    Q[:n, n:] = np.eye(n) * 0.04 @ D.T
    Q[n:, :n] = D @ np.eye(n) * 0.04
    B = np.zeros((2 * n, 1)); B[0, 0] = 1.0
    H = np.zeros((n, 2 * n)); H[:, n:] = np.eye(n)
    return LinearSS('S10', F, B, H, Q, np.eye(n) * 0.05, 'S10', note='calcium-filter ambiguity')


FAMILIES = {
    'S1': Family('S1', s1_independent, 'independent local dynamics', dev=True),
    'S2': Family('S2', s2_coupled, 'coupled population dynamics', dev=True),
    'S3': Family('S3', s3_low_rank, 'low-rank shared latent dynamics', dev=True),
    'S4': Family('S4', s4_hidden_driver, 'hidden common driver', dev=False),
    'S5': Family('S5', s5_partial, 'partially observed population', dev=True),
    'S6': Family('S6', s6_equivalent, 'observationally equivalent, different intervention response', dev=True),
    'S7': Family('S7', s7_timescales, 'slow and fast timescales', dev=False),
    'S8': Family('S8', s8_same_dynamics_different_b, 'identical spontaneous dynamics, different B', dev=True),
    'S9': Family('S9', s9_state_dependent, 'state-dependent intervention effects', dev=False),
    'S10': Family('S10', s10_calcium, 'calcium-filter ambiguity', dev=False),
}


def make_system(family: str, seed: int = 0):
    """Build a family member. S6 and S8 return a pair; the rest return a single system."""
    f = FAMILIES[family]
    return f.build(seed)


def observational_equivalence_pair(family: str = 'S8', seed: int = 0):
    """Return (a, b) whose observational laws coincide exactly and whose input operators differ."""
    return make_system(family, seed)
