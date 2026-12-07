"""Predictive versus interventional sufficiency: an exactly solvable framework.

Every system here is linear-Gaussian, which buys analytic oracles: the stationary augmented covariance, the exact
predictive law given any linear representation of the history, the exact post-intervention predictive law, and therefore
exact expected log scores and MSEs with no training, no test set and no Monte Carlo error.

The point is not that these systems are realistic. It is that sufficiency claims can be *checked* against a ground truth
instead of being asserted, and that the failure mode the review worries about — a representation that is sufficient for
prediction and insufficient for intervention — can be constructed and measured.

Notation. The augmented state is

    s_t = [x_t, y_t, y_{t-1}, ..., y_{t-L+1}],      s_{t+1} = F s_t + w_t,   w_t ~ N(0, W)

with y_t = C x_t + v_t, so y_t = H s_t and the history h_t = G s_t. For a linear representation z = M h:

    Cov(y_{t+1}, h_t) = H F S G^T,     Cov(h_t) = G S G^T
    E[y_{t+1} | z] = Cov(y_{t+1}, z) Cov(z)^{-1} z
    Var[y_{t+1} | z] = Cov(y_{t+1}) - Cov(y_{t+1}, z) Cov(z)^{-1} Cov(z, y_{t+1})

with S the stationary covariance solving S = F S F^T + W. All expectations are under the true law, so the scores below are
exact rather than estimated.

Log-score decomposition. With the true conditional given z as the predictor, the approximation term vanishes and

    E[log p(y_{t+1} | h_t)] - E[log p(y_{t+1} | z)] = I(Y_{t+1} ; history | z) >= 0

exactly. The same identity holds under an intervention law p_do, evaluated separately. The two gaps are not additive for a
non-log score, so total-variation distances are reported as raw differences with no decomposition.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ['System', 'Representation', 'build_representations', 'sufficiency_table', 'SYSTEMS']


def _lyapunov(F: np.ndarray, W: np.ndarray, iters: int = 20000, tol: float = 1e-13) -> np.ndarray:
    S = np.eye(F.shape[0])
    for _ in range(iters):
        S_new = F @ S @ F.T + W
        if np.max(np.abs(S_new - S)) < tol:
            return 0.5 * (S_new + S_new.T)
        S = S_new
    return 0.5 * (S + S.T)


@dataclass
class System:
    """A linear-Gaussian system with a perfect-intervention operator."""

    name: str
    A: np.ndarray
    C: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    target: int
    note: str = ''
    L: int = 8
    _aug_cache: dict = field(default_factory=dict, repr=False)

    @property
    def n_x(self) -> int:
        return self.A.shape[0]

    @property
    def n_y(self) -> int:
        return self.C.shape[0]

    def do(self, unit: int, value: float = 0.0) -> 'System':
        """Perfect intervention on latent unit `unit`: its equation becomes a constant, its noise is removed.

        The intervention acts from the next step onwards; the observed history is generated under the observational law,
        which is the correct conditioning for an intervention applied after the history.
        """
        A = self.A.copy()
        Q = self.Q.copy()
        A[unit, :] = 0.0
        Q[unit, :] = 0.0
        Q[:, unit] = 0.0
        return System(name=f'{self.name}|do({unit})', A=A, C=self.C, Q=Q, R=self.R, target=self.target,
                      note=f'perfect intervention on latent unit {unit}', L=self.L,
                      _aug_cache={'do_unit': unit, 'do_value': value})

    # ---------------------------------------------------------------- augmented state
    def augment(self) -> dict:
        if 'F' in self._aug_cache:
            return self._aug_cache
        n, m, L = self.n_x, self.n_y, self.L
        dim = n + L * m
        F = np.zeros((dim, dim))
        F[:n, :n] = self.A
        F[n:n + m, :n] = self.C @ self.A
        for k in range(1, L):
            F[n + k * m:n + (k + 1) * m, n + (k - 1) * m:n + k * m] = np.eye(m)
        W = np.zeros((dim, dim))
        W[:n, :n] = self.Q
        W[n:n + m, n:n + m] = self.C @ self.Q @ self.C.T + self.R
        W[:n, n:n + m] = self.Q @ self.C.T
        W[n:n + m, :n] = self.C @ self.Q
        S = _lyapunov(F, W)
        H = np.zeros((m, dim)); H[:, n:n + m] = np.eye(m)
        G = np.zeros((L * m, dim)); G[:, n:] = np.eye(L * m)
        self._aug_cache.update({'F': F, 'W': W, 'S': S, 'H': H, 'G': G, 'dim': dim})
        return self._aug_cache

    @property
    def F(self) -> np.ndarray:
        return self.augment()['F']

    @property
    def S(self) -> np.ndarray:
        return self.augment()['S']

    # ---------------------------------------------------------------- predictive laws
    def predictive(self, M: np.ndarray | None = None, do: 'System | None' = None) -> dict:
        """Exact predictive law of y_{t+1} given z = M h_t, optionally under an intervention applied after h_t."""
        aug = self.augment()
        F = aug['F'] if do is None else do.augment()['F']
        H, G, S = aug['H'], aug['G'], aug['S']
        m = self.n_y
        M = np.eye(G.shape[0]) if M is None else np.atleast_2d(M)
        Cyy = H @ S @ H.T
        Chy = H @ F @ S @ G.T
        Chh = G @ S @ G.T
        Czy = Chy @ M.T
        Cyz = Czy.T
        Czz = M @ Chh @ M.T + 1e-12 * np.eye(M.shape[0])
        W = np.linalg.solve(Czz, Czy.T)          # (dim_z, m)
        Sigma = Cyy - Czy @ W
        return {'mean_map': W.T.copy(), 'cov': 0.5 * (Sigma + Sigma.T), 'Cyy': Cyy, 'Czz': Czz,
                'Czy': Czy, 'M': M, 'dim_z': M.shape[0]}


@dataclass
class Representation:
    name: str
    M: np.ndarray
    note: str = ''
    family: str = 'unspecified'

    def __post_init__(self):
        self.M = np.atleast_2d(self.M)
        if self.M.shape[0] > self.M.shape[1]:
            self.M = self.M.T

    @property
    def dim_z(self) -> int:
        return int(self.M.shape[0])


def _gauss_log_score(pred: dict) -> float:
    """Exact E[log N(y_{t+1}; W z, Sigma)] under the true law."""
    Sigma = pred['cov']
    resid = pred['Cyy'] - pred['Czy'] @ pred['mean_map'].T
    sign, logdet = np.linalg.slogdet(2 * np.pi * Sigma)
    return float(-0.5 * (logdet + np.trace(np.linalg.solve(Sigma, resid))))


def _mse(pred: dict) -> float:
    resid = pred['Cyy'] - pred['Czy'] @ pred['mean_map'].T
    return float(np.trace(resid))


def _tv(pred: dict, ref: dict) -> float:
    """Marginal TV-style distance between two predictive Gaussians, averaged over units; no additivity assumed."""
    v1 = np.diag(pred['cov']); v2 = np.diag(ref['cov'])
    tv = np.abs(v1 - v2) / (v1 + v2 + 1e-12)
    return float(np.mean(tv))


def build_representations(system: System, k: int = 4) -> list[Representation]:
    aug = system.augment()
    G, S, H = aug['G'], aug['S'], aug['H']
    Chh = G @ S @ G.T
    Chy = (H @ aug['F'] @ S @ G.T).T          # Cov(h_t, y_{t+1}), shape (dim_h, n_y)
    m = system.n_y
    reps = [Representation('full_history', np.eye(G.shape[0]), 'all L frames of all observed units', 'reference')]

    idx = [lag * m + system.target for lag in range(system.L)]
    Ml = np.zeros((len(idx), G.shape[0])); Ml[np.arange(len(idx)), idx] = 1.0
    reps.append(Representation('local_lags', Ml, "the target's own L lags", 'local'))

    ev, V = np.linalg.eigh(Chh + 1e-12 * np.eye(Chh.shape[0]))
    reps.append(Representation(f'pca_{k}', V[:, ::-1][:, :k].T, 'top variance directions', 'variance'))

    Wh = V @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-12))) @ V.T
    U, _, _ = np.linalg.svd(Wh @ Chy, full_matrices=False)
    reps.append(Representation(f'rrr_{k}', (Wh @ U[:, :k]).T, 'top supervised predictive directions', 'predictive'))

    preds = [j for j in range(system.n_x) if abs(system.A[system.target, j]) > 1e-9 or j == system.target]
    rows = [np.linalg.solve(Chh, G @ S[:, j]) for j in preds]
    if rows:
        reps.append(Representation('oracle_parents', np.vstack(rows), 'structural predecessors of the target',
                                   'oracle'))
    return reps


def _intervention_unit(system: System) -> int:
    """Intervene on the strongest *observed* structural parent of the target.

    A perturbation experiment targets a driver, not the readout. Clamping the target itself mostly pins its own future
    and is a weak test, so a parent is preferred whenever one is observed; only when none is observed does the target get
    intervened on, and that case is reported rather than hidden.
    """
    A = system.A
    cand = [j for j in range(system.n_x) if j != system.target and abs(A[system.target, j]) > 1e-9]
    observed = [j for j in cand if np.any(np.abs(system.C[:, j]) > 1e-9)]
    if observed:
        return max(observed, key=lambda j: abs(A[system.target, j]))
    return system.target


def _effect_ratio(rep: Representation, system: System, do_sys: System, ref_do: dict) -> float:
    base = system.predictive(rep.M)
    inter = system.predictive(rep.M, do=do_sys)
    dW = inter['mean_map'] - base['mean_map']
    num = float(np.trace(dW @ base['Czz'] @ dW.T))
    ref_base = system.predictive()
    ref_dW = ref_do['mean_map'] - ref_base['mean_map']
    den = float(np.trace(ref_dW @ ref_base['Czz'] @ ref_dW.T))
    return float(np.sqrt(num) / (np.sqrt(den) + 1e-12))


def _transfer(system: System, rep: Representation, margin: float) -> dict:
    other = 0 if system.target != 0 else 1
    do_sys = system.do(other)
    ref = system.predictive(do=do_sys)
    pred = system.predictive(rep.M, do=do_sys)
    ratio = _mse(pred) / _mse(ref)
    return {'intervention_unit': int(other), 'mse_ratio': float(ratio), 'sufficient': bool(ratio <= 1 + margin)}


def sufficiency_table(system: System, k: int = 4, margin: float = 0.02) -> dict:
    """Levels A-D per representation, all against the full-history reference, all exact."""
    reps = build_representations(system, k=k)
    ref = system.predictive()
    ref_mse, ref_log = _mse(ref), _gauss_log_score(ref)
    do_sys = system.do(_intervention_unit(system))
    ref_do = system.predictive(do=do_sys)
    ref_do_mse = _mse(ref_do)
    rows = {}
    ref_base = system.predictive()
    ref_dW = ref_do['mean_map'] - ref_base['mean_map']
    ref_effect_magnitude = float(np.trace(ref_dW @ ref_base['Czz'] @ ref_dW.T))
    for rep in reps:
        pred = system.predictive(rep.M)
        pred_do = system.predictive(rep.M, do=do_sys)
        a_ratio = _mse(pred) / ref_mse
        b_ratio = _mse(pred_do) / ref_do_mse
        c_ratio = _effect_ratio(rep, system, do_sys, ref_do)
        rows[rep.name] = {
            'family': rep.family, 'dim': int(rep.dim_z),
            'A_observational_mse': _mse(pred), 'A_mse_ratio': a_ratio,
            'A_log_gap_nats': ref_log - _gauss_log_score(pred),
            'A_sufficient': bool(a_ratio <= 1 + margin),
            'B_interventional_mse': _mse(pred_do), 'B_mse_ratio': b_ratio,
            'B_log_gap_nats': _gauss_log_score(ref_do) - _gauss_log_score(pred_do),
            'B_sufficient': bool(b_ratio <= 1 + margin),
            'C_effect_ratio': c_ratio, 'C_defined': bool(ref_effect_magnitude > 1e-9),
            'C_sufficient': (bool(abs(1.0 - c_ratio) <= margin) if ref_effect_magnitude > 1e-9 else None),
            'D_tv_vs_full': _tv(pred, ref), 'D_transfer': _transfer(system, rep, margin),
        }
    gap = [n for n, r in rows.items()
           if r['family'] != 'reference' and r['A_sufficient']
           and not (r['B_sufficient'] and (r['C_sufficient'] is not False))]
    return {'system': system.name, 'note': system.note, 'target': int(system.target),
            'dim_history': int(system.L * system.n_y), 'dim_latent': int(system.n_x), 'margin': margin,
            'reference': {'mse': ref_mse, 'log_score': ref_log, 'interventional_mse': ref_do_mse},
            'representations': rows, 'sufficiency_gap_representations': gap,
            'gap_exists': bool(gap)}


# ---------------------------------------------------------------------------- the seven systems
def _chain(n=5, a=0.7, b=0.3) -> System:
    A = np.eye(n) * a
    for i in range(n - 1):
        A[i + 1, i] = b
    return System('chain', A, np.eye(n), np.eye(n) * 0.05, np.eye(n) * 0.05, target=n - 1,
                  note='linear chain, fully observed')


def _partial(n=5) -> System:
    s = _chain(n)
    keep = [0, 2, 4]
    return System('partial_observation', s.A, s.C[keep], s.Q, s.R[keep][:, keep], target=2,
                  note='chain, three of five units observed')


def _latent_driver(n=6) -> System:
    A = np.eye(n) * 0.55
    A[:n - 1, n - 1] = 0.35
    A[n - 1, n - 1] = 0.9
    C = np.eye(n)[:n - 1]
    return System('latent_driver', A, C, np.eye(n) * 0.04, np.eye(n - 1) * 0.05, target=0,
                  note='common latent driver, never observed')


def _collider() -> System:
    A = np.array([[0.6, 0.0, 0.0], [0.4, 0.5, 0.4], [0.0, 0.0, 0.8]])
    return System('collider', A, np.eye(3)[[0, 1]], np.eye(3) * 0.04, np.eye(2) * 0.05, target=1,
                  note='observed collider between an observed cause and an unobserved cause')


def _redundant() -> System:
    A = np.eye(3) * 0.6
    A[2, 0] = 0.5
    A[2, 1] = 0.5
    return System('redundant', A, np.eye(3)[[0, 2]], np.eye(3) * 0.04, np.eye(2) * 0.03, target=1,
                  note='one observed unit is a mixture of two causes')


def _delayed() -> System:
    n = 4
    A = np.eye(n) * 0.5
    A[0, 3] = 0.4
    A[3, 3] = 0.8
    return System('delayed', A, np.eye(n), np.eye(n) * 0.04, np.eye(n) * 0.04, target=0,
                  note='coupling arrives through a slow unit, so short histories are insufficient')


def _timescales() -> System:
    A = np.diag([0.95, 0.3, 0.6, 0.6])
    A[2, 0] = 0.25
    A[3, 0] = -0.2
    return System('timescales', A, np.eye(4), np.diag([0.05, 0.3, 0.05, 0.05]), np.eye(4) * 0.05, target=2,
                  note='fast and slow units with opposite-sign readouts')


SYSTEMS = {'chain': _chain, 'partial_observation': _partial, 'latent_driver': _latent_driver,
           'collider': _collider, 'redundant': _redundant, 'delayed': _delayed, 'timescales': _timescales}
