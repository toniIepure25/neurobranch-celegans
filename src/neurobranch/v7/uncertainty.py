"""Identifiability and uncertainty engine with abstention.

Two separate objects, deliberately not merged:

* `IdentifiedSet` answers *what the data can and cannot pin down about a response*. For an additive input, the observable
  part of the response is `H F^{k-1} P_obs B` where `P_obs` projects onto the row space of the observability matrix; the
  orthogonal complement is invisible to every horizon and the identified set is unbounded along it. With a probe
  experiment the design matrix supplies the missing directions, and the set becomes a bounded ellipsoid whose width shrinks
  with the signal-to-noise ratio of the probe.
* `ConformalInterval` answers *how uncertain the point prediction is*, with distribution-free coverage on exchangeable
  data, plus an abstention rule for inputs outside the support the calibration set represents.

The engine abstains rather than extrapolating. An abstention is a first-class output: it is recorded, counted, and scored,
because a model that answers confidently outside its support is more dangerous than one that declines.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ['observability', 'IdentifiedSet', 'ConformalInterval', 'abstain_flag']


def observability(system, horizon: int = 1) -> np.ndarray:
    """Stacked observation maps `[H; HF; ...; HF^{n-1}]`.

    The default is the single-step map: a response to an input applied now is seen through `H` at the first horizon, so the
    immediately visible directions are those of `H` and everything else is invisible until later horizons. Longer horizons
    can restore rank, and it is a mistake to read full multi-horizon observability as identification of the input
    operator: the state may be recoverable while `B` remains unidentified (Phase 1, Result 3).
    """
    return np.vstack([system.H @ np.linalg.matrix_power(system.F, j) for j in range(max(1, horizon))])


@dataclass
class IdentifiedSet:
    """What a data set can determine about a linear input response."""

    P_obs: np.ndarray
    rank: int
    nullity: int
    observed_response: np.ndarray
    unobservable_mass: float

    @classmethod
    def from_system(cls, system, B: np.ndarray | None = None, K: int = 8,
                    horizon: int = 1) -> 'IdentifiedSet':
        O = observability(system, horizon)
        U, S, Vt = np.linalg.svd(O, full_matrices=False)
        tol = max(O.shape) * np.finfo(float).eps * (S[0] if S.size else 1.0)
        rank = int(np.sum(S > tol))
        V = Vt[:rank]
        P = V.T @ V
        # directions invisible at this horizon are invisible for every horizon up to it
        B = system.B if B is None else B
        resp = np.stack([system.H @ np.linalg.matrix_power(system.F, k - 1) @ B for k in range(1, K + 1)])
        obs = np.stack([system.H @ np.linalg.matrix_power(system.F, k - 1) @ P @ B for k in range(1, K + 1)])
        total = np.linalg.norm(resp)
        hidden = float(np.linalg.norm(resp - obs) / total) if total > 1e-12 else 0.0
        return cls(P_obs=P, rank=rank, nullity=system.d - rank, observed_response=obs, unobservable_mass=hidden)

    @property
    def unbounded(self) -> bool:
        return self.nullity > 0 and self.unobservable_mass > 1e-9

    def bound_with_probe(self, design: np.ndarray, sigma2: float, level: float = 0.95) -> dict:
        """Width of the ellipsoidal identified set once a probe supplies the missing directions.

        `design` is the regressor matrix of the probe experiment. Rank deficiency is reported, never silently filled: a
        deficient design leaves the set unbounded along the missing directions.
        """
        from scipy.stats import chi2

        gram = design.T @ design
        rank = int(np.linalg.matrix_rank(gram))
        if rank < design.shape[1]:
            return {'bounded': False, 'rank': rank, 'radius': float('inf')}
        cov = sigma2 * np.linalg.inv(gram)
        radius = float(np.sqrt(chi2.ppf(level, design.shape[1]) * np.max(np.linalg.eigvalsh(cov))))
        return {'bounded': True, 'rank': rank, 'radius': radius}


@dataclass
class ConformalInterval:
    """Split-conformal intervals per horizon, with an out-of-support abstention rule."""

    quantiles: dict = field(default_factory=dict)
    input_lo: float = -np.inf
    input_hi: float = np.inf
    width_limit: float | None = None
    margin: float = 0.0

    def calibrate(self, residuals: np.ndarray, levels=(0.5, 0.9, 0.95), u_train: np.ndarray | None = None,
                  width_limit: float | None = None, support_factor: float = 1.25) -> 'ConformalInterval':
        """`residuals` is (n, K, m) of signed errors on a calibration set."""
        absres = np.abs(residuals)
        for a in levels:
            self.quantiles[float(a)] = np.quantile(absres, a, axis=0)
        if u_train is not None:
            self.input_lo = float(np.min(u_train) * support_factor) if np.min(u_train) < 0 else float(np.min(u_train))
            self.input_hi = float(np.max(u_train) * support_factor) if np.max(u_train) > 0 else float(np.max(u_train))
        self.width_limit = width_limit
        return self

    def out_of_support(self, inputs: np.ndarray) -> bool:
        u = np.asarray(inputs, dtype=float).reshape(-1)
        return bool(np.any(u < self.input_lo) or np.any(u > self.input_hi))

    def interval(self, mean: np.ndarray, level: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
        q = self.quantiles[float(level)]
        return mean - q, mean + q

    def abstain(self, mean: np.ndarray, inputs: np.ndarray, level: float = 0.9) -> tuple[bool, str]:
        if self.out_of_support(inputs):
            return True, 'input outside the calibration support'
        lo, hi = self.interval(mean, level)
        if self.width_limit is not None and np.max(hi - lo) > self.width_limit:
            return True, 'interval wider than the declared limit'
        return False, ''


def abstain_flag(prediction: dict, inputs: np.ndarray, level: float = 0.9) -> bool:
    """Convenience wrapper: abstain if the engine says so, for callers that only need the flag."""
    engine = prediction['engine']
    return engine.abstain(prediction['mean'], inputs, level)[0]
