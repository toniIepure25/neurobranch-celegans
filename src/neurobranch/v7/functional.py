"""Response-functional identifiability for a linear identification problem.

For a design `X` (n x p), parameter `theta`, and requested response functional `L theta` (q x p):

    parameters identifiable        <=>  Null(X) = {0}
    response identifiable          <=>  Null(X) subseteq Null(L)
    response partially identified  <=>  0 < rank(L N) < q, where N spans Null(X)
    response unbounded             <=>  rank(L N) > 0 along at least one requested direction

The test is done on the column-normalised design, with an explicit singular-value tolerance. It returns an affine
description of the identification region, not a regularised point estimate: `theta = theta_p + N z`, so the response is
`L theta_p + (L N) z`; directions in the row space of `L N` are unbounded.

This is the distinction the V7 uncertainty engine needs. `IdentifiedSet` in `uncertainty.py` handles the dynamical
special case (response sequence `H F^k B`); this module handles the static linear problem and its rank algebra, including
the case where the parameters are not identified but the requested response is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ['IdentificationResult', 'identify_response', 'scalar_response_bound', 'examples']


@dataclass
class IdentificationResult:
    rank_X: int
    nullity: int
    rank_LN: int
    q: int
    parameter_identifiable: bool
    response_identifiable: bool
    partially_identified: bool
    unbounded: bool
    null_basis: np.ndarray
    response_null_basis: np.ndarray          # row-space basis of L N (rank_LN x p)
    singular_values_X: np.ndarray
    singular_values_LN: np.ndarray
    tolerance: float
    scale: np.ndarray
    identified_response: np.ndarray | None = None
    notes: list = field(default_factory=list)


def _rank(s: np.ndarray, tol: float) -> int:
    return int(np.sum(s > tol))


def identify_response(X: np.ndarray, L: np.ndarray, *, tol_factor: float = 10.0,
                      relative_tol: float = 1e-10) -> IdentificationResult:
    """Test `Null(X) subseteq Null(L)` on a column-normalised design.

    `tol_factor * max(shape) * eps * s_max` is the absolute singular-value threshold, floored at
    `relative_tol * s_max`; the relative floor makes the decision insensitive to floating-point scale.
    """
    X = np.asarray(X, float)
    L = np.asarray(L, float)
    if L.ndim == 1:
        L = L.reshape(1, -1)
    if X.ndim != 2 or L.shape[1] != X.shape[1]:
        raise ValueError('X must be 2-D and L must have one column per parameter')
    n, p = X.shape
    scale = np.linalg.norm(X, axis=0)
    scale[scale < 1e-15] = 1.0
    Xs = X / scale
    Ls = L * scale
    U, s, Vt = np.linalg.svd(Xs, full_matrices=True)
    smax = s[0] if s.size else 0.0
    tol = max(tol_factor * max(Xs.shape) * np.finfo(float).eps * smax, relative_tol * smax)
    rank = _rank(s, tol)
    N = Vt[rank:].T if rank < p else np.zeros((p, 0))
    LN = Ls @ N
    if LN.size:
        sl = np.linalg.svd(LN, compute_uv=False)
        tol_l = max(tol_factor * max(LN.shape) * np.finfo(float).eps * (sl[0] if sl.size else 0.0),
                    relative_tol * (sl[0] if sl.size else 0.0))
        rank_ln = _rank(sl, tol_l)
        # row-space basis of L N, expressed in parameter coordinates
        Uln, sln, Vln = np.linalg.svd(LN, full_matrices=False)
        resp_null = (Uln[:, :rank_ln].T @ Ls)  # rank_ln x p
    else:
        sl = np.array([])
        rank_ln = 0
        resp_null = np.zeros((0, p))
    notes = []
    if 0 < rank < p and rank_ln == 0:
        notes.append('parameters are not identified, but the requested response is exactly identified')
    if 0 < rank_ln < L.shape[0]:
        notes.append('response is partially identified: some requested directions are bounded, others are not')
    if rank_ln == L.shape[0] and rank_ln > 0:
        notes.append('every requested response direction is unbounded')
    return IdentificationResult(rank_X=rank, nullity=p - rank, rank_LN=rank_ln, q=L.shape[0],
                                parameter_identifiable=(rank == p), response_identifiable=(rank_ln == 0),
                                partially_identified=(0 < rank_ln < L.shape[0]), unbounded=(rank_ln > 0),
                                null_basis=N, response_null_basis=resp_null,
                                singular_values_X=s, singular_values_LN=sl, tolerance=tol, scale=scale,
                                notes=notes)


def scalar_response_bound(X: np.ndarray, L: np.ndarray, sigma2: float, level: float = 0.95,
                          tol_factor: float = 10.0) -> dict:
    """Confidence radius for a scalar response `L theta`, or infinity if the functional is not identified.

    `L` is 1 x p. The radius uses the pseudoinverse of `X^T X`; no ridge is added. If `L N != 0`, the functional is
    unbounded and the function returns `bounded=False` rather than a large finite number.
    """
    from scipy.stats import chi2
    X = np.asarray(X, float)
    L = np.asarray(L, float).reshape(1, -1)
    res = identify_response(X, L, tol_factor=tol_factor)
    if res.unbounded:
        return {'bounded': False, 'radius': float('inf'), 'identified': False,
                'reason': 'Null(X) is not contained in Null(L)'}
    # L is in row(X); use the SVD of the normalised design for a stable pseudoinverse
    Xs = X / res.scale
    Ls = L * res.scale
    U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
    keep = s > res.tolerance
    cov = sigma2 * (Vt[keep].T / s[keep] ** 2) @ Vt[keep]
    var = float(Ls @ cov @ Ls.T)
    radius = float(np.sqrt(max(var, 0.0) * chi2.ppf(level, 1)))
    return {'bounded': True, 'radius': radius, 'identified': True, 'variance': var, 'level': level}


def examples() -> dict:
    """Four registered identification regimes, with a fifth scale/conditioning sanity case."""
    rng = np.random.default_rng(0)
    out = {}
    # 1. parameters identifiable
    X1 = rng.standard_normal((9, 3))
    L1 = np.array([[1.0, 0.0, 0.0]])
    out['parameters_identifiable'] = {'X': X1, 'L': L1}
    # 2. parameters not identifiable, response identified: X sees the first two coordinates only, L ignores the third
    X2 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    L2 = np.array([[1.0, 1.0, 0.0]])
    out['response_identified_despite_parameter_null'] = {'X': X2, 'L': L2}
    # 3. partially identified response: one requested direction is identified, one is not
    X3 = X2.copy()
    L3 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    out['response_partially_identified'] = {'X': X3, 'L': L3}
    # 4. unbounded response: a single regressor, two requested directions
    X4 = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    L4 = np.eye(2)
    out['response_unbounded'] = {'X': X4, 'L': L4}
    # 5. scale sanity: columns spanning six orders of magnitude
    X5 = X2 * np.array([1e-3, 1.0, 1e3])
    L5 = np.array([[1e-3, 1.0, 0.0]])
    out['scale_extreme_response_identified'] = {'X': X5, 'L': L5}
    return out
