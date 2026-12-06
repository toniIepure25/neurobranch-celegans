"""Predictive covariance propagation for linear Gaussian and VAR systems.

The public functions in this module deliberately separate process noise from
observation noise.  They never substitute a one-step innovation covariance for
an h-step predictive covariance, and they build the full cross-horizon block
covariance for a predicted trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_discrete_lyapunov


class CovarianceError(ValueError):
    """Raised when a covariance or a transition sequence is invalid."""


@dataclass(frozen=True)
class PredictiveLaw:
    """Gaussian predictive law for y_1..y_H.

    Attributes
    ----------
    means : ndarray [H, m]
    covariances : ndarray [H, m, m]
    joint_mean : ndarray [H*m]
    joint_covariance : ndarray [H*m, H*m]
    state_covariances : ndarray [H+1, n, n]
        Index 0 is the initial state covariance; index h is Cov(x_h).
    """

    means: np.ndarray
    covariances: np.ndarray
    joint_mean: np.ndarray
    joint_covariance: np.ndarray
    state_covariances: np.ndarray

    @property
    def horizon(self) -> int:
        return int(self.means.shape[0])

    @property
    def observation_dim(self) -> int:
        return int(self.means.shape[1])


def _matrix_sequence(value, horizon: int, name: str, dim: int | None = None) -> list[np.ndarray]:
    """Normalise a constant matrix or a length-H sequence to a list of matrices."""
    if np.isscalar(value):
        if dim is None:
            raise CovarianceError(f"{name}: scalar requires dim")
        arr = np.asarray(value, float)
        return [arr * np.eye(dim) for _ in range(horizon)]
    arr = np.asarray(value, float)
    if arr.ndim == 2:
        out = [arr.copy() for _ in range(horizon)]
    elif arr.ndim == 3 and arr.shape[0] == horizon:
        out = [np.asarray(arr[k], float) for k in range(horizon)]
    else:
        raise CovarianceError(f"{name}: expected a matrix, scalar, or [H, d, d] array")
    for k, mat in enumerate(out):
        if not np.isfinite(mat).all():
            raise CovarianceError(f"{name}[{k}]: non-finite values")
    return out


def _as_square(mat: np.ndarray, name: str) -> np.ndarray:
    """Validate a square matrix without imposing symmetry.

    Transition matrices may be non-normal; symmetrising them would silently
    change the dynamics.  Covariance inputs are symmetrised by ``_check_psd``.
    """
    mat = np.asarray(mat, float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise CovarianceError(f"{name}: expected square matrix, got {mat.shape}")
    if not np.isfinite(mat).all():
        raise CovarianceError(f"{name}: non-finite values")
    return mat


def _check_psd(mat: np.ndarray, name: str, tol: float = 1e-9) -> np.ndarray:
    mat = _as_square(mat, name)
    ev = np.linalg.eigvalsh(mat)
    scale = max(1.0, float(np.max(np.abs(ev))))
    if float(ev.min()) < -tol * scale:
        raise CovarianceError(
            f"{name}: covariance is not PSD (min eigenvalue {float(ev.min()):.3e})"
        )
    return mat


def _check_state_transition(A: np.ndarray, Q: np.ndarray, n: int, name: str) -> None:
    if A.shape != (n, n):
        raise CovarianceError(f"{name}: A shape {A.shape} != {(n, n)}")
    if Q.shape != (n, n):
        raise CovarianceError(f"{name}: Q shape {Q.shape} != {(n, n)}")


def _transition_product(A_seq: list[np.ndarray], start: int, stop: int) -> np.ndarray:
    """Return A[stop-1] ... A[start], with start <= stop.

    Index t denotes the transition x_t -> x_{t+1}.
    """
    if start > stop:
        raise CovarianceError("transition product: start > stop")
    n = A_seq[0].shape[0]
    out = np.eye(n)
    for t in range(start, stop):
        out = A_seq[t] @ out
    return out


def propagate_state_moments(
    A,
    Q,
    P0: np.ndarray,
    horizon: int,
    *,
    psd_tol: float = 1e-9,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Propagate state mean and covariance for a linear Gaussian system.

    ``A`` and ``Q`` may be constant matrices or length-``horizon`` sequences.
    The recursion is::

        P_0 = P0
        P_{k+1} = A_k P_k A_k^T + Q_k

    Returns the zero initial mean and the covariance list ``[P_0, ..., P_H]``.
    """
    if horizon < 1:
        raise CovarianceError("horizon must be >= 1")
    P0 = _check_psd(P0, "P0", psd_tol)
    n = P0.shape[0]
    A_seq = _matrix_sequence(A, horizon, "A", n)
    Q_seq = _matrix_sequence(Q, horizon, "Q", n)
    covs = [P0]
    for k in range(horizon):
        _check_state_transition(A_seq[k], Q_seq[k], n, f"step {k}")
        Q_seq[k] = _check_psd(Q_seq[k], f"Q[{k}]", psd_tol)
        nxt = A_seq[k] @ covs[-1] @ A_seq[k].T + Q_seq[k]
        covs.append(_check_psd(nxt, f"P[{k + 1}]", psd_tol))
    return np.zeros(n), covs


def state_cross_covariance(
    A,
    state_covariances: list[np.ndarray],
    i: int,
    j: int,
    *,
    horizon: int | None = None,
) -> np.ndarray:
    """Cov(x_i, x_j) for i,j >= 1, using transition products.

    For i >= j, ``Cov(x_i, x_j) = Phi(i,j) P_j`` where
    ``Phi(i,j) = A_{i-1} ... A_j``.  The result is symmetric.
    """
    if i < 1 or j < 1:
        raise CovarianceError("state indices are 1-based and must be >= 1")
    if i == j:
        return state_covariances[i].copy()
    lo, hi = (j, i) if i > j else (i, j)
    H = horizon if horizon is not None else len(state_covariances) - 1
    n = state_covariances[0].shape[0]
    A_seq = _matrix_sequence(A, H, "A", n)
    Phi = _transition_product(A_seq, lo, hi)
    block = Phi @ state_covariances[lo]
    return block if i > j else block.T


def predictive_law(
    A,
    Q,
    P0: np.ndarray,
    horizon: int,
    *,
    C=None,
    R=None,
    initial_mean: np.ndarray | None = None,
    B=None,
    controls=None,
    psd_tol: float = 1e-9,
) -> PredictiveLaw:
    """Return the joint Gaussian law of observations y_1..y_H.

    Parameters
    ----------
    A, Q
        State transition and process-noise covariance; constant or ``[H,n,n]``.
        ``Q`` is process noise and is *not* observation noise.
    P0
        Initial state covariance.  Use a zero matrix for a known initial state.
    C, R
        Observation matrix and observation-noise covariance; constant or
        length-H sequences.  If omitted, observations equal states and ``R=0``.
    initial_mean
        Initial state mean (default zero).
    B, controls
        Optional control input.  ``controls[k]`` is applied on the transition
        from step k to k+1.
    """
    if horizon < 1:
        raise CovarianceError("horizon must be >= 1")
    P0 = _check_psd(P0, "P0", psd_tol)
    n = P0.shape[0]
    A_seq = _matrix_sequence(A, horizon, "A", n)
    Q_seq = _matrix_sequence(Q, horizon, "Q", n)
    for k in range(horizon):
        _check_state_transition(A_seq[k], Q_seq[k], n, f"step {k}")
        Q_seq[k] = _check_psd(Q_seq[k], f"Q[{k}]", psd_tol)

    if initial_mean is None:
        mean0 = np.zeros(n)
    else:
        mean0 = np.asarray(initial_mean, float)
        if mean0.shape != (n,):
            raise CovarianceError(f"initial_mean shape {mean0.shape} != {(n,)}")
        if not np.isfinite(mean0).all():
            raise CovarianceError("initial_mean: non-finite values")

    if B is None:
        B_seq = None
        U = None
    else:
        B_arr = np.asarray(B, float)
        if B_arr.ndim == 2:
            B_seq = [B_arr.copy() for _ in range(horizon)]
        elif B_arr.ndim == 3 and B_arr.shape[0] == horizon:
            B_seq = [np.asarray(B_arr[k], float) for k in range(horizon)]
        else:
            raise CovarianceError("B must be [n,p] or [H,n,p]")
        if controls is None:
            raise CovarianceError("controls required when B is provided")
        U = np.asarray(controls, float)
        if U.ndim == 1:
            U = U[:, None]
        if U.shape[0] != horizon:
            raise CovarianceError("controls must have length horizon")
        for k, b in enumerate(B_seq):
            if b.shape[0] != n or b.shape[1] != U.shape[1]:
                raise CovarianceError(f"B[{k}] shape is incompatible with controls")
            if not np.isfinite(b).all():
                raise CovarianceError(f"B[{k}]: non-finite values")
        if not np.isfinite(U).all():
            raise CovarianceError("controls: non-finite values")

    # State means and covariances.
    means_state = [mean0]
    covs = [P0]
    for k in range(horizon):
        m = A_seq[k] @ means_state[-1]
        if B_seq is not None:
            m = m + B_seq[k] @ U[k]
        means_state.append(m)
        covs.append(_check_psd(A_seq[k] @ covs[-1] @ A_seq[k].T + Q_seq[k], f"P[{k + 1}]", psd_tol))

    # Observation matrices and noise.
    if C is None:
        m_obs = n
        C_seq = [np.eye(n) for _ in range(horizon)]
    else:
        C_raw = np.asarray(C, float)
        if C_raw.ndim == 2:
            C_seq = [C_raw.copy() for _ in range(horizon)]
        elif C_raw.ndim == 3 and C_raw.shape[0] == horizon:
            C_seq = [np.asarray(C_raw[k], float) for k in range(horizon)]
        else:
            raise CovarianceError("C must be [m,n] or [H,m,n]")
        for k, c in enumerate(C_seq):
            if c.ndim != 2 or c.shape[1] != n:
                raise CovarianceError(f"C[{k}] shape {c.shape} incompatible with n={n}")
            if not np.isfinite(c).all():
                raise CovarianceError(f"C[{k}]: non-finite values")
        m_obs = C_seq[0].shape[0]
        if any(c.shape[0] != m_obs for c in C_seq):
            raise CovarianceError("C must have the same observation dimension at every step")

    if R is None:
        R_seq = [np.zeros((m_obs, m_obs)) for _ in range(horizon)]
    else:
        R_seq = _matrix_sequence(R, horizon, "R", m_obs)
        for k in range(horizon):
            if R_seq[k].shape != (m_obs, m_obs):
                raise CovarianceError(f"R[{k}] shape {R_seq[k].shape} != {(m_obs, m_obs)}")
            R_seq[k] = _check_psd(R_seq[k], f"R[{k}]", psd_tol)

    means = np.array([C_seq[k] @ means_state[k + 1] for k in range(horizon)])
    covariances = np.array([C_seq[k] @ covs[k + 1] @ C_seq[k].T + R_seq[k] for k in range(horizon)])

    # Full cross-horizon block covariance.  Never block-diagonalise marginals.
    joint = np.zeros((horizon * m_obs, horizon * m_obs))
    for i in range(1, horizon + 1):
        bi = (i - 1) * m_obs
        for j in range(1, i + 1):
            bj = (j - 1) * m_obs
            block = C_seq[i - 1] @ state_cross_covariance(A_seq, covs, i, j, horizon=horizon) @ C_seq[j - 1].T
            if i == j:
                block = block + R_seq[i - 1]
            joint[bi : bi + m_obs, bj : bj + m_obs] = block
            joint[bj : bj + m_obs, bi : bi + m_obs] = block.T
    joint = _check_psd(joint, "joint_covariance", psd_tol)

    return PredictiveLaw(
        means=means,
        covariances=covariances,
        joint_mean=means.reshape(-1),
        joint_covariance=joint,
        state_covariances=np.array(covs),
    )


def process_noise_covariance(Q: np.ndarray, G: np.ndarray, *, psd_tol: float = 1e-9) -> np.ndarray:
    """Map low-dimensional process noise through a loading matrix.

    Use this for a level/increment companion with ``G=[I;I]`` or a VAR
    companion with ``G=[I;0]``.  The result is the full state process
    covariance passed to :func:`predictive_law`.
    """
    G = np.asarray(G, float)
    Q = _check_psd(Q, "Q", psd_tol)
    if G.ndim != 2 or G.shape[1] != Q.shape[0]:
        raise CovarianceError(f"G shape {G.shape} incompatible with Q shape {Q.shape}")
    if not np.isfinite(G).all():
        raise CovarianceError("G: non-finite values")
    out = G @ Q @ G.T
    return _check_psd(out, "G Q G^T", psd_tol)


def var_companion(
    coefficients,
    process_covariance: np.ndarray,
    *,
    intercept: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build companion form for a VAR(p).

    ``y_t = A_1 y_{t-1} + ... + A_p y_{t-p} + e_t`` with
    ``e_t ~ N(0, Q)``.  The state is ``[y_t, y_{t-1}, ..., y_{t-p+1}]``.
    Returns ``(F, Q_state, C, intercept_state)``.
    """
    coefs = [np.asarray(a, float) for a in coefficients]
    if not coefs:
        raise CovarianceError("at least one VAR coefficient matrix is required")
    m = coefs[0].shape[0]
    p = len(coefs)
    for k, a in enumerate(coefs):
        if a.shape != (m, m):
            raise CovarianceError(f"A[{k}] shape {a.shape} != {(m, m)}")
    Q = _check_psd(process_covariance, "process_covariance")
    if Q.shape != (m, m):
        raise CovarianceError("process covariance must be [m,m]")
    d = p * m
    F = np.zeros((d, d))
    F[:m, :m] = coefs[0]
    for k in range(1, p):
        F[:m, k * m : (k + 1) * m] = coefs[k]
    if p > 1:
        F[m:, :-m] = np.eye(d - m)
    Qs = np.zeros((d, d))
    Qs[:m, :m] = Q
    C = np.zeros((m, d))
    C[:, :m] = np.eye(m)
    b = np.zeros(d)
    if intercept is not None:
        b = np.asarray(intercept, float)
        if b.shape != (m,):
            raise CovarianceError("intercept must have length m")
        b = np.r_[b, np.zeros(d - m)]
    return F, Qs, C, b


def stationary_covariance(A: np.ndarray, Q: np.ndarray, *, tol: float = 1e-10) -> np.ndarray:
    """Solve ``P = A P A^T + Q`` for a stable A and check the residual."""
    A = _as_square(A, "A")
    Q = _check_psd(Q, "Q")
    if A.shape != Q.shape:
        raise CovarianceError("A and Q must have the same shape")
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    if not np.isfinite(rho) or rho >= 1.0:
        raise CovarianceError(f"stationary covariance requires spectral radius < 1, got {rho:.6f}")
    P = solve_discrete_lyapunov(A, Q)
    P = 0.5 * (P + P.T)
    residual = np.linalg.norm(A @ P @ A.T + Q - P)
    scale = max(1.0, np.linalg.norm(P))
    if residual > tol * scale:
        raise CovarianceError(f"Lyapunov residual too large: {residual:.3e}")
    return _check_psd(P, "stationary covariance")
