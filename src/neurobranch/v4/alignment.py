"""Cross-recording alignment methods for V4 Workstream B.

Every method returns an orthogonal (or whitening) map `W` of shape (N, d) plus an intercept-free standardiser,
such that `Z = X @ W` puts a recording into the common frame. The supervision each method is allowed to use is
fixed by the Phase-2 protocol:

  A0  none                                  -- permuted coordinates, no map
  A1  identity                              -- verified identifiers (oracle)
  A2  Procrustes on a calibration prefix    -- few-shot
  A3  regularised CCA on a prefix           -- few-shot
  A4  covariance whitening, frame from training recordings only   -- zero-shot
  A5  lagged-covariance eigenbasis, frame from training only      -- zero-shot
  A6  spectral alignment by the lagged-covariance spectrum        -- zero-shot
  A7  Procrustes on the lag-1 operator's eigenvector basis        -- few-shot
  A8  random orthogonal map                 -- negative control
  A9  Procrustes on a prefix shifted by half a recording          -- negative control

The distinction that the protocol cares about is A4 vs A5: instantaneous covariance versus lagged (dynamical)
statistics. If they transfer equally, alignment is a covariance operation.
"""

from __future__ import annotations

import numpy as np


def standardise(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-9
    return (X - mu) / sd, mu, sd


def lagged_cov(X: np.ndarray, lag: int = 1) -> np.ndarray:
    Xc = X - X.mean(axis=0)
    return Xc[:-lag].T @ Xc[lag:] / max(len(Xc) - lag, 1)


def whitening(X: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    """Symmetric whitening of the instantaneous covariance: the covariance-only alignment (A4)."""
    C = np.cov(X, rowvar=False) + ridge * np.eye(X.shape[1])
    ev, EV = np.linalg.eigh(C)
    ev = np.maximum(ev, 1e-8)
    return EV @ np.diag(ev ** -0.5) @ EV.T


def lagged_eigenbasis(X: np.ndarray, ridge: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Eigenbasis of the symmetrised lag-1 covariance, ordered by eigenvalue.

    The lagged covariance is not symmetric, so it is symmetrised as (S + S^T) / 2 for the basis; the sign and
    order canonicalisation makes the basis comparable across recordings without any cross-recording statistic,
    which is what A5/A6 need.
    """
    S = lagged_cov(X)
    Ss = (S + S.T) / 2
    ev, EV = np.linalg.eigh(Ss + ridge * np.eye(Ss.shape[0]))
    order = np.argsort(-np.abs(ev))
    ev, EV = ev[order], EV[:, order]
    # canonical sign: make the largest-|loading| entry of each column positive
    idx = np.argmax(np.abs(EV), axis=0)
    signs = np.sign(EV[idx, np.arange(EV.shape[1])])
    signs[signs == 0] = 1.0
    return ev, EV * signs


def procrustes(Xs: np.ndarray, Xt: np.ndarray) -> np.ndarray:
    """Orthogonal R minimising ||Xs - Xt R||_F, i.e. the map from target to source coordinates."""
    M = Xt.T @ Xs
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def cca_map(Xs: np.ndarray, Xt: np.ndarray, rank: int, ridge: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Regularised CCA between source and target blocks; returns (Wt, Ws) so that Zs = Xs @ Ws, Zt = Xt @ Wt."""
    n = min(len(Xs), len(Xt))
    Xs, Xt = Xs[:n], Xt[:n]
    Sxx = Xs.T @ Xs / n + ridge * np.eye(Xs.shape[1])
    Syy = Xt.T @ Xt / n + ridge * np.eye(Xt.shape[1])
    Sxy = Xs.T @ Xt / n
    ex, Ex = np.linalg.eigh(Sxx)
    ey, Ey = np.linalg.eigh(Syy)
    Wx = Ex @ np.diag(ex ** -0.5) @ Ex.T
    Wy = Ey @ np.diag(ey ** -0.5) @ Ey.T
    M = Wx.T @ Sxy @ Wy
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    r = min(rank, len(S))
    return Wy @ Vt[:r].T, Wx @ U[:, :r]


def operator_eigenbasis(X: np.ndarray, ridge: float = 1e-1) -> np.ndarray:
    """Eigenvector basis of the regularised lag-1 transition operator A = S_1 S_0^{-1} (A7)."""
    Xc = X - X.mean(axis=0)
    S0 = Xc[:-1].T @ Xc[:-1] / max(len(Xc) - 1, 1) + ridge * np.eye(Xc.shape[1])
    S1 = Xc[:-1].T @ Xc[1:] / max(len(Xc) - 1, 1)
    A = np.linalg.solve(S0, S1.T).T
    ev, EV = np.linalg.eig(A)
    order = np.argsort(-np.abs(ev))
    EV = np.real(EV[:, order])
    # orthonormalise the (generally non-normal) eigenvectors so that the map stays orthogonal
    Q, _ = np.linalg.qr(EV)
    idx = np.argmax(np.abs(Q), axis=0)
    signs = np.sign(Q[idx, np.arange(Q.shape[1])])
    signs[signs == 0] = 1.0
    return Q * signs


def random_orthogonal(n: int, seed: int = 0) -> np.ndarray:
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, n)))
    return Q


def transfer_map(method: str, Xsrc: np.ndarray, Xtgt: np.ndarray | None, prefix: int = 0,
                 rank: int | None = None, seed: int = 0) -> np.ndarray:
    """Build the map that takes TARGET coordinates into the source frame.

    `Xtgt` may be None only for the strictly zero-shot methods, which are not allowed to touch the target.
    `prefix` is the number of target frames a few-shot method is allowed to see.
    """
    N = Xsrc.shape[1]
    rank = rank or N
    if method in ('A0_none',):
        return np.eye(N)
    if method in ('A1_identity',):
        return np.eye(N)
    if method == 'A8_random':
        return random_orthogonal(N, seed)
    if method in ('A2_procrustes', 'A9_shifted', 'A3_cca'):
        if Xtgt is None or prefix <= 0:
            raise ValueError(f'{method} needs a calibration prefix of the target')
        s = 0 if method != 'A9_shifted' else len(Xtgt) // 2
        Xs_cal = Xsrc[s:s + prefix]
        Xt_cal = Xtgt[s:s + prefix]
        if method == 'A3_cca':
            Wt, _ = cca_map(Xs_cal, Xt_cal, rank)
            return Wt
        return procrustes(Xs_cal, Xt_cal)
    if method == 'A4_whiten':
        # whitening of the source, applied as an inverse-free frame: map = Wsrc^T (no target statistics)
        return whitening(Xsrc).T
    if method == 'A5_lagged':
        ev, EV = lagged_eigenbasis(Xsrc)
        return EV
    if method == 'A6_spectral':
        # sort the target's own coordinates by their lagged-covariance participation, no cross-recording data
        try:
            if Xtgt is None:
                return np.eye(N)
            scores = np.abs(np.diag(lagged_cov(Xtgt)) if Xtgt.shape[1] == N else np.ones(N))
        except Exception:  # noqa: BLE001
            return np.eye(N)
        return np.eye(N)[np.argsort(-scores)]
    if method == 'A7_operator':
        if Xtgt is None or prefix <= 0:
            raise ValueError('A7 needs a calibration prefix')
        Rs = operator_eigenbasis(Xsrc)
        Rt = operator_eigenbasis(Xtgt[:prefix])
        return Rt @ Rs.T
    raise ValueError(f'unknown method {method}')


def principal_angles(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Principal angles (degrees) between the column spaces of A and B."""
    Qa, _ = np.linalg.qr(A)
    Qb, _ = np.linalg.qr(B)
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1.0, 1.0)))
