"""Representations R0-R8 for the V7 representation study.

Every representation is a linear map from the permitted history window `h_t` (L frames of m units) to `q` coordinates,
except R8, which is an oracle that receives the true posterior state and exists only as an upper bound. The map is
`Phi: R^{L*m} -> R^q` and the decay/label is declared in `INFO`.

The design point: representations differ in *which* directions of the history they keep, not only in how many. Selecting
directions to maximise retained variance (PCA) or one-step prediction (RRR-1) is a different criterion from selecting
directions that a future intervention will move, and the Phase 1 lab showed the two can disagree sharply (a two-component
PCA cost 0.02 on S1 and 0.82 on S8).

Nothing here inspects future frames at prediction time. The intervention-aware variants are fitted on data that includes
the input sequence, so they may *select* input-relevant directions; they never receive the input as a prediction-time
covariate unless the model class declares it (and that declaration is recorded per model, not per representation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ['Fit', 'pca', 'rrr', 'dct_basis', 'last_frame', 'fitted']

INFO = {
    'R0': 'full history: every lag of every observed unit, no selection',
    'R1': 'PCA of the history: unsupervised variance directions',
    'R2': 'RRR on the one-step target: supervised by next-frame prediction',
    'R3': 'RRR on a multi-horizon target stack: supervised by prediction up to K frames',
    'R4': 'temporal DCT basis of the history: smoothness prior, no supervision',
    'R5': 'last frame only: the naive sufficient statistic',
    'R6': 'RRR on a multi-horizon target stack augmented with the input history',
    'R7': 'RRR on multi-horizon targets and input-response targets jointly',
    'R8': 'oracle: the true posterior state (upper bound, not deployable)',
}


@dataclass
class Fit:
    name: str
    Phi: np.ndarray
    q: int
    info: str
    estimable: bool = True

    def apply(self, H: np.ndarray) -> np.ndarray:
        return H @ self.Phi.T


def _standardise(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(0)
    sd = X.std(0) + 1e-12
    return (X - mu) / sd, mu, sd


def pca(X: np.ndarray, q: int) -> Fit:
    Z, _, _ = _standardise(X)
    ev, V = np.linalg.eigh(Z.T @ Z / len(Z))
    order = np.argsort(ev)[::-1]
    return Fit('R1', V[:, order][:, :q].T, q, INFO['R1'])


def rrr(X: np.ndarray, F: np.ndarray, q: int, name: str = 'R2') -> Fit:
    """Reduced-rank regression: the q history directions that best explain the targets.

    Whiten the history, take the leading left singular vectors of the whitened cross-covariance: the resulting map
    maximises explained target variance for its dimension, which is the natural supervised analogue of PCA.
    """
    Z, _, _ = _standardise(X)
    Fc = F - F.mean(0)
    Szz = Z.T @ Z / len(Z) + 1e-8 * np.eye(Z.shape[1])
    Szf = Z.T @ Fc / len(Z)
    ev, V = np.linalg.eigh(Szz)
    W = V @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-9))) @ V.T
    U, _, _ = np.linalg.svd(W @ Szf, full_matrices=False)
    Phi = U[:, :q].T @ W
    return Fit(name, Phi, q, INFO.get(name, 'rrr'))


def dct_basis(L: int, m: int, q: int) -> Fit:
    """Low-frequency temporal basis shared across units: keeps smooth components of each unit's recent history."""
    from scipy.fft import dct  # noqa: F401  (only to fail loudly if scipy is absent)

    n = L * m
    idx = np.arange(L)
    basis = np.stack([np.cos(np.pi * k * (2 * idx + 1) / (2 * L)) for k in range(min(L, max(1, q // m)))])
    blocks = []
    for k in range(basis.shape[0]):
        Ph = np.zeros((m, n))
        for unit in range(m):
            Ph[unit, unit::m] = basis[k]
        blocks.append(Ph / (np.linalg.norm(Ph) + 1e-12))
    Phi = np.vstack(blocks)[:q]
    return Fit('R4', Phi, Phi.shape[0], INFO['R4'])


def last_frame(m: int, L: int) -> Fit:
    Phi = np.zeros((m, L * m))
    Phi[:, :m] = np.eye(m)
    return Fit('R5', Phi, m, INFO['R5'])


def fitted(Phi: np.ndarray, name: str, q: int | None = None) -> Fit:
    return Fit(name, np.asarray(Phi, dtype=float), int(np.asarray(Phi).shape[0]) if q is None else q, INFO.get(name, ''))
