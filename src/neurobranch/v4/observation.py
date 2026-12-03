"""Workstream E: observation-aware inference — latent AR(1), one-pole calcium filter, measurement noise.

Model (per neuron, with (a, gamma) shared across neurons):

    x_t = a x_{t-1} + w_t                 latent neural activity,      w ~ N(0, q)
    s_t = gamma s_{t-1} + x_t             one-pole calcium indicator,   gamma in [0, 1)
    y_t = c s_t + v_t                     observed fluorescence,        v ~ N(0, r)

so y is an ARMA process whose spectral density is

    S_y(omega) = c^2 q / |(1 - a e^{-i omega}) (1 - gamma e^{-i omega})|^2 + r.

Three things this module exists to make explicit, because V3 and V4 both stumbled on them:

* `gamma = 0` is the identity observation (the V3 defect in `DEVIATIONS.md` 1); `gamma = 1` is the integrator.
* the latent pole `a` and the observation pole `gamma` enter the likelihood **only through the product of their
  transfer functions**, so they are interchangeable in the fit; the ridge of compatible pairs is measured, not
  assumed.
* the amplitude `c` and the noise ratio `rho = r / Var(y)` are a gauge: with y standardised, `c` is determined by
  `(a, gamma, rho)` through a variance-matching condition, so `c` is not an independent parameter of the spectrum.
"""

from __future__ import annotations

import functools

import numpy as np


def transfer(omega: np.ndarray, a: float, gamma: float) -> np.ndarray:
    """H(e^{-i omega}) = 1 / ((1 - a z)(1 - gamma z)), z = e^{-i omega}."""
    z = np.exp(-1j * omega)
    return 1.0 / ((1 - a * z) * (1 - gamma * z))


def spectral_density(omega, a, gamma, q=1.0, c=1.0, r=0.0):
    return c ** 2 * q * np.abs(transfer(omega, a, gamma)) ** 2 + r


@functools.lru_cache(maxsize=4096)
def var_latent_filtered(a: float, gamma: float, q: float = 1.0, kmax: int = 400) -> float:
    """Var(s) for s = gamma-filtered AR(1), by summing the impulse response covariance exactly to truncation."""
    k = np.arange(kmax)
    h = gamma ** k                              # impulse response of the filter applied to x
    # covariance of x is q a^{|i-j|} / (1 - a^2); sum_{i,j} h_i h_j cov_x(i-j)
    lag = np.subtract.outer(k, k)
    cov = q * a ** np.abs(lag) / (1 - a ** 2)
    return float(h @ cov @ h)


def whittle_nll(y: np.ndarray, a: float, gamma: float, rho: float) -> float:
    """Whittle negative log-likelihood per observation, with y standardised internally.

    `rho` is the measurement-noise fraction of the variance. The amplitude `c` is not free: it is the value that
    matches Var(y) = 1 given (a, gamma, rho), which is the gauge-freedom constraint made explicit.
    """
    y = np.asarray(y, dtype=float)
    y = y - y.mean()
    v = y.var()
    if v <= 0:
        return np.inf
    y = y / np.sqrt(v)
    n = len(y)
    omega = 2 * np.pi * np.arange(1, n // 2 + 1) / n     # exclude omega = 0 (uniformly, as in Phase 0)
    I = np.abs(np.fft.rfft(y)[1:]) ** 2 / n   # E[I] = S  (see DEVIATIONS 34)
    vs = var_latent_filtered(a, gamma, 1.0)
    # Var(y) = c^2 vs + r = 1 with r = rho  =>  c^2 = (1 - rho) / vs
    if vs <= 0 or not np.isfinite(vs):
        return np.inf
    c2 = (1 - rho) / vs
    S = c2 * np.abs(transfer(omega, a, gamma)) ** 2 + rho
    S = np.maximum(S, 1e-12)
    return float(0.5 * np.mean(np.log(S) + I / S) + 0.5 * np.log(2 * np.pi))


def ar2_reduced_form(a: float, gamma: float) -> tuple[float, float]:
    """The observation-only process s is AR(2) with these coefficients: (phi1, phi2) = (a + gamma, -a gamma).

    The point of returning them: any (a', gamma') with the same sum and product produces the same AR polynomial,
    which is the algebraic statement of the pole-allocation ambiguity.
    """
    return a + gamma, -a * gamma


def compatible_poles(phi1: float, phi2: float) -> np.ndarray:
    """All real (a, gamma) pairs with a + gamma = phi1 and a * gamma = phi2. Returns an (n, 2) array."""
    disc = phi1 ** 2 + 4 * phi2
    if disc < 0:
        return np.empty((0, 2))
    root = np.sqrt(disc)
    a = (phi1 + root) / 2
    g = phi1 - a
    return np.array([[a, g], [g, a]])


def agnostic_ar2_nll(y: np.ndarray) -> float:
    """Observation-agnostic baseline: AR(2) plus white noise, i.e. the same spectral family with the poles
    unconstrained. Fitted by grid over the two AR coefficients and the noise fraction, so it is a fair
    matched-family comparison rather than a different model class."""
    y = np.asarray(y, dtype=float)
    y = y - y.mean()
    v = y.var()
    if v <= 0:
        return np.inf
    y = y / np.sqrt(v)
    n = len(y)
    omega = 2 * np.pi * np.arange(1, n // 2 + 1) / n
    I = np.abs(np.fft.rfft(y)[1:]) ** 2 / n
    z = np.exp(-1j * omega)
    best = np.inf
    for p1 in np.linspace(0.4, 1.9, 16):
        for p2 in np.linspace(-0.98, 0.0, 15):
            denom = np.abs(1 - p1 * z - p2 * z ** 2) ** 2
            for rho in (0.05, 0.15, 0.3, 0.5):
                # variance-match the AR(2) part: by Parseval var = mean over the full grid of S0
                S0 = 1.0 / denom
                S = (1 - rho) * S0 / S0.mean() + rho
                S = np.maximum(S, 1e-12)
                val = float(0.5 * np.mean(np.log(S) + I / S) + 0.5 * np.log(2 * np.pi))
                if val < best:
                    best = val
    return best


def profile(y_list: list[np.ndarray], a_grid: np.ndarray, gamma_grid: np.ndarray,
            rhos=(0.05, 0.15, 0.3, 0.5)) -> np.ndarray:
    """Profile Whittle NLL over (a, gamma), maximising over the noise fraction for each pair.

    Returns a (len(a_grid), len(gamma_grid)) array: the mean NLL over recordings/neurons.
    """
    out = np.full((len(a_grid), len(gamma_grid)), np.nan)
    for i, a in enumerate(a_grid):
        for j, g in enumerate(gamma_grid):
            if a + g >= 1.98 or a * g >= 0.999:     # keep the AR(2) representation stationary
                continue
            vals = []
            for y in y_list:
                vals.append(min(whittle_nll(y, a, g, rho) for rho in rhos))
            out[i, j] = float(np.mean(vals))
    return out
