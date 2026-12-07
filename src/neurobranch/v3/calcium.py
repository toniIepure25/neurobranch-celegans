"""Calcium observation model for NeuroBranch V3 (Gate B).

A generative model in which latent neural activity and the fluorescent indicator are *separate*
objects:

    s_{t+1} = phi * s_t + eta_t,              eta_t ~ N(0, q)          latent neural activity
    c_{t+1} = (g1 + g2) c_t - g1 g2 c_{t-1} + s_{t+1}                 calcium (bi-exponential)
    y_t     = alpha * c_t + b + drift_t + eps_t,  eps_t ~ N(0, r_t)   fluorescence

with ``g1 = exp(-dt / tau_r)``, ``g2 = exp(-dt / tau_d)``. The calcium recursion is exactly the
discrete convolution with ``h(t) = exp(-t/tau_d) - exp(-t/tau_r)``, i.e. the standard AR(2)
representation of a bi-exponential kernel, so the whole model is a linear-Gaussian state-space model
with state ``x_t = [s_t, c_t, c_{t-1}]``.

Structural note (proved in MATHEMATICAL_FRAMEWORK.md): the model has an exact multiplicative gauge
freedom ``(s, c, alpha, q) -> (k s, k c, alpha / k, k^2 q)``, so ``alpha`` and ``q`` are not separately
identifiable while ``alpha^2 q``, ``phi``, ``tau_r`` and ``tau_d`` are.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "CalciumSpec",
    "biexp_kernel",
    "ar2_coefficients",
    "simulate_calcium",
    "validate_generator",
    "state_space_matrices",
]


@dataclass
class CalciumSpec:
    """Parameters of the generative observation model (time in frames unless noted)."""

    tau_rise: float = 0.30  # frames
    tau_decay: float = 2.00  # frames
    phi: float = 0.90  # latent AR(1) coefficient
    q: float = 0.30  # latent innovation variance
    alpha: float = 1.0  # fluorescence per unit calcium
    baseline: float = 0.0
    trend: float = 0.0  # linear drift per frame
    noise_sd: float = 0.20  # homoscedastic observation sd
    hetero_ratio: float = 1.0  # sd multiplier in the second half of the recording
    saturation: float | None = None  # if set, y = saturation * tanh(y_raw / saturation)
    fps: float | None = None  # physical frame rate, used only for reporting seconds

    def times_seconds(self) -> dict[str, float] | None:
        if not self.fps:
            return None
        return {"tau_rise_s": self.tau_rise / self.fps, "tau_decay_s": self.tau_decay / self.fps}


def biexp_kernel(tau_rise: float, tau_decay: float, n: int = 200) -> np.ndarray:
    """``h(t) = exp(-t/tau_d) - exp(-t/tau_r)`` for t = 0..n-1, peak-normalised to 1."""

    t = np.arange(n, dtype=np.float64)
    h = np.exp(-t / tau_decay) - np.exp(-t / tau_rise)
    peak = h.max()
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError(f"degenerate kernel for tau_rise={tau_rise}, tau_decay={tau_decay}")
    return h / peak


def ar2_coefficients(tau_rise: float, tau_decay: float) -> tuple[float, float]:
    """Return ``(g1, g2)`` with ``g1 = y1 + y2`` and ``g2 = y1 y2`` for the AR(2) calcium recursion."""

    y1 = float(np.exp(-1.0 / tau_rise))
    y2 = float(np.exp(-1.0 / tau_decay))
    return y1 + y2, y1 * y2


def state_space_matrices(spec: CalciumSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(A, g, H)`` for state ``x = [s, c, c_prev]``, noise ``eta`` entering through ``g``."""

    g1, g2 = ar2_coefficients(spec.tau_rise, spec.tau_decay)
    a = np.array(
        [
            [spec.phi, 0.0, 0.0],
            [spec.phi, g1, -g2],
            [0.0, 1.0, 0.0],
        ]
    )
    g = np.array([1.0, 1.0, 0.0])
    h = np.array([0.0, spec.alpha, 0.0])
    return a, g, h


def _obs_noise(n: int, spec: CalciumSpec) -> np.ndarray:
    sd = np.full(n, spec.noise_sd, dtype=np.float64)
    half = n // 2
    sd[half:] *= spec.hetero_ratio
    return sd


def simulate_calcium(
    spec: CalciumSpec,
    n_steps: int,
    *,
    rng: np.random.Generator,
    n_neurons: int = 1,
    events: bool = False,
    missing_frac: float = 0.0,
) -> dict[str, np.ndarray]:
    """Simulate ``n_neurons`` independent neurons.

    ``events=True`` draws ``s_t`` as a Bernoulli-logistic point process (discrete events) instead of a
    graded AR(1); the calcium recursion is unchanged, so the two generators differ only in the latent
    prior — which is exactly the observational-equivalence question Gate B investigates.
    """

    a, g, h = state_space_matrices(spec)
    g1, g2 = a[1, 1], -a[1, 2]
    s_prev = np.zeros(n_neurons)
    c_prev = np.zeros(n_neurons)
    c_prev2 = np.zeros(n_neurons)
    s = np.zeros((n_steps, n_neurons))
    c = np.zeros((n_steps, n_neurons))
    for t in range(1, n_steps):
        if events:
            rate = 1.0 / (1.0 + np.exp(-(spec.phi * s_prev - 1.5)))
            s_t = (rng.random(n_neurons) < rate).astype(np.float64)
        else:
            s_t = spec.phi * s_prev + np.sqrt(spec.q) * rng.standard_normal(n_neurons)
        c_t = g1 * c_prev - g2 * c_prev2 + s_t
        s[t] = s_t
        c[t] = c_t
        s_prev, c_prev2, c_prev = s_t, c_prev, c_t
    s[0], c[0] = s_prev, c_prev
    sd = _obs_noise(n_steps, spec)
    y = c * spec.alpha + spec.baseline + spec.trend * np.arange(n_steps)[:, None]
    y = y + rng.standard_normal(y.shape) * sd[:, None]
    if spec.saturation:
        y = spec.saturation * np.tanh(y / spec.saturation)
    mask = np.ones_like(y, dtype=bool)
    if missing_frac > 0:
        mask = rng.random(y.shape) > missing_frac
    return {"s": s, "c": c, "y": y, "mask": mask, "obs_sd": sd}


def filter_response(spec: CalciumSpec, omega: np.ndarray) -> np.ndarray:
    """Magnitude response of the bi-exponential calcium filter at angular frequencies ``omega``."""

    y1 = np.exp(-1.0 / spec.tau_rise)
    y2 = np.exp(-1.0 / spec.tau_decay)
    z_inv = np.exp(-1j * omega)
    return 1.0 / np.abs((1 - y1 * z_inv) * (1 - y2 * z_inv))


def theoretical_calcium_variance(
    spec: CalciumSpec, *, latent_var: float | None = None, ar1: bool = True, n_fft: int = 1 << 15
) -> float:
    """Stationary variance of the calcium state via the spectral representation.

    ``var(c) = (1/2π) ∫ |H(ω)|² S_s(ω) dω`` with ``S_s`` the spectrum of the latent input: an AR(1)
    with innovation ``q`` when ``ar1`` (the graded generator) or white noise of variance ``latent_var``
    (the Bernoulli generator). Numerically exact, and independent of the state-space Lyapunov route, so
    the two can be cross-checked against each other and against a long simulation.
    """

    omega = 2 * np.pi * np.arange(n_fft) / n_fft
    h = filter_response(spec, omega)
    if ar1:
        spectrum = spec.q / np.abs(1 - spec.phi * np.exp(-1j * omega)) ** 2
    else:
        spectrum = np.full_like(omega, float(latent_var if latent_var is not None else 1.0))
    return float(np.mean(h**2 * spectrum))


def validate_generator(
    returns: dict[str, np.ndarray], spec: CalciumSpec, *, tol: float = 0.35, events: bool = False
) -> list[str]:
    """Cheap degeneracy checks; returns a list of failures (empty means the generator is usable)."""

    problems: list[str] = []
    c, s, y = returns["c"], returns["s"], returns["y"]
    if not np.all(np.isfinite(y)):
        problems.append("non-finite observations")
    if np.abs(y).max() > 1e6:
        problems.append("unbounded observations")
    if c.std() < 1e-6:
        problems.append("degenerate calcium (no activity)")
    if s.std() < 1e-8:
        problems.append("degenerate latent activity")
    if events:
        predicted = theoretical_calcium_variance(spec, latent_var=float(np.mean(s.var(axis=0))), ar1=False)
    else:
        predicted = theoretical_calcium_variance(spec)
    observed = float(np.mean(c.var(axis=0)))
    ratio = observed / max(predicted, 1e-12)
    if not (1 / (1 + tol) < ratio < (1 + tol)):
        problems.append(f"calcium variance off theory by factor {ratio:.2f}")
    h = biexp_kernel(spec.tau_rise, spec.tau_decay)
    peak_t = float(np.argmax(h))
    if not (0 < peak_t < 20 * max(spec.tau_decay, 1.0)):
        problems.append("kernel peak inconsistent with time constants")
    return problems
