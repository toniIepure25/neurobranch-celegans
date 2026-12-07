"""Synthetic ground-truth laboratory for NeuroBranch V2.

Every system returns ``(sequences, meta)`` where ``sequences`` is a list of
``[T, N]`` arrays (one per animal) and ``meta`` carries the ground truth needed to ask
whether a model recovered the mechanism it was designed for. Systems are deliberately
small (N = 6--12, T = 1,600, 6 animals) so that a full comparison costs minutes.

The point is falsification, not decoration: each system exists because one V2 component
claims to handle it. If the component cannot recover the mechanism here, its failure on
real data is an implementation or optimisation problem, not a data limit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "linear_var",
    "coupled_oscillator",
    "switching_regimes",
    "lowrank_sparse",
    "calcium_observation",
    "observationally_equivalent_pair",
    "SYSTEMS",
]


@dataclass
class System:
    name: str
    sequences: list[np.ndarray]
    meta: dict = field(default_factory=dict)
    description: str = ""


def _stable_matrix(n: int, spectral_radius: float, rng: np.random.Generator, sparsity: float = 0.0) -> np.ndarray:
    A = rng.standard_normal((n, n)) / np.sqrt(n)
    if sparsity > 0:
        mask = rng.random((n, n)) < sparsity
        A = A * mask
    eig = np.max(np.abs(np.linalg.eigvals(A)))
    return A * (spectral_radius / max(eig, 1e-9))


def linear_var(n: int = 8, animals: int = 6, frames: int = 1600, *, seed: int = 0, noise: float = 0.2) -> System:
    rng = np.random.default_rng(seed)
    A = _stable_matrix(n, 0.9, rng, sparsity=0.5)
    seqs = []
    for _ in range(animals):
        x = np.zeros((frames, n))
        for t in range(1, frames):
            x[t] = A @ x[t - 1] + noise * rng.standard_normal(n)
        seqs.append(x.astype(np.float32))
    return System("S1-linear", seqs, {"A": A}, "linear VAR(1): the target of M01r")


def coupled_oscillator(n: int = 8, animals: int = 6, frames: int = 1600, *, seed: int = 1, noise: float = 0.1) -> System:
    """Stuart-Landau ring: each neuron has a 2-D phase oscillator with nonlinear coupling."""

    rng = np.random.default_rng(seed)
    assert n % 2 == 0
    omega = np.linspace(0.08, 0.22, n // 2)
    coupling = 0.15
    seqs = []
    for _ in range(animals):
        theta = rng.uniform(0, 2 * np.pi, n // 2)
        r = rng.uniform(0.4, 0.9, n // 2)
        x = np.zeros((frames, n))
        for t in range(frames):
            dx = r * np.cos(theta)
            dy = r * np.sin(theta)
            x[t, 0::2], x[t, 1::2] = dx, dy
            # Stuart-Landau with nearest-neighbour phase coupling
            dr = r * (1 - r**2) + coupling * (np.roll(r, 1) - r)
            dth = omega + coupling * np.sin(np.roll(theta, 1) - theta)
            r = np.clip(r + 0.02 * dr + noise * rng.standard_normal(n // 2) * 0.1, 0.05, 2.0)
            theta = theta + 0.02 * dth
        seqs.append(x.astype(np.float32))
    return System("S2-oscillator", seqs, {"omega": omega, "coupling": coupling}, "nonlinear limit-cycle dynamics; M08/M11 must beat M01r")


def switching_regimes(n: int = 8, animals: int = 6, frames: int = 1600, *, seed: int = 2, dwell: int = 40) -> System:
    rng = np.random.default_rng(seed)
    A1 = _stable_matrix(n, 0.95, rng, sparsity=0.5)
    A2 = _stable_matrix(n, 0.80, rng, sparsity=0.5)
    seqs, regimes = [], []
    for _ in range(animals):
        x = np.zeros((frames, n))
        state = 0
        reg = np.zeros(frames, dtype=int)
        for t in range(1, frames):
            if rng.random() < 1.0 / dwell:
                state = 1 - state
            A = A1 if state == 0 else A2
            x[t] = A @ x[t - 1] + 0.2 * rng.standard_normal(n)
            reg[t] = state
        seqs.append(x.astype(np.float32))
        regimes.append(reg)
    return System("S3-switching", seqs, {"A1": A1, "A2": A2, "regimes": regimes}, "two regimes: the target of the operator bank")


def lowrank_sparse(n: int = 10, animals: int = 6, frames: int = 1600, *, seed: int = 3, rank: int = 2) -> System:
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((n, rank)) / np.sqrt(n)
    V = rng.standard_normal((rank, n)) / np.sqrt(rank)
    S = _stable_matrix(n, 0.5, rng, sparsity=0.1)
    S = 0.5 * (S + S.T)  # symmetric sparse part: keeps the structure, avoids transient blow-up
    A = 0.5 * (U @ V) + 0.4 * S
    A = A * (0.9 / max(np.max(np.abs(np.linalg.eigvals(A))), 1e-9))
    seqs = []
    for _ in range(animals):
        x = np.zeros((frames, n))
        for t in range(1, frames):
            x[t] = A @ x[t - 1] + 0.15 * rng.standard_normal(n)
        seqs.append(x.astype(np.float32))
    return System("S4-lowrank+sparse", seqs, {"A": A, "rank": rank}, "low-rank plus sparse operator; test M02/M03")


def calcium_observation(n: int = 8, animals: int = 6, frames: int = 1600, *, seed: int = 4, tau: float = 0.7) -> System:
    """Spike-driven latent dynamics observed through a causal exponential kernel."""

    rng = np.random.default_rng(seed)
    A = _stable_matrix(n, 0.90, rng, sparsity=0.4)
    seqs, spikes_all = [], []
    baseline = -2.2  # keeps the logistic rate in a physiological 0.03-0.35 range
    for _ in range(animals):
        s = np.zeros((frames, n))
        s[0] = (rng.random(n) < 0.1).astype(float)
        for t in range(1, frames):
            drive = A @ s[t - 1] + baseline
            rate = 1.0 / (1.0 + np.exp(-drive))  # Bernoulli-logistic point process
            s[t] = (rng.random(n) < rate).astype(float)
        c = np.zeros((frames, n))
        for t in range(1, frames):
            c[t] = tau * c[t - 1] + s[t]
        seqs.append((c + 0.05 * rng.standard_normal(c.shape)).astype(np.float32))
        spikes_all.append(s)
    return System(
        "S5-calcium",
        seqs,
        {"A": A, "tau": tau, "spikes": spikes_all, "link": "bernoulli-logistic", "baseline": baseline},
        "Bernoulli-logistic spiking dynamics observed through a causal exponential kernel",
    )


def observationally_equivalent_pair(n: int = 4, animals: int = 6, frames: int = 1600, *, seed: int = 5) -> tuple[System, System]:
    """Two systems with identical observational statistics, different intervention effects.

    Both are stationary Gaussians with the same covariance; they differ in the direction
    in which an intervention on neuron 0 propagates.
    """

    rng = np.random.default_rng(seed)
    A1 = np.eye(n) * 0.6
    A1[0, :] = 0.5  # neuron 0 drives everyone
    A2 = np.eye(n) * 0.6
    A2[:, 0] = 0.5  # everyone drives neuron 0

    def simulate(A: np.ndarray) -> list[np.ndarray]:
        out = []
        for _ in range(animals):
            x = np.zeros((frames, n))
            for t in range(1, frames):
                x[t] = A @ x[t - 1] + 0.3 * rng.standard_normal(n)
            out.append(x.astype(np.float32))
        return out

    s1 = System("S6-outward", simulate(A1), {"A": A1}, "intervention on 0 propagates outward")
    s2 = System("S6-inward", simulate(A2), {"A": A2}, "intervention on 0 is absorbed; same marginal covariance")
    return s1, s2


SYSTEMS = {
    "S1": linear_var,
    "S2": coupled_oscillator,
    "S3": switching_regimes,
    "S4": lowrank_sparse,
    "S5": calcium_observation,
}
