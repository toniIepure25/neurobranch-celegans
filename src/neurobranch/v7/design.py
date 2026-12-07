"""Probe designs E0-E8 for resource-matched identification.

Every design produces a unit-variance-renormalised input sequence of length `T` with a matched budget, so that comparisons
are at equal stimulation energy rather than equal sample count. The designs differ in spectral content and in whether they
can be randomised against the state:

    E0 passive           no input at all: the identified set stays unbounded (the control that must fail)
    E1 iid random        white noise
    E2 blocked epochs    pulses clustered in blocks, separated by silence
    E3 spaced impulses   single pulses at a fixed interval
    E4 paired impulses   pulse pairs with a swept gap: taps slow and fast time constants
    E5 chirp             swept-frequency sinusoid: persistent excitation across a band
    E6 PRBS              pseudo-random binary sequence: broadband, the standard system-identification choice
    E7 closed loop       probe triggered by recent activity: endogenous, therefore confounded by construction
    E8 greedy D-optimal  rows chosen greedily to maximise the determinant of the design Gram, using the fitted model
"""

from __future__ import annotations

import numpy as np

__all__ = ['DESIGNS', 'make_input', 'matched', 'matched_triple', 'response_error']

DESIGNS = ['E0', 'E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'E8', 'E9']


def matched(u: np.ndarray, energy: float) -> np.ndarray:
    """Rescale to a fixed total energy: the resource that stimulation actually costs."""
    u = np.asarray(u, dtype=float).reshape(-1)
    cur = np.sqrt(np.sum(u ** 2))
    if cur < 1e-12:
        return u
    return u * (np.sqrt(energy) / cur)


def matched_triple(u: np.ndarray, energy: float, duration: int, peak: float) -> np.ndarray:
    """Match energy, number of active frames and peak amplitude.

    Keeps the `duration` largest-magnitude entries, sets them to `peak`, and rescales; because a `duration`-sparse
    vector at amplitude `peak` has energy `duration * peak^2`, the three targets are compatible only when
    `energy = duration * peak^2`. The function enforces peak and duration and returns the attainable energy, with the
    caller responsible for choosing a compatible triple. This is deliberate: silently rescaling after clipping would
    make a "matched" comparison false.
    """
    u = np.asarray(u, dtype=float).reshape(-1)
    if duration <= 0 or peak <= 0:
        raise ValueError('duration and peak must be positive')
    keep = np.argsort(-np.abs(u))[:duration]
    out = np.zeros_like(u)
    out[keep] = np.sign(u[keep]) * peak
    target_energy = duration * peak ** 2
    if abs(target_energy - energy) > 1e-6 * max(1.0, energy):
        raise ValueError(f'incompatible triple: duration*peak^2={target_energy}, energy={energy}')
    return out


def make_input(name: str, T: int, seed: int = 0, energy: float | None = None,
               activity: np.ndarray | None = None, design_matrix: np.ndarray | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    energy = float(T) if energy is None else energy
    if name == 'E0':
        return np.zeros(T)
    if name == 'E1':
        return matched(rng.standard_normal(T), energy)
    if name == 'E2':
        u = np.zeros(T)
        for start in range(0, T, 50):
            u[start:start + 5] = rng.standard_normal(5)
        return matched(u, energy)
    if name == 'E3':
        u = np.zeros(T)
        u[::20] = 1.0
        return matched(u, energy)
    if name == 'E4':
        u = np.zeros(T)
        t = 0
        gap = 2
        while t < T - gap - 1:
            u[t] = 1.0
            u[t + gap] = 1.0
            t += gap + 6
            gap = 2 + (gap % 8)
        return matched(u, energy)
    if name == 'E5':
        t = np.arange(T)
        f0, f1 = 0.01, 0.45
        phase = 2 * np.pi * (f0 * t + 0.5 * (f1 - f0) * t ** 2 / T)
        return matched(np.sin(phase), energy)
    if name == 'E6':
        # maximal-length sequence approximated by a random binary sequence with a fixed seed: broadband and
        # non-repetitive at the scales that matter here
        u = rng.choice([-1.0, 1.0], size=T)
        return matched(u, energy)
    if name == 'E7':
        if activity is None:
            raise ValueError('E7 requires the observed activity to trigger on')
        a = np.asarray(activity, dtype=float).reshape(-1)[:T]
        trigger = np.zeros(T)
        level = np.quantile(a, 0.8)
        trigger[1:] = (a[:-1] > level).astype(float)
        return matched(trigger, energy)
    if name == 'E8':
        if design_matrix is None:
            raise ValueError('E8 requires the candidate design matrix')
        X = np.asarray(design_matrix, dtype=float)
        selected = []
        gram = np.zeros((X.shape[1], X.shape[1]))
        for _ in range(min(X.shape[0], max(4, X.shape[1]))):
            best, best_val = None, -np.inf
            for i in range(X.shape[0]):
                if i in selected:
                    continue
                g = gram + np.outer(X[i], X[i])
                val = np.linalg.slogdet(g + 1e-9 * np.eye(g.shape[0]))[1]
                if val > best_val:
                    best, best_val = i, val
            selected.append(best)
            gram = gram + np.outer(X[best], X[best])
        u = np.zeros(X.shape[0])
        u[selected] = 1.0
        return matched(u, energy)
    if name == 'E9':
        # Randomised closed loop: half of the probe slots are activity-triggered, half are exogenous random slots.
        # The arm is assigned by a coin flip independent of the state, so the mixed policy is randomised rather than
        # endogenously selected as in E7. Duration and peak are matched to the energy-matched E7 design.
        if activity is None:
            raise ValueError('E9 requires the observed activity to trigger on')
        a = np.asarray(activity, dtype=float).reshape(-1)[:T]
        level = np.quantile(a, 0.8)
        trigger = np.zeros(T)
        trigger[1:] = (a[:-1] > level).astype(float)
        duration = int(trigger.sum())
        if duration == 0:
            return np.zeros(T)
        peak = np.sqrt(energy / duration)
        arm = rng.random(T) < 0.5
        keep = (trigger > 0) & arm
        n_keep = int(keep.sum())
        remaining = duration - n_keep
        if remaining > 0:
            candidates = np.setdiff1d(np.arange(T), np.where(keep)[0])
            extra = rng.choice(candidates, size=min(remaining, len(candidates)), replace=False)
            keep[extra] = True
        u = keep.astype(float) * peak
        return u
    raise ValueError(f'unknown design {name}')


def response_error(estimated: np.ndarray, truth: np.ndarray) -> float:
    """Relative error of a response estimate, with an explicit refusal when the truth is invisible."""
    t = np.linalg.norm(truth)
    if t < 1e-9:
        return float('nan')
    return float(np.linalg.norm(estimated - truth) / t)
