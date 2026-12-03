"""Experimental design: which additional measurements buy the most identifiable precision?

Everything here is a design calculation on the *synthetic* linear-Gaussian class of Phase 4, under stated assumptions. It
answers "how many frames of passive recording versus how many stimulated frames are needed to reach a target standard
error on a coupling parameter" — not "what should be done to a real worm". The assumptions are listed at the end of each
function and repeated in `EXPERIMENTAL_DESIGN.md`.

Two designs:

  passive       -- record the spontaneous series (both units observed), estimate the coupling from the cross-spectrum;
  stimulated    -- stimulate unit `s` with a known impulse every H frames and measure the response of unit `o`.

Information is Fisher information per frame (Whittle/spectral form for the passive design, exact Gaussian form for the
impulse response of the stimulated design). Frames needed for a target standard error are 1 / (target_sd^2 * info), so the
comparison is a ratio of frames.
"""

from __future__ import annotations

import numpy as np

__all__ = ['spectral_density', 'passive_information', 'impulse_information', 'frames_needed',
           'compare_designs', 'excited_information', 'design_grid', 'DESIGN_SYSTEMS']


def spectral_density(system, n_freq: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """S_y(omega) of the observed series from the augmented state-space form."""
    aug = system.augment()
    F, W, H = aug['F'], aug['W'], aug['H']
    omegas = np.linspace(1e-6, np.pi, n_freq)
    m = system.n_y
    S = np.zeros((n_freq, m, m), dtype=complex)
    eye = np.eye(F.shape[0])
    for i, w in enumerate(omegas):
        A = eye - F * np.exp(-1j * w)
        G = np.linalg.solve(A, W)
        # X(e^{iw}) = (I - F e^{-iw})^{-1} W (I - F^T e^{iw})^{-1}+ in the stationary sense
        Sxx = G @ np.linalg.inv(eye - F.T * np.exp(1j * w))
        S[i] = H @ Sxx @ H.T
    S = 0.5 * (S + np.conj(np.transpose(S, (0, 2, 1))))
    return omegas, S


def _perturb(system, which: tuple[int, int], eps: float = 1e-5):
    i, j = which
    plus = _copy_system(system)
    minus = _copy_system(system)
    plus.A[i, j] += eps
    minus.A[i, j] -= eps
    return plus, minus


def _copy_system(system):
    from neurobranch.v6.sufficiency import System
    return System(system.name, system.A.copy(), system.C.copy(), system.Q.copy(), system.R.copy(),
                  system.target, system.note, system.L)


def passive_information(system, which: tuple[int, int], n_freq: int = 512) -> float:
    """Whittle information per frame about A[which] from spontaneous recording of all observed units.

    Assumptions: the observed series is Gaussian and stationary, the spectrum is estimated without leakage, and the
    parameter enters only through the transfer function (no other parameter is unknown). With nuisance parameters the
    information would be lower, so this is an optimistic bound for the passive design.
    """
    omegas, S0 = spectral_density(system, n_freq)
    plus, minus = _perturb(system, which)
    _, Sp = spectral_density(plus, n_freq)
    _, Sm = spectral_density(minus, n_freq)
    dS = (Sp - Sm) / (2 * 1e-5)
    info = 0.0
    for i in range(len(omegas)):
        try:
            Si = np.linalg.inv(S0[i])
        except np.linalg.LinAlgError:
            continue
        D = Si @ dS[i]
        # Whittle: (1/2) tr[(S^{-1} dS)^2] per frequency, averaged over the band
        info += 0.5 * np.real(np.trace(D @ D))
    return float(info / len(omegas))


def impulse_information(system, which: tuple[int, int], stim_unit: int, obs_unit: int, horizon: int = 60,
                        noise_var: float | None = None) -> dict:
    """Information per frame from repeated impulse stimulation of `stim_unit`, observing `obs_unit`.

    Assumption: the stimulus is a unit impulse applied at t = 0 with every other unit at rest, the response is linear, and
    the noise variance is known. The Fisher information for the coupling in one block is sum_t (d mu_t / d c)^2 / sigma^2
    and the per-frame information divides by the block length (stimulus plus horizon).
    """
    noise_var = float(system.R[obs_unit, obs_unit]) if noise_var is None else noise_var
    def response(c_scale: float) -> np.ndarray:
        s = _copy_system(system)
        s.A[which[0], which[1]] *= c_scale
        x = np.zeros(system.n_x)
        x[stim_unit] = 1.0
        out = []
        for _ in range(horizon):
            x = s.A @ x
            out.append(x[obs_unit])
        return np.array(out)
    base = response(1.0)
    eps = 1e-5
    d = (response(1.0 + eps) - response(1.0 - eps)) / (2 * eps)
    info_block = float(np.sum(d ** 2) / noise_var)
    return {'info_per_block': info_block, 'block_length': horizon, 'info_per_frame': info_block / horizon,
            'snr_shape': float(np.sum(base ** 2) / (noise_var * horizon))}


def frames_needed(info_per_frame: float, target_sd: float) -> float:
    if info_per_frame <= 0:
        return float('inf')
    return 1.0 / (target_sd ** 2 * info_per_frame)


def compare_designs(system, which: tuple[int, int], stim_unit: int, obs_unit: int, target_sd: float = 0.02,
                    horizon: int = 60) -> dict:
    passive = passive_information(system, which)
    stim = impulse_information(system, which, stim_unit, obs_unit, horizon=horizon)
    n_passive = frames_needed(passive, target_sd)
    n_stim = frames_needed(stim['info_per_frame'], target_sd)
    return {'system': system.name, 'parameter': f'A[{which[0]},{which[1]}]', 'target_sd': target_sd,
            'passive_info_per_frame': passive, 'stimulated_info_per_frame': stim['info_per_frame'],
            'frames_passive': n_passive, 'frames_stimulated': n_stim,
            'factor_stimulated_better': (n_passive / n_stim) if n_stim > 0 and np.isfinite(n_stim) else float('inf'),
            'horizon': horizon, 'stim_unit': int(stim_unit), 'obs_unit': int(obs_unit)}


def _aug_with_input(system, stim_unit: int, input_var: float):
    """Augmented system with external white-noise input of variance `input_var` added to `stim_unit`.

    Persistent excitation is the mechanism that a stimulation protocol can add: it raises the signal-to-noise ratio of
    the response above what the intrinsic fluctuations provide. A sparse impulse does not add persistent excitation and,
    as the Phase 5 comparison shows, is less informative per frame than passive recording.
    """
    aug = system.augment()
    F, W, H = aug['F'], aug['W'].copy(), aug['H']
    W[stim_unit, stim_unit] += input_var
    S = _lyapunov_local(F, W)
    return {'F': F, 'W': W, 'H': H, 'S': S}


def _lyapunov_local(F, W, iters: int = 20000, tol: float = 1e-13):
    S = np.eye(F.shape[0])
    for _ in range(iters):
        S_new = F @ S @ F.T + W
        if np.max(np.abs(S_new - S)) < tol:
            return 0.5 * (S_new + S_new.T)
        S = S_new
    return 0.5 * (S + S.T)


def _spectral_from(system, F, W, H, n_freq: int = 512):
    omegas = np.linspace(1e-6, np.pi, n_freq)
    m = system.n_y
    S = np.zeros((n_freq, m, m), dtype=complex)
    eye = np.eye(F.shape[0])
    for i, w in enumerate(omegas):
        A = eye - F * np.exp(-1j * w)
        G = np.linalg.solve(A, W)
        Sxx = G @ np.linalg.inv(eye - F.T * np.exp(1j * w))
        S[i] = H @ Sxx @ H.T
    S = 0.5 * (S + np.conj(np.transpose(S, (0, 2, 1))))
    return omegas, S


def excited_information(system, which: tuple[int, int], stim_unit: int, input_var: float,
                        n_freq: int = 512) -> float:
    """Whittle information per frame about A[which] when white-noise excitation of variance `input_var` drives `stim_unit`.

    Assumptions: the external input is statistically independent of the intrinsic noise, the recording is stationary
    under stimulation, and there are no nuisance parameters. Real stimulation brings adaptation, saturation, and
    stimulus artefacts; none of them is modelled, which is why this is a design calculation and not a prediction.
    """
    eps = 1e-5
    def info_for(s):
        aug = _aug_with_input(s, stim_unit, input_var)
        return _spectral_from(s, aug['F'], aug['W'], aug['H'], n_freq), aug['W']
    (om0, S0), _ = info_for(system)
    plus = _copy_system(system); plus.A[which[0], which[1]] += eps
    minus = _copy_system(system); minus.A[which[0], which[1]] -= eps
    (_, Sp), _ = info_for(plus)
    (_, Sm), _ = info_for(minus)
    dS = (Sp - Sm) / (2 * eps)
    info = 0.0
    for i in range(len(om0)):
        try:
            Si = np.linalg.inv(S0[i])
        except np.linalg.LinAlgError:
            continue
        D = Si @ dS[i]
        info += 0.5 * np.real(np.trace(D @ D))
    return float(info / len(om0))


def design_grid(system, which: tuple[int, int], stim_unit: int, target_sd: float = 0.02,
                input_vars=(0.0, 0.05, 0.2, 1.0)) -> dict:
    """Passive (no external input) versus persistent-excitation protocols at several input powers."""
    rows = []
    for v in input_vars:
        info = excited_information(system, which, stim_unit, v)
        rows.append({'input_var': v, 'info_per_frame': info,
                     'frames_needed': frames_needed(info, target_sd)})
    passive_frames = rows[0]['frames_needed']
    for r in rows:
        r['factor_vs_passive'] = (passive_frames / r['frames_needed']) if r['frames_needed'] > 0 else float('inf')
    return {'system': system.name, 'parameter': f'A[{which[0]},{which[1]}]', 'stim_unit': int(stim_unit),
            'target_sd': target_sd, 'rows': rows}


def DESIGN_SYSTEMS():
    """Three systems from the Phase 4 class, each with a coupling parameter that the passive design can see."""
    from neurobranch.v6.sufficiency import _chain, _latent_driver, _timescales
    a = _chain(3)
    b = _latent_driver(4)
    c = _timescales()
    return [('chain3', a, (1, 0), 0), ('latent4', b, (0, 3), 3), ('timescales', c, (2, 0), 0)]
