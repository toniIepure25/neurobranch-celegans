"""Analytical regression tests for the observation-pole convention (V4 preflight 1.1).

The spectral model used throughout V3 is

    S_y(w) = M(w) Q M(w)^H / |1 - gamma z|^2 + diag(r),   z = exp(-i w),   M = (I - A z)^-1

which corresponds to the one-pole observation filter `c_t = gamma c_{t-1} + x_t`, i.e. transfer function
`H(z) = 1 / (1 - gamma z^-1)`. Under that convention:

* `gamma = 0` is the **identity observation** (`c_t = x_t`, no filter): `S_y = S_x + diag(r)`.
* `gamma = 1` is an **integrator** (`c_t = c_{t-1} + x_t`): a unit root, `|1 - z|^2 = 0` at `w = 0`.

V3's `F0_var1_no_filter` baseline was run with `gamma = 1`. These tests pin the convention so the mistake
cannot recur, and they fail on the pre-fix code path by construction (which is why they are tests of the
*convention*, not of a flag).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

TOOLS_V3 = Path(__file__).resolve().parents[2] / '.research' / 'neurobranch-v3' / 'tools'
sys.path.insert(0, str(TOOLS_V3))
import gate_c_common_objective as C  # noqa: E402


def build_theta(A, Q, R, gamma, free=False):
    N = A.shape[0]
    L = np.linalg.cholesky(Q)
    th = [A.ravel()]
    th.append(np.array([L[a, b] for a in range(N) for b in range(a + 1)]))
    if free:
        th.append(np.array([np.log(gamma / (1 - gamma))]))
    th.append(np.log(R))
    return np.concatenate(th)


def reference_spectrum(A, Q, R, z, gamma):
    N = A.shape[0]
    M = np.linalg.inv(np.eye(N)[None] - z[:, None, None] * A[None])
    S = M @ Q[None] @ np.conj(np.transpose(M, (0, 2, 1)))
    return S / (np.abs(1.0 - gamma * z) ** 2)[:, None, None] + np.diag(R)[None]


def test_identity_observation_equals_var_plus_white_noise():
    """gamma = 0 must reproduce the VAR(1) spectrum plus additive white measurement noise exactly."""
    rng = np.random.default_rng(0)
    N = 4
    A = 0.5 * np.eye(N) + 0.05 * rng.standard_normal((N, N))
    A = A / max(abs(np.linalg.eigvals(A))) * 0.5
    Q = np.eye(N) * 0.2
    R = np.full(N, 0.1)
    z = np.exp(-1j * np.linspace(0.0, np.pi, 17))
    theta = build_theta(A, Q, R, 0.0, free=False)
    C.GAMMA_FIXED = 0.0
    got = C.spectra(theta, N, 1, 'full', False, z)
    want = reference_spectrum(A, Q, R, z, 0.0)
    assert np.max(np.abs(got - want)) < 1e-6, np.max(np.abs(got - want))


def test_gamma_one_is_a_unit_root_at_zero_frequency():
    """gamma = 1 is an integrator: the denominator vanishes at w = 0, so the spectrum diverges there."""
    rng = np.random.default_rng(1)
    N = 3
    A = 0.4 * np.eye(N)
    Q = np.eye(N) * 0.1
    R = np.full(N, 0.05)
    z = np.array([1.0 + 0.0j, np.exp(-0.5j), np.exp(-1.0j)])
    theta = build_theta(A, Q, R, 1.0, free=False)
    C.GAMMA_FIXED = 1.0
    S = C.spectra(theta, N, 1, 'full', False, z)
    # |1 - z|^2 at the first frequency is exactly zero
    assert abs(abs(1.0 - z[0]) ** 2) < 1e-12
    # The division by zero gives a non-finite matrix at w = 0 (and the Hermitian symmetrisation turns inf into
    # nan). That is exactly why this configuration has no stationary initialisation and cannot be scored in the
    # time domain -- the property V3's F0 baseline did not advertise.
    assert not np.isfinite(S[0]).all(), S[0]
    # away from zero frequency the same parameters give a finite spectrum
    assert np.all(np.isfinite(S[1:]))


def test_gamma_zero_and_one_differ_by_the_integrator_factor():
    """The difference between the V3 baseline and the identity baseline is exactly the factor |1-z|^-2."""
    rng = np.random.default_rng(2)
    N = 3
    A = 0.3 * np.eye(N)
    Q = np.eye(N) * 0.1
    R = np.full(N, 0.05)
    z = np.exp(-1j * np.linspace(0.2, np.pi, 9))
    C.GAMMA_FIXED = 0.0
    S0 = C.spectra(build_theta(A, Q, R, 0.0), N, 1, 'full', False, z)
    Sdyn0 = S0 - np.diag(R)[None]
    C.GAMMA_FIXED = 1.0
    S1 = C.spectra(build_theta(A, Q, R, 1.0), N, 1, 'full', False, z)
    Sdyn1 = S1 - np.diag(R)[None]
    want = 1.0 / (np.abs(1.0 - z) ** 2)
    # the model is diagonal here, so compare on the diagonal only (off-diagonal entries are 0/0)
    for i in range(len(z)):
        got = np.diag(Sdyn1[i]) / np.diag(Sdyn0[i])
        assert np.allclose(got, want[i] * np.ones(N), rtol=1e-6, atol=1e-12), (i, got, want[i])


def test_ar1_acf_matches_simulation_for_gamma_zero():
    """Observed autocorrelation with gamma = 0 must match the analytical A^k P form after noise correction."""
    rng = np.random.default_rng(3)
    N = 1
    phi, q, r = 0.7, 1.0, 0.3
    A = np.array([[phi]])
    Q = np.array([[q]])
    R = np.array([r])
    z = np.exp(-1j * np.linspace(0.0, np.pi, 64))
    C.GAMMA_FIXED = 0.0
    S = C.spectra(build_theta(A, Q, R, 0.0), N, 1, 'full', False, z)
    # inverse Fourier transform of the spectrum gives the autocovariance sequence
    acov = np.fft.irfft(S[:, 0, 0], n=2 * (len(z) - 1))
    P = q / (1 - phi ** 2)
    want0 = P + r
    want1 = phi * P
    assert abs(acov[0] - want0) < 1e-6, (acov[0], want0)
    assert abs(acov[1] - want1) < 1e-6, (acov[1], want1)


if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in fns:
        fn()
        print(f'PASS {fn.__name__}')
    print(f'{len(fns)} observation-pole convention tests passed')
