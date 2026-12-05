import numpy as np

from neurobranch.v11.lyapunov import find_certificate
from neurobranch.v11.stochastic import fit_local, shrink_cov, corr_cov


class _M:
    k = 1
    d = 2

    def F(self, u):
        return np.eye(2) * (0.5 + 0.05 * float(u[0]))


def test_certificate_identity_system():
    c = find_certificate(_M(), target=0.99, restarts=1)
    assert c['success']
    assert c['gamma'] < 0.99
    assert np.all(np.linalg.eigvalsh(c['P']) > 0)


def test_covariances_psd():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    for S in (shrink_cov(X), corr_cov(X)):
        assert np.all(np.linalg.eigvalsh(S) >= -1e-10)


def test_stochastic_rollout_finite_and_shaped():
    rng = np.random.default_rng(0)
    Y = np.cumsum(rng.normal(size=(300, 3)) * 0.1, axis=0)
    m = fit_local(Y, 'P0', K=3)
    s = m.simulate(Y[:50], 20, 8, seed=1)
    assert s.shape == (8, 20, 3)
    assert np.isfinite(s).all()
