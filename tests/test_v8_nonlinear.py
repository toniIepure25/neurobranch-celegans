"""Smoke tests for N8-N10 and the M3-M7 ladder."""

from __future__ import annotations

import numpy as np

from neurobranch.v8.baseline import Scaler
from neurobranch.v8.extensions import fit_m3, fit_m4, fit_m5, fit_m6, fit_m7
from neurobranch.v8.models import fit_m2
from neurobranch.v8.nonlinear import make_extended
from neurobranch.v8.systems import make_n


def test_extended_systems_simulate_and_particle_predict():
    for fam in ('N8', 'N9', 'N10'):
        system = make_extended(fam, 0)
        rng = np.random.default_rng(0)
        U = rng.uniform(-1, 1, (120, system.k))
        Y = system.simulate(120, U, seed=1)
        assert Y.shape == (120, system.m) and np.isfinite(Y).all()
        p = system.particle_predict(Y, U, 100, 2, n=200, seed=2)
        assert p['mean'].shape == (2, system.m)
        assert np.isfinite(p['mean']).all() and np.isfinite(p['cov']).all()


def test_m3_to_m7_predict_finite():
    system = make_n('N5', 0)
    rng = np.random.default_rng(0)
    U = rng.uniform(-1, 1, (600, 1))
    Y = system.simulate(600, U, seed=1)
    sc = Scaler.fit(Y); Ys = sc.apply(Y)
    base = fit_m2(Ys, U, r=4)
    models = [fit_m3(Ys, U, r=4, base=base.meta['base_model']),
              fit_m4(Ys, U, r=4),
              fit_m5(Ys, U, r=4),
              fit_m6(Ys, U, r=4),
              fit_m7(Ys, U, r=4, epochs=10)]
    models[-1].n_particles = 80
    for model in models:
        p = model.predict(Ys, U, 500, 2)
        assert p['mean'].shape == (2, system.m)
        assert np.isfinite(p['mean']).all() and np.isfinite(p['cov']).all()
