import importlib.util
from pathlib import Path

import numpy as np

from neurobranch.apa.distribution import GaussianMixture
from neurobranch.evaluation_final import joint_trajectory_energy


def _script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_fair_energy_uses_v14_distinct_pairs_formula():
    law = GaussianMixture.normal(np.zeros((1, 4)), np.ones((1, 4)), np.eye(4))
    y = np.array([[.4, -.1, .2, 0]])
    rng = np.random.default_rng(42)
    samples = law.draw(rng.random((1, 12)), rng.standard_normal((1, 12, 4)), np.linalg.cholesky(law.covariances))
    scores = law.score(y, 2, 2, 42, members=12)
    np.testing.assert_allclose(scores["fair_energy"],
                               joint_trajectory_energy(samples.reshape(12, 2, 2), y.reshape(2, 2)))
    np.testing.assert_allclose(scores["joint_nll"], 2 * np.log(2 * np.pi) + .5 * (y**2).sum())


def test_sign_covariance_preserves_marginals_and_local_mixture():
    samples = _script("apa_distributional_value")
    group, bit = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    y = np.array([[.1, 1.1, -.4, -.3]] * 4)
    laws = samples.exact_references("temporal", group, bit)
    full, local, product = laws.values()
    np.testing.assert_array_equal(full.covariances[:, :, :2, :2], np.broadcast_to(np.eye(2), (4, 1, 2, 2)))
    f, l, p = [law.score(y, 2, 2, 123, members=4) for law in (full, local, product)]
    np.testing.assert_allclose(f["crps"], l["crps"], atol=1e-14)
    np.testing.assert_allclose(p["marginal_nll"], l["marginal_nll"], atol=1e-14)
    assert not np.allclose(l["joint_nll"], p["joint_nll"])
    np.testing.assert_allclose(l["joint_nll"], -np.logaddexp(-f["joint_nll"][0], -f["joint_nll"][1]) + np.log(2))


def test_online_decision_is_invariant_to_unreleased_outcomes():
    router = _script("apa_delayed_regimes")
    state = np.ones((1, 24), dtype=int)
    pop = np.ones_like(state, dtype=float)
    before = np.ones_like(pop)
    after = before.copy()
    after[:, 9:] = -1
    gate = np.array([0, 1])
    w0, _ = router.forecast_weights(state, pop, before, gate)
    w1, _ = router.forecast_weights(state, pop, after, gate)
    np.testing.assert_array_equal(w0[:, :, :13], w1[:, :, :13])
    assert np.any(w0[5:, :, 13:] != w1[5:, :, 13:])


def test_switching_oracle_matches_small_brute_force_case():
    from itertools import product

    router = _script("apa_delayed_regimes")
    e = np.array([[[1., 1., 0., 0.]], [[0., 0., 1., 1.]]])
    expected = min(sum(e[policy[t], 0, t] for t in range(4)) for policy in product((0, 1), repeat=4)
                   if sum(left != right for left, right in zip(policy, policy[1:])) <= 1)
    np.testing.assert_allclose(router.switching_loss(e, switches=1), expected)


def test_acquisition_does_not_consume_readings_to_select():
    frontier = _script("apa_information_frontier")
    availability = np.array([[False, True, True], [True, True, True]])
    selected = frontier.request(np.arange(3), 1, np.array([1, 0]), availability, np.ones(3), True)
    np.testing.assert_array_equal(selected, [[False, True, False], [False, False, False]])
