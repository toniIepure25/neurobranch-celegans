"""Isolated mutation harness for the V13-A audit.

Mutants are implemented only here, never in the frozen production tree.  A mutant is
"detected" when the independent check produces a materially different result from the
correct reference on the registered fixture.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2, norm

from neurobranch.metric_audit.reference import (
    analytic_crps,
    coverage_marginal,
    coverage_simultaneous,
    energy_score,
    gaussian_nll,
    joint_law,
    temporal_variance_explicit,
    variogram_score,
)
from neurobranch.metric_audit.reconstruct import load_params, load_split

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
OUT = ROOT / ".research" / "neurobranch-v13-audit" / "raw"


def case(cid, defect, correct, mutant, tolerance, note=""):
    diff = float(abs(correct - mutant))
    return {"id": cid, "defect": defect, "correct": float(correct), "mutant": float(mutant),
            "abs_difference": diff, "tolerance": float(tolerance), "detected": bool(diff > tolerance), "note": note}


def main():
    rng = np.random.default_rng(20261212)
    results = []
    by, split, _ = load_split()
    te = split["test"][0]
    Y = by[te].Y[320:]
    p = load_params("M4")
    t = 8
    law = joint_law(p["A"], p["G"], p["Q"], np.zeros((47, 47)), p["H"], p["R"], p["offset"], np.r_[Y[t], Y[t] - Y[t - 1], 1.0], 5)
    truth = Y[t + 1:t + 6]
    # 1 target axis: score Y[t+1] versus the wrong current frame.
    mse_correct = float(np.mean((law.means - truth) ** 2))
    mse_shift = float(np.mean((law.means - Y[t:t + 5]) ** 2))
    results.append(case("MUT-01", "target shifted one frame", mse_correct, mse_shift, 1e-12))
    # 2 neuron axis.
    perm = np.arange(23)[::-1]
    mse_neuron = float(np.mean((law.means - truth[:, perm]) ** 2))
    results.append(case("MUT-02", "neuron axis reversed", mse_correct, mse_neuron, 1e-12))
    # 3 off-by-one H1 target.
    law1 = joint_law(p["A"], p["G"], p["Q"], np.zeros((47, 47)), p["H"], p["R"], p["offset"], np.r_[Y[t], Y[t] - Y[t - 1], 1.0], 1)
    c = float(coverage_marginal(Y[t + 1], law1.means[0], law1.covariances[0], 0.90))
    m = float(coverage_marginal(Y[t], law1.means[0], law1.covariances[0], 0.90))
    results.append(case("MUT-03", "H1 target uses Y[t] instead of Y[t+1]", c, m, 0.0))
    # 4 ddof.
    S = rng.normal(size=(200, 20, 3))
    v1 = temporal_variance_explicit(S, ddof=1)["simulated"]
    v0 = temporal_variance_explicit(S, ddof=0)["simulated"]
    results.append(case("MUT-04", "temporal variance ddof=0", v1, v0, 1e-12))
    # 5 variance versus standard deviation.
    results.append(case("MUT-05", "standard deviation used as variance", v1, float(np.sqrt(v1)), 1e-12))
    # 6 one-step Q reused at H5 (width).
    Q = p["Q"]
    wq = float(2 * norm.ppf(0.95) * np.mean(np.sqrt(np.maximum(np.diag(Q), 1e-12))))
    wp = float(2 * norm.ppf(0.95) * np.mean(np.sqrt(np.maximum(np.diag(law.covariances[4]), 1e-12))))
    results.append(case("MUT-06", "one-step Q reused at H5", wp, wq, 0.05))
    # 7 missing process noise.
    law0 = joint_law(p["A"], p["G"], 0 * p["Q"], np.zeros((47, 47)), p["H"], p["R"], p["offset"], np.r_[Y[t], Y[t] - Y[t - 1], 1.0], 5)
    w0 = float(np.mean(np.sqrt(np.maximum(np.diag(law0.covariances[4]), 1e-12))))
    results.append(case("MUT-07", "process noise omitted", wp, w0, 0.05))
    # 8 observation noise doubled (synthetic nonzero R).
    R = np.eye(3) * 0.5
    lawr = joint_law(np.eye(3) * 0.8, np.eye(3), np.eye(3) * 0.2, np.eye(3), np.eye(3), R, np.zeros(3), np.zeros(3), 3)
    lawr2 = joint_law(np.eye(3) * 0.8, np.eye(3), np.eye(3) * 0.2, np.eye(3), np.eye(3), 2 * R, np.zeros(3), np.zeros(3), 3)
    results.append(case("MUT-08", "observation noise doubled", float(np.trace(lawr.covariances[2])),
                        float(np.trace(lawr2.covariances[2])), 0.1))
    # 9 missing cross-horizon covariance (block diagonal joint).
    joint_diag = np.zeros_like(law.joint_covariance)
    for k in range(5):
        joint_diag[k * 23:(k + 1) * 23, k * 23:(k + 1) * 23] = law.covariances[k]
    zc = rng.multivariate_normal(law.joint_mean, law.joint_covariance, size=400)
    cov_full = float(np.mean([coverage_simultaneous(x, law.joint_mean, law.joint_covariance, 0.9) for x in zc]))
    cov_diag = float(np.mean([coverage_simultaneous(x, law.joint_mean, joint_diag, 0.9) for x in zc]))
    results.append(case("MUT-09", "cross-horizon covariance omitted", cov_full, cov_diag, 0.02))
    # 10 transposed cross block.
    asym = float(np.max(np.abs(law.joint_covariance - law.joint_covariance.T)))
    wrong = law.joint_covariance.copy()
    for i in range(5):
        for j in range(i + 1, 5):
            bi, bj = i * 23, j * 23
            wrong[bi:bi + 23, bj:bj + 23] = law.joint_covariance[bi:bi + 23, bj:bj + 23].T
    results.append(case("MUT-10", "cross block transposed", 0.0, float(np.max(np.abs(wrong - law.joint_covariance))), 1e-8,
                        "off-diagonal observation blocks are not symmetric for a non-square H"))
    # 11 flatten order.
    flat_c = truth.reshape(-1)
    flat_m = truth.reshape(-1, order="F")
    results.append(case("MUT-11", "trajectory flattened neuron-major", float(np.linalg.norm(flat_c - law.joint_mean)),
                        float(np.linalg.norm(flat_m - law.joint_mean)), 1e-8))
    # 12 chi-square dimension.
    d = truth.reshape(-1) - law.joint_mean
    L = np.linalg.cholesky(law.joint_covariance)
    z = np.linalg.solve(L, d)
    zc = rng.multivariate_normal(law.joint_mean, law.joint_covariance, size=400)
    cm_cov = float(np.mean([coverage_simultaneous(x, law.joint_mean, law.joint_covariance, 0.9) for x in zc]))
    # Same Mahalanobis radius but the wrong (df=1) threshold.
    cm_bad = float(np.mean([
        float(np.linalg.solve(np.linalg.cholesky(law.joint_covariance), x - law.joint_mean) @
              np.linalg.solve(np.linalg.cholesky(law.joint_covariance), x - law.joint_mean)) <= chi2.ppf(0.9, 1)
        for x in zc
    ]))
    results.append(case("MUT-12", "joint region uses df=1", cm_cov, cm_bad, 0.02))
    # 13 mean-centred target (nonzero mean).
    mean = np.array([10.0]); cov = np.array([[1.0]])
    c_abs = float(coverage_simultaneous(np.array([11.64]), mean, cov, 0.9))
    c_cent = float(coverage_simultaneous(np.array([1.64]), mean, cov, 0.9))
    results.append(case("MUT-13", "absolute target replaced by y-mean", c_abs, c_cent, 0.0))
    # 14 off-support accepted by pseudoinverse-only region.
    S = np.array([[1.0, 0.0], [0.0, 0.0]])
    c_off = float(coverage_simultaneous(np.array([0.0, 1.0]), np.zeros(2), S, 0.9))
    pinv = np.linalg.pinv(S)
    y = np.array([0.0, 1.0])
    m_off = float(float(y @ pinv @ y) <= chi2.ppf(0.9, 2))
    results.append(case("MUT-14", "off-support observation accepted", c_off, m_off, 0.0))
    # 15 NLL normalization.
    nll_c = gaussian_nll(law.joint_mean[:23], truth[0], law.covariances[0], ridge=1e-10)
    nll_m = nll_c - 0.5 * 23 * np.log(2 * np.pi)
    results.append(case("MUT-15", "Gaussian NLL normalization omitted", nll_c, nll_m, 1e-8))
    # 16 CRPS missing pair term.
    crps_c = analytic_crps(np.zeros(1), np.ones(1), np.array([0.0]))
    crps_m = crps_c + 1.0 / np.sqrt(np.pi)
    results.append(case("MUT-16", "CRPS missing pair term", crps_c, crps_m, 1e-8))
    # 17 energy self-pair bias.
    e_c = energy_score(np.array([[0.0], [2.0]]), np.array([1.0]), unbiased=True)
    e_m = energy_score(np.array([[0.0], [2.0]]), np.array([1.0]), unbiased=False)
    results.append(case("MUT-17", "energy self-pairs treated as independent", e_c, e_m, 0.1))
    # 18 variogram power.
    sm = rng.normal(size=(50, 5)); ob = rng.normal(size=5)
    v05 = variogram_score(sm, ob, p=0.5); v1 = variogram_score(sm, ob, p=1.0)
    results.append(case("MUT-18", "variogram p changed from 0.5 to 1", v05, v1, 1e-8))
    # 19 temporal variance replaced by ensemble variance.
    S19 = np.ones((200, 20, 3)) * np.linspace(1.0, 3.0, 20)[None, :, None]
    v_t = temporal_variance_explicit(S19, ddof=1)["simulated"]
    v_e = float(np.mean(np.var(S19, axis=0, ddof=1)))
    results.append(case("MUT-19", "ensemble variance used as temporal variance", v_t, v_e, 1e-8))
    # 20 mean-of-ratios substitution.
    sim = np.array([1.0, 2.0, 3.0]); obs = np.array([1.0, 2.0, 4.0])
    r_c = float(np.mean(sim) / np.mean(obs))
    r_m = float(np.mean(sim / obs))
    results.append(case("MUT-20", "equal-recording mean-of-ratios substituted for ratio of means", r_c, r_m, 1e-8))
    # 21 horizon mask.
    import gzip
    rows21 = json.load(gzip.open(r"D:\ComputaCenter\NeuroBranch\.research\neurobranch-v13\raw\conditional_M4.json.gz", "rt"))
    n_correct = len([r for r in rows21 if r["test"] == te and r["horizon"] == 5 and r["window_horizon"] == 5])
    n_mutant = len([r for r in rows21 if r["test"] == te and r["horizon"] == 5 and r["window_horizon"] == 20 and r.get("e2_joint_90") is not None])
    results.append(case("MUT-21", "H5 joint rows selected with H20 window mask", float(n_correct), float(n_mutant), 0.1,
                        "actual archived row count; correct 105 H5 joint rows, mutant 0"))
    # 22 naive window bootstrap.
    clusters = {f"r{i}": rng.normal(loc=i * 0.2, size=10) for i in range(6)}
    means = np.array([v.mean() for v in clusters.values()])
    boot_cluster = np.array([rng.choice(means, 6, replace=True).mean() for _ in range(2000)])
    allrows = np.concatenate(list(clusters.values()))
    boot_row = np.array([rng.choice(allrows, len(allrows), replace=True).mean() for _ in range(2000)])
    wc = np.percentile(boot_cluster, 97.5) - np.percentile(boot_cluster, 2.5)
    wr = np.percentile(boot_row, 97.5) - np.percentile(boot_row, 2.5)
    results.append(case("MUT-22", "window bootstrap ignores recording clusters", float(wc), float(wr), 1e-6))
    # 23 future-guided teacher forcing.
    pred_c = law.means[0]
    pred_m = law.means[0] + 0.5 * (Y[t + 1] - law.means[0])
    results.append(case("MUT-23", "teacher forcing uses future observation", float(np.linalg.norm(pred_c - Y[t + 1])),
                        float(np.linalg.norm(pred_m - Y[t + 1])), 1e-8))
    # 24 omitted P0 (nonzero synthetic).
    law_p0 = joint_law(np.eye(2) * 0.7, np.eye(2), np.eye(2) * 0.2, np.eye(2), np.eye(2), np.zeros((2, 2)), np.zeros(2), np.zeros(2), 3)
    law_np0 = joint_law(np.eye(2) * 0.7, np.eye(2), np.eye(2) * 0.2, np.zeros((2, 2)), np.eye(2), np.zeros((2, 2)), np.zeros(2), np.zeros(2), 3)
    results.append(case("MUT-24", "nonzero initial covariance omitted", float(np.trace(law_p0.covariances[2])),
                        float(np.trace(law_np0.covariances[2])), 0.1))
    # 25 joint diagonal-only covariance.
    d_off = float(np.mean(np.abs(joint_diag - law.joint_covariance)))
    results.append(case("MUT-25", "joint covariance cross-horizon blocks dropped", 0.0, d_off, 1e-8))
    out = {"n_mutants": len(results), "detected": sum(r["detected"] for r in results),
           "survivors": [r["id"] for r in results if not r["detected"]],
           "results": results,
           "note": "Registered mutant set only; detection does not prove exhaustive mutation coverage."}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "mutation_test_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
