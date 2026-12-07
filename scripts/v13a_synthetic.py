"""Synthetic ground-truth suite S0-S14 for the independent evaluator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2, norm

from neurobranch.metric_audit.reference import (
    ac1,
    coverage_marginal,
    coverage_simultaneous,
    coverage_trajectory_cholesky,
    energy_score,
    joint_law,
    temporal_variance_explicit,
    variogram_score,
)

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
OUT = ROOT / ".research" / "neurobranch-v13-audit" / "raw"


def evaluate(true_law, model_law, n=1200, level=0.9, seed=0):
    rng = np.random.default_rng(seed)
    Y = rng.multivariate_normal(true_law.joint_mean, true_law.joint_covariance, size=n)
    H, m = true_law.means.shape
    marg, sim, joint = [], [], []
    for y in Y:
        yy = y.reshape(H, m)
        mm = model_law.means
        cc = model_law.covariances
        vals = []
        for k in range(H):
            vals.append(np.mean(np.abs(yy[k] - mm[k]) <= norm.ppf(0.95) * np.sqrt(np.maximum(np.diag(cc[k]), 0))))
        marg.append(np.mean(vals))
        sim.append(np.mean([coverage_simultaneous(yy[k], mm[k], cc[k], level) for k in range(H)]))
        joint.append(coverage_trajectory_cholesky(yy.reshape(-1), model_law.joint_mean, model_law.joint_covariance, level))
    return {"marginal": float(np.mean(marg)), "simultaneous": float(np.mean(sim)), "joint": float(np.mean(joint)),
            "n": n, "H": H, "m": m}


def law(A, G, Q, P0, H, R, offset, x0, T):
    return joint_law(A, G, Q, P0, H, R, offset, x0, T)


def main():
    rows = []
    I = np.eye(1)
    # S0 constant: degenerate truth, exact point prediction; coverage defined by degenerate support.
    l0 = law(np.zeros((1, 1)), I, np.zeros((1, 1)), np.zeros((1, 1)), I, np.zeros((1, 1)), np.zeros(1), np.zeros(1), 5)
    rows.append({"scenario": "S0", "check": "constant/degenerate", "expected": "exact point support",
                 "observed": {"mean": 0.0, "cov": float(l0.joint_covariance.max())}, "pass": bool(np.allclose(l0.joint_covariance, 0)),
                 "note": "NLL undefined; coverage of a degenerate law is a support statement, not a calibration estimate."})
    # S1 iid
    l1 = law(np.zeros((1, 1)), I, I, np.zeros((1, 1)), I, np.zeros((1, 1)), np.zeros(1), np.zeros(1), 5)
    e1 = evaluate(l1, l1, seed=1)
    rows.append({"scenario": "S1", "check": "correct iid marginal/joint", "expected": 0.90,
                 "observed": e1, "pass": abs(e1["joint"] - .9) < .035, "note": ""})
    # S2 AR1 correct vs independent-diagonal joint
    A = np.array([[0.8]]); Q = np.array([[0.4]]); P0 = np.array([[1.0]])
    l2 = law(A, I, Q, P0, I, np.zeros((1, 1)), np.zeros(1), np.zeros(1), 5)
    diag = np.diag(np.diag(l2.joint_covariance))
    e2 = evaluate(l2, l2, seed=2)
    e2d = evaluate(l2, type(l2)(l2.means, l2.covariances, l2.joint_mean, diag, l2.state_covariances), seed=2)
    rows.append({"scenario": "S2", "check": "AR(1) cross-horizon covariance", "expected": "correct joint 0.90; diagonal-only lower",
                 "observed": {"correct": e2, "diagonal_only": e2d}, "pass": e2["joint"] > e2d["joint"] + .05, "note": ""})
    # S3 random walk
    A3 = np.eye(1); Q3 = np.array([[0.2]]); P03 = np.zeros((1, 1))
    l3 = law(A3, I, Q3, P03, I, np.zeros((1, 1)), np.zeros(1), np.zeros(1), 5)
    e3 = evaluate(l3, l3, seed=3)
    rows.append({"scenario": "S3", "check": "random-walk covariance", "expected": 0.90, "observed": e3,
                 "pass": abs(e3["joint"] - .9) < .035, "note": ""})
    # S4 near unit root
    A4 = np.array([[0.99]]); Q4 = np.array([[0.1]]); P04 = np.array([[1.0]])
    l4 = law(A4, I, Q4, P04, I, np.zeros((1, 1)), np.zeros(1), np.zeros(1), 5)
    e4 = evaluate(l4, l4, seed=4)
    rows.append({"scenario": "S4", "check": "near-unit-root propagation", "expected": 0.90, "observed": e4,
                 "pass": abs(e4["joint"] - .9) < .035, "note": ""})
    # S5 VAR 2D
    A5 = np.array([[0.7, 0.2], [-0.1, 0.6]]); Q5 = np.array([[0.3, 0.1], [0.1, 0.2]])
    H5 = np.eye(2); P05 = np.eye(2)
    l5 = law(A5, np.eye(2), Q5, P05, H5, np.zeros((2, 2)), np.zeros(2), np.zeros(2), 5)
    e5 = evaluate(l5, l5, seed=5)
    rows.append({"scenario": "S5", "check": "cross-unit VAR covariance", "expected": 0.90, "observed": e5,
                 "pass": abs(e5["joint"] - .9) < .035, "note": ""})
    # S6 latent SSM 2 -> 3
    A6 = np.array([[0.8, 0.1], [0.0, 0.5]]); Q6 = np.eye(2) * 0.2; P06 = np.eye(2)
    H6 = np.array([[1.0, 0.0], [0.2, 1.0], [0.5, -0.3]]); R6 = np.eye(3) * 0.1
    l6 = law(A6, np.eye(2), Q6, P06, H6, R6, np.zeros(3), np.zeros(2), 5)
    e6 = evaluate(l6, l6, seed=6)
    rows.append({"scenario": "S6", "check": "latent-to-observation SSM", "expected": 0.90, "observed": e6,
                 "pass": abs(e6["joint"] - .9) < .04, "note": ""})
    # S7 rank-deficient observation map
    A7 = np.eye(2) * 0.8; Q7 = np.eye(2) * 0.2; P07 = np.diag([1.0, 0.0])
    H7 = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]); R7 = np.zeros((3, 3))
    l7 = law(A7, np.eye(2), Q7, P07, H7, R7, np.zeros(3), np.zeros(2), 5)
    e7 = evaluate(l7, l7, seed=7)
    off = coverage_simultaneous(np.array([0.0, 0.0, 1.0]), l7.means[0], l7.covariances[0], 0.9)
    rows.append({"scenario": "S7", "check": "rank-deficient support", "expected": "nominal on support; off-support false",
                 "observed": {"coverage": e7, "off_support": off}, "pass": (not off) and abs(e7["marginal"] - .9) < .06, "note": ""})
    # S8 time-varying process noise: constant model
    # Build a true joint with horizon-dependent Q by direct block assembly; use a simple AR1.
    T = 5
    true_means = np.zeros((T, 1))
    true_cov = np.zeros((T, T))
    var = 0.0
    for i in range(T):
        var += (0.2 + 0.35 * i)
        for j in range(T):
            true_cov[i, j] = var if i == j else 0.0
    # Correlated AR1 approximation with time-varying innovation.
    for i in range(T):
        for j in range(i + 1):
            true_cov[i, j] = true_cov[j, i] = (0.8 ** (i - j)) * sum((0.8 ** (2 * (min(i, j) - k))) * (0.2 + .35 * k) for k in range(min(i, j) + 1))
    from types import SimpleNamespace
    true8 = SimpleNamespace(means=true_means, covariances=np.array([true_cov[k:k+1, k:k+1] for k in range(T)]),
                            joint_mean=np.zeros(T), joint_covariance=true_cov, state_covariances=None)
    model8 = law(np.array([[0.8]]), I, np.array([[0.35]]), np.array([[0.35 / (1 - .64)]]), I, np.zeros((1, 1)), np.zeros(1), np.zeros(1), T)
    e8 = evaluate(true8, model8, seed=8)
    rows.append({"scenario": "S8", "check": "time-varying innovation vs constant model", "expected": "constant model undercovers",
                 "observed": e8, "pass": e8["joint"] < .88, "note": "True covariance is heteroscedastic across horizons."})
    # S9 heteroscedastic observation noise
    true9_mean = np.zeros((T, 2))
    true9_cov = np.zeros((T * 2, T * 2))
    for i in range(T):
        true9_cov[i*2:(i+1)*2, i*2:(i+1)*2] = np.diag([0.2 + .3*i, 0.2 + .3*i])
    true9_cov += np.kron(np.eye(T), 0.05 * np.ones((2, 2)))
    true9 = SimpleNamespace(means=true9_mean, covariances=np.array([true9_cov[k*2:(k+1)*2, k*2:(k+1)*2] for k in range(T)]),
                            joint_mean=np.zeros(T*2), joint_covariance=true9_cov, state_covariances=None)
    model9 = law(np.zeros((2, 2)), np.eye(2), np.eye(2) * 0.2, np.zeros((2, 2)), np.eye(2), np.eye(2) * 0.2, np.zeros(2), np.zeros(2), T)
    e9 = evaluate(true9, model9, seed=9)
    rows.append({"scenario": "S9", "check": "heteroscedastic observation noise", "expected": "constant model undercovers",
                 "observed": e9, "pass": e9["joint"] < .88, "note": ""})
    # S10 rank-deficient joint; off-support target.
    S10 = np.zeros((3, 3)); S10[0, 0] = 1.0
    rows.append({"scenario": "S10", "check": "pseudoinverse off-support", "expected": "reject off-support",
                 "observed": {"on": coverage_simultaneous(np.array([0.0, 0.0, 0.0]), np.zeros(3), S10, .9),
                              "off": coverage_simultaneous(np.array([0.0, 1.0, 0.0]), np.zeros(3), S10, .9)},
                 "pass": (not coverage_simultaneous(np.array([0.0, 1.0, 0.0]), np.zeros(3), S10, .9)), "note": ""})
    # S11 oscillator
    th = 0.35
    A11 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) * 0.98
    l11 = law(A11, np.eye(2), np.eye(2) * 0.02, np.eye(2), np.eye(2), np.zeros((2, 2)), np.zeros(2), np.zeros(2), 12)
    e11 = evaluate(l11, l11, seed=11)
    rows.append({"scenario": "S11", "check": "oscillatory temporal dependence", "expected": 0.90, "observed": e11,
                 "pass": abs(e11["joint"] - .9) < .04, "note": ""})
    # S12 non-normal innovations: t3 innovations, Gaussian evaluator with matching covariance.
    rng = np.random.default_rng(12)
    H12, n12 = 10, 6000
    tdraw = rng.standard_t(2, size=(n12, H12)) / np.sqrt(2.0)
    x = np.cumsum(tdraw, axis=1)
    mu = x.mean(0); cov = np.cov(x, rowvar=False)
    cov = cov + 1e-8 * np.eye(H12)
    inside = []
    for row in x[:500]:
        inside.append(coverage_trajectory_cholesky(row, mu, cov, .9))
    rows.append({"scenario": "S12", "check": "non-normal innovations under Gaussian law", "expected": "Gaussian 90% region miscalibrated",
                 "observed": {"joint_coverage": float(np.mean(inside))}, "pass": abs(np.mean(inside) - .9) > .02,
                 "note": "Heavy-tailed innovations; this is a specification stress test, not a claim that all non-normal data fail."})
    # S13 same per-horizon marginals, different temporal order.
    rng = np.random.default_rng(13)
    base = rng.normal(size=(200, 8, 2)) + np.sin(np.arange(8))[None, :, None]
    perm = rng.permutation(8)
    permuted = base[:, perm, :]
    obs13 = base[0].copy()
    obs13p = obs13[perm].copy()
    v1 = float(np.mean([variogram_score(base[:, k, :], obs13[k]) for k in range(8)]))
    v2 = float(np.mean([variogram_score(permuted[:, k, :], obs13p[k]) for k in range(8)]))
    e1 = float(np.mean([energy_score(base[:, k, :], obs13[k]) for k in range(8)]))
    e2 = float(np.mean([energy_score(permuted[:, k, :], obs13p[k]) for k in range(8)]))
    a1 = float(np.mean([ac1(base[i]) for i in range(50)]))
    a2 = float(np.mean([ac1(permuted[i]) for i in range(50)]))
    rows.append({"scenario": "S13", "check": "marginal-only scores vs temporal order",
                 "expected": "variogram/energy unchanged, AC1 changes",
                 "observed": {"variogram_original": v1, "variogram_permuted": v2, "energy_original": e1,
                              "energy_permuted": e2, "ac1_original": a1, "ac1_permuted": a2},
                 "pass": abs(v1-v2) < 1e-9 and abs(e1-e2) < 1e-9 and abs(a1-a2) > .02, "note": ""})
    # S14 same temporal variance, wrong cross-neuron coupling.
    rng = np.random.default_rng(14)
    S1 = rng.normal(size=(300, 6, 2))
    theta = 0.6
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    S2 = np.einsum("nhj,jk->nhk", S1, rot)  # trace of temporal covariance preserved; cross-neuron pairs change
    tv1 = temporal_variance_explicit(S1)["simulated"]; tv2 = temporal_variance_explicit(S2)["simulated"]
    obs14 = S1[0].copy()
    v1 = float(np.mean([variogram_score(S1[:, k, :], obs14[k]) for k in range(6)]))
    v2 = float(np.mean([variogram_score(S2[:, k, :], obs14[k]) for k in range(6)]))
    rows.append({"scenario": "S14", "check": "same temporal variance, wrong cross-neuron coupling",
                 "expected": "temporal variance same; variogram changes",
                 "observed": {"temporal_variance_1": tv1, "temporal_variance_2": tv2, "variogram_1": v1, "variogram_2": v2},
                 "pass": abs(tv1-tv2) < 1e-9 and abs(v1-v2) > 1e-8, "note": ""})
    out = {"scenarios": rows, "n_scenarios": len(rows), "n_pass": sum(r["pass"] for r in rows),
           "note": "Synthetic evaluator-verification suite; not a model benchmark or biological result."}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "synthetic_ground_truth_results.json").write_text(
        json.dumps(out, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)),
        encoding="utf-8",
    )
    print(json.dumps(out, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)))


if __name__ == "__main__":
    main()
