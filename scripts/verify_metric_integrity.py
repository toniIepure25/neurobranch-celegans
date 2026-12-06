"""Bounded synthetic verification for the metric-integrity repair.

Run:
    PYTHONPATH=src python scripts/verify_metric_integrity.py --out result.json

This is not a biological benchmark.  It checks the evaluator against analytic
formulas and independent Monte Carlo draws, and checks that known-defective
implementations are rejected.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import norm

from neurobranch.metric_integrity import (
    CovarianceError,
    ensemble_predictive_variance,
    marginal_coverage,
    nominal_coverage_check,
    predictive_law,
    region_coverage,
    simultaneous_region,
    stationary_covariance,
    trajectory_region,
    var_companion,
    within_trajectory_temporal_variance,
)
from neurobranch.metric_integrity.coverage import GaussianRegion
from neurobranch.metric_integrity.variance import compare_variance_estimates


def wilson(successes: int, n: int, level: float = 0.95) -> dict:
    p = successes / n
    z = float(norm.ppf(0.5 + 0.5 * level))
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {
        "coverage": float(p),
        "standard_error": float(np.sqrt(p * (1 - p) / n)),
        "ci_low": float(max(0.0, centre - half)),
        "ci_high": float(min(1.0, centre + half)),
        "ci_level": level,
        "n": n,
        "successes": successes,
    }


def main(out_path: Path) -> int:
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261206)
    result: dict = {
        "schema_version": "1.0",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": "independent synthetic verification of covariance, coverage and variance metrics",
        "not_a_biological_benchmark": True,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "monte_carlo": {"default_n": 20000, "nominal": 0.90, "seed": 20261206},
    }

    # 1. Analytic covariance cases.
    cases = []
    A, Q, P0, H = 0.8, 0.3, 0.7, 8
    law = predictive_law(A, Q, np.array([[P0]]), H)
    err = 0.0
    for h in range(1, H + 1):
        expected = (A ** (2 * h)) * P0 + sum((A ** (2 * j)) * Q for j in range(h))
        err = max(err, abs(float(law.state_covariances[h, 0, 0]) - expected))
    cases.append({"case": "scalar_ar1_closed_form", "max_abs_error": err, "passed": err < 1e-10})

    law = predictive_law(1.0, 0.4, np.zeros((1, 1)), 10)
    err = max(abs(float(law.state_covariances[h, 0, 0]) - 0.4 * h) for h in range(1, 11))
    cases.append({"case": "random_walk_h_q", "max_abs_error": err, "passed": err < 1e-12})

    A1 = np.array([[0.6, 0.2], [0.1, 0.5]])
    Qv = np.array([[0.3, 0.05], [0.05, 0.2]])
    F, Qs, C, _ = var_companion([A1], Qv)
    P = stationary_covariance(F, Qs)
    law = predictive_law(F, Qs, P, 6, C=C, R=np.zeros((2, 2)))
    err = max(
        float(np.max(np.abs(law.state_covariances[h] - P))) for h in range(1, 7)
    )
    cross_err = float(np.max(np.abs(law.joint_covariance[0:2, 2:4] - P @ F.T)))
    cases.append(
        {
            "case": "stable_var_companion",
            "max_abs_error": max(err, cross_err),
            "cross_horizon_max_abs_error": cross_err,
            "passed": max(err, cross_err) < 1e-9,
        }
    )

    A2 = np.array([[0.8, 0.9], [0.0, 0.7]])
    Q2 = np.array([[0.1, 0.02], [0.02, 0.2]])
    law = predictive_law(A2, Q2, np.eye(2) * 0.4, 7)
    Pcur = np.eye(2) * 0.4
    err = 0.0
    for h in range(1, 8):
        Pcur = A2 @ Pcur @ A2.T + Q2
        err = max(err, float(np.max(np.abs(law.state_covariances[h] - Pcur))))
    cases.append({"case": "nonnormal_recursion", "max_abs_error": err, "passed": err < 1e-11})

    A3 = np.array([[[0.5, 0.0], [0.0, 0.6]], [[0.9, 0.1], [0.0, 0.8]], [[0.7, 0.0], [0.2, 0.5]]])
    Q3 = np.array([np.eye(2) * 0.1, np.eye(2) * 0.2, np.eye(2) * 0.3])
    law = predictive_law(A3, Q3, np.eye(2) * 0.5, 3)
    P1 = A3[0] @ (np.eye(2) * 0.5) @ A3[0].T + Q3[0]
    expected_cross = P1 @ A3[1].T @ A3[2].T
    cross_err = float(np.max(np.abs(law.joint_covariance[0:2, 4:6] - expected_cross)))
    cases.append({"case": "time_varying_cross_horizon", "max_abs_error": cross_err, "passed": cross_err < 1e-11})

    result["analytic_cases"] = cases

    # 2. Nominal coverage on independent draws.
    coverage = {}

    mean = np.zeros(2)
    cov = np.eye(2)
    samples = rng.multivariate_normal(mean, cov, size=20_000)
    marg = marginal_coverage(samples, mean, cov, 0.90)
    region = simultaneous_region(mean, cov, 0.90)
    coverage["simultaneous_single_horizon_bivariate"] = {
        "nominal": 0.90,
        "region_summary": region.summary(),
        **nominal_coverage_check(samples, region, nominal=0.90, tolerance=0.02),
    }
    coverage["all_marginal_event_bivariate"] = {
        "event": marg["all_marginal_event"],
        "nominal_joint_would_be": 0.90,
        "expected_if_independent": 0.81,
        "is_joint_region": False,
    }

    law = predictive_law(0.98, 0.2, np.array([[0.1]]), 10)
    samples = rng.multivariate_normal(law.joint_mean, law.joint_covariance, size=20_000)
    region = trajectory_region(law.means, law.joint_covariance, 0.90)
    coverage["joint_trajectory_h10_scalar"] = {
        "nominal": 0.90,
        "region_summary": region.summary(),
        **nominal_coverage_check(samples, region, nominal=0.90, tolerance=0.02),
    }

    # 3. Deliberately defective implementations.
    q1 = law.covariances[0]
    fixed_q = GaussianRegion(np.zeros(10), np.kron(np.eye(10), q1), 0.90, "fixed_q")
    diag = trajectory_region(law.means, np.diag(np.diag(law.joint_covariance)), 0.90)
    defects = {
        "fixed_one_step_q_at_h10": {
            "coverage": region_coverage(samples, fixed_q),
            "correct_coverage": region_coverage(samples, region),
            "detected": region_coverage(samples, fixed_q) < 0.60,
        },
        "missing_cross_horizon_covariance": {
            "coverage": region_coverage(samples, diag),
            "correct_coverage": region_coverage(samples, region),
            "detected": region_coverage(samples, diag) < 0.86,
        },
    }

    # Observation noise must be added to the observation covariance but not to
    # every cross-horizon block.
    law = predictive_law(0.8, 0.1, np.array([[0.1]]), 1, C=np.array([[1.0]]), R=np.array([[0.9]]))
    samples = rng.multivariate_normal(law.joint_mean, law.joint_covariance, size=20_000)
    wrong = simultaneous_region(law.means[0], np.array([[0.1]]), 0.90)
    defects["observation_noise_omitted"] = {
        "coverage": region_coverage(samples, wrong),
        "correct_coverage": region_coverage(samples, simultaneous_region(law.means[0], law.covariances[0], 0.90)),
        "detected": region_coverage(samples, wrong) < 0.70,
    }
    result["defect_detection"] = defects

    # 4. Singular covariance support.
    law = predictive_law(np.eye(2) * 0.9, np.array([[0.3, 0.0], [0.0, 0.0]]), np.zeros((2, 2)), 4)
    region = trajectory_region(law.means, law.joint_covariance, 0.90)
    on = law.joint_mean.copy()
    on[0] = 0.1
    off = law.joint_mean.copy()
    off[1] = 1e-3
    result["singular_covariance"] = {
        "dimension": int(region.mean.size),
        "rank": region.rank,
        "region_summary": region.summary(),
        "on_support_covered": bool(region.contains(on)),
        "off_support_covered": bool(region.contains(off)),
        "passed": bool(region.contains(on) and not region.contains(off)),
    }

    # 5. Variance contract refusal.
    samp = rng.normal(size=(4000, 5, 3))
    ens = ensemble_predictive_variance(samp, horizon=5)
    within = within_trajectory_temporal_variance(samp)
    mismatch = compare_variance_estimates(ens, within)
    result["variance_contract"] = {
        "ensemble_estimand": ens.estimand,
        "within_estimand": within.estimand,
        "comparable": mismatch["comparable"],
        "ratio": mismatch["ratio"],
        "reason": mismatch["reason"],
        "passed": mismatch["comparable"] is False and mismatch["ratio"] is None,
    }

    # 6. Numerical failure detection.
    numerical = {}
    try:
        GaussianRegion(np.zeros(2), np.array([[1.0, 2.0], [2.0, 1.0]]), 0.90)
    except CovarianceError as exc:
        numerical["non_psd_rejected"] = True
        numerical["message"] = str(exc)
    else:
        numerical["non_psd_rejected"] = False
    try:
        predictive_law(0.9, -1.0, np.zeros((1, 1)), 2)
    except CovarianceError as exc:
        numerical["negative_q_rejected"] = True
        numerical["negative_q_message"] = str(exc)
    else:
        numerical["negative_q_rejected"] = False
    numerical["passed"] = numerical["non_psd_rejected"] and numerical["negative_q_rejected"]
    result["numerical_failures"] = numerical

    result["coverage"] = coverage
    result["all_checks_passed"] = bool(
        all(c["passed"] for c in cases)
        and coverage["simultaneous_single_horizon_bivariate"]["passes"]
        and coverage["joint_trajectory_h10_scalar"]["passes"]
        and all(v["detected"] for v in defects.values())
        and result["singular_covariance"]["passed"]
        and result["variance_contract"]["passed"]
        and numerical["passed"]
    )
    result["runtime_seconds"] = round(time.perf_counter() - t0, 3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out_path), "all_checks_passed": result["all_checks_passed"]}, indent=2))
    return 0 if result["all_checks_passed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(main(args.out))
