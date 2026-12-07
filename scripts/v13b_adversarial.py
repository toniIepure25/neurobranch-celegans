"""Adversarial dependence controls A-J for the final metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from neurobranch.evaluation_final import (
    energy_score_fair,
    joint_trajectory_energy,
    variogram_pairs,
    variogram_score_empirical,
)

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
OUT = ROOT / ".research" / "neurobranch-v13-finalization" / "raw"
OUT.mkdir(parents=True, exist_ok=True)
H, N = 6, 2


def cov_iid():
    return np.eye(H * N)


def cov_ar(rho):
    T = np.array([[rho ** abs(i - j) for j in range(H)] for i in range(H)])
    return np.kron(T, np.eye(N))


def cov_spatial(rho):
    C = np.array([[1.0, rho], [rho, 1.0]])
    return np.kron(np.eye(H), C)


def cov_timevar():
    scales = np.linspace(0.5, 2.0, H)
    return np.diag(np.repeat(scales ** 2, N))


def cov_independent_horizons():
    return np.eye(H * N)


def draw(cov, n, rng):
    return rng.multivariate_normal(np.zeros(H * N), cov, size=n).reshape(n, H, N)


def metrics(candidate, y):
    marginal = float(np.mean([energy_score_fair(candidate[:, k, :], y[k]) for k in range(H)]))
    joint = joint_trajectory_energy(candidate, y, estimator="fair")
    tp = variogram_pairs(H, N, "temporal", max_pairs=200)
    sp = variogram_pairs(H, N, "spatial", max_pairs=200)
    return {
        "marginal_energy": marginal,
        "joint_energy": joint,
        "temporal_variogram": variogram_score_empirical(candidate, y, tp),
        "spatial_variogram": variogram_score_empirical(candidate, y, sp),
        "difference_joint_minus_marginal": joint - marginal,
    }


def coverage(candidate, y, level=0.9):
    z = norm.ppf(0.5 + level / 2)
    mean = candidate.mean(0)
    sd = candidate.std(0, ddof=1)
    return float(np.mean(np.abs(y - mean) <= z * sd))


def main():
    rng = np.random.default_rng(20261206)
    reps = 12
    scenarios = [
        ("A_independent_vs_positive_ar", cov_iid(), cov_ar(0.8)),
        ("B_positive_ar_vs_independent", cov_ar(0.8), cov_iid()),
        ("C_negative_ar_vs_independent", cov_ar(-0.5), cov_iid()),
        ("D_correlated_neurons_vs_independent", cov_spatial(0.8), cov_iid()),
        ("E_independent_neurons_vs_correlated", cov_iid(), cov_spatial(0.8)),
        ("F_timevarying_variance_vs_iid", cov_timevar(), cov_iid()),
        ("G_wrong_crosshorizon_cov", cov_ar(0.8), cov_ar(-0.5)),
        ("H_shuffled_horizon_members_vs_joint", cov_ar(0.8), cov_independent_horizons()),
        ("I_correct_marginals_wrong_dynamics", cov_ar(0.8), cov_ar(0.2)),
        ("J_correct_h1_wrong_trajectory", cov_ar(0.8), cov_iid()),
    ]
    out = {"schema": "v13b-adversarial-dependence-v1", "horizon": H, "neurons": N,
           "replicates": reps, "ensemble_members": 600, "scenarios": []}
    for name, true_cov, cand_cov in scenarios:
        rows = []
        for _ in range(reps):
            y = draw(true_cov, 1, rng)[0]
            correct = draw(true_cov, 600, rng)
            wrong = draw(cand_cov, 600, rng)
            mc = metrics(correct, y); mc["marginal_coverage_90"] = coverage(correct, y)
            mw = metrics(wrong, y); mw["marginal_coverage_90"] = coverage(wrong, y)
            rows.append({"correct": mc, "wrong": mw})
        keys = rows[0]["correct"].keys()
        summary = {}
        for k in keys:
            c = np.array([r["correct"][k] for r in rows])
            w = np.array([r["wrong"][k] for r in rows])
            summary[k] = {
                "correct_mean": float(c.mean()), "correct_se": float(c.std(ddof=1) / np.sqrt(reps)),
                "wrong_mean": float(w.mean()), "wrong_se": float(w.std(ddof=1) / np.sqrt(reps)),
                "wrong_minus_correct": float((w - c).mean()),
                "delta_se": float((w - c).std(ddof=1) / np.sqrt(reps)),
            }
        out["scenarios"].append({"name": name, "summary": summary})
    (OUT / "adversarial_dependence.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({s["name"]: {k: round(v["wrong_minus_correct"], 4) for k, v in s["summary"].items()} for s in out["scenarios"]}, indent=2))


if __name__ == "__main__":
    main()
