"""V13-B mutation checks for the final evaluation layer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_1samp, norm

from neurobranch.evaluation_final import (
    EvaluationSpec,
    InterfaceError,
    MetricRequest,
    energy_score_empirical,
    energy_score_fair,
    joint_trajectory_energy,
    pit_summary,
    pit_values,
    variogram_pairs,
    variogram_score_empirical,
    within_trajectory_variance,
)
from neurobranch.evaluation_final.benchmark import run_benchmark_case
from neurobranch.evaluation_final.inference import cluster_bootstrap_ci, iid_window_se

OUT = Path(r"D:\ComputaCenter\NeuroBranch\.research\neurobranch-v13-finalization\raw")
OUT.mkdir(parents=True, exist_ok=True)


def case(mid, mutation, correct, mutant, tol, note=""):
    diff = abs(float(correct) - float(mutant))
    return {"id": mid, "mutation": mutation, "correct": float(correct), "mutant": float(mutant),
            "abs_difference": diff, "tolerance": tol, "detected": bool(diff > tol), "note": note}


def main():
    rng = np.random.default_rng(20261206)
    S = rng.normal(size=(48, 6, 3))
    y = rng.normal(size=(6, 3))
    out = []
    joint = joint_trajectory_energy(S, y, estimator="fair")
    marginal = float(np.mean([energy_score_fair(S[:, k, :], y[k]) for k in range(6)]))
    out.append(case("MUT-J1", "marginal score labelled joint trajectory", joint, marginal, 1e-6,
                    "joint and marginal estimands are not interchangeable"))
    S_ind = np.stack([rng.permutation(S[:, k, :]) for k in range(S.shape[1])], axis=1)
    out.append(case("MUT-J2", "independent horizon resampling", joint,
                    joint_trajectory_energy(S_ind, y, estimator="fair"), 1e-6,
                    "destroys cross-horizon member assignment"))
    emp = energy_score_empirical(S, y)
    fair = energy_score_fair(S, y)
    out.append(case("MUT-J3", "incorrect Energy pairwise denominator", fair, emp, 1e-6,
                    "empirical self-pairs vs fair U-statistic"))
    out.append(case("MUT-J4", "biased estimator silently compared with fair", fair, emp, 1e-6,
                    "same difference, different estimand label"))
    tp = variogram_pairs(6, 3, "temporal", max_pairs=500)
    sp = variogram_pairs(6, 3, "spatial", max_pairs=500)
    out.append(case("MUT-J5", "incorrect temporal variogram pairs", variogram_score_empirical(S, y, tp),
                    variogram_score_empirical(S, y, sp), 1e-9,
                    "temporal and spatial pair sets differ"))
    within = float(np.mean(within_trajectory_variance(S)))
    pooled = float(np.mean(np.var(S.reshape(-1, S.shape[2]), axis=0, ddof=1)))
    out.append(case("MUT-J6", "mixed within vs pooled variance estimand", within, pooled, 1e-9,
                    "pooled removes trajectory-level centering"))
    u = pit_values(y, np.zeros_like(y), np.ones_like(y))
    u_bad = pit_values(y, np.full_like(y, 0.5), np.ones_like(y))
    out.append(case("MUT-J7", "incorrect PIT centering", float(np.mean(u)), float(np.mean(u_bad)), 1e-6,
                    "nonzero predictive mean must shift PIT"))
    ks_correct = pit_summary(u)["ks_statistic"]
    ks_bad = float(ks_1samp(u.ravel(), norm.cdf).statistic)
    out.append(case("MUT-J8", "incorrect PIT CDF (normal vs uniform null)", ks_correct, ks_bad, 0.1,
                    "norm.cdf on PIT values is not the uniformity null"))
    rec = {f"r{i}": 0.5 + 0.4 * (i % 2) for i in range(6)}
    ci = cluster_bootstrap_ci(rec, n_boot=2000)
    cluster_width = ci["high"] - ci["low"]
    iid_width = 2 * 1.96 * iid_window_se(np.array(list(rec.values())))
    out.append(case("MUT-J9", "naive IID window inference", cluster_width, iid_width, 1e-9,
                    "cluster interval must not be replaced by window-level SE"))
    # The iid width is usually narrower; record detection as a difference, not a direction.
    sp = EvaluationSpec(model_id="M4", dataset_id="s", recording_id="r", statistical_unit="recording",
                        prediction_mode="conditional", information_contract="past", forecast_origin=10,
                        context_length=8, horizon=3, target_population="3", predictive_law="joint",
                        units="a.u.", axis_semantics="time-major", missing_data_mask="none",
                        score_estimator="fair", aggregation="per-recording", seed=1)
    bad = MetricRequest(metric_id="v13.energy.8member.selfpair", estimand="joint", axis="joint_trajectory", normalization="euclidean")
    try:
        run_benchmark_case(sp, bad, S, y)
        rejected = 0.0
    except InterfaceError:
        rejected = 1.0
    out.append(case("MUT-J10", "superseded metric accepted at benchmark call site", 1.0, 1.0 - rejected, 0.5,
                    "benchmark adapter must fail closed; mutant value 1 means acceptance"))
    result = {"schema": "v13b-mutation-results-v1", "n_mutants": len(out),
              "detected": sum(1 for r in out if r["detected"]), "survivors": [r["id"] for r in out if not r["detected"]],
              "results": out}
    (OUT / "mutation_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
