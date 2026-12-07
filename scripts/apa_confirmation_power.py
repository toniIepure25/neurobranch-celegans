"""Power and precision planning from historical paired log-MSE differences."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.stats import binom, chi2, nct, norm, t


def plan(differences):
    estimate = float(np.std(differences, ddof=1))
    # Exact chi-square interval is only under an IID Normal model for the six paired log differences.
    dof = len(differences) - 1
    pilot_sd_ci = estimate * np.sqrt(dof / chi2.ppf([.975, .025], dof))
    alternative = -np.log(1 - .02)
    desired_half_width = -np.log(1 - .01)
    rows = []
    for label, sigma in (("pilot", estimate), ("pilot_x1.5", 1.5*estimate),
                         ("pilot_x2", 2*estimate), ("pilot_normal_ci_upper", pilot_sd_ci[1])):
        n = np.arange(3, 5000)
        crit = t.ppf(.975, n-1)
        noncentrality = alternative * np.sqrt(n) / sigma
        power = nct.sf(crit, n-1, noncentrality) + nct.cdf(-crit, n-1, noncentrality)
        precision = crit * sigma / np.sqrt(n)
        n_power = int(n[np.flatnonzero(power >= .8)[0]])
        n_precision = int(n[np.flatnonzero(precision <= desired_half_width)[0]])
        rows.append({"scenario": label, "paired_log_sd": float(sigma), "power_n": n_power,
                     "precision_n": n_precision, "both_analyzable_animals": max(n_power, n_precision),
                     "recruitment_planning_15pct_ineligible": int(np.ceil(max(n_power, n_precision)/.85))})
    return {
        "historical_animal_count": len(differences),
        "pilot_geometric_relative_gain": float(1 - np.exp(-np.mean(differences))),
        "pilot_paired_log_sd": estimate, "pilot_paired_log_sd_normal_95": pilot_sd_ci.tolist(),
        "target_relative_alternative": .02, "target_approximate_half_width_percentage_points": 1,
        "power": .8, "alpha_two_sided": .05, "scenarios": rows,
    }


def sensitivity(planning, differences):
    n = 35
    df = n - 1
    critical = t.ppf(.975, df)
    threshold = -np.log1p(-planning["target_relative_alternative"])
    needs = []
    for row in planning["scenarios"]:
        sd = row["paired_log_sd"]
        se = sd / np.sqrt(n)
        width = critical * se
        cutoff = df * (threshold / width) ** 2
        effects = []
        for reduction in (0., .01, .02, .03):
            true_mean = -np.log1p(-reduction)
            # Under Normal paired effects, the sample mean and sample SD are independent.
            def rejection_integrand(q):
                boundary = width * np.sqrt(q / df)
                return (norm.sf((boundary - true_mean) / se) + norm.cdf((-boundary - true_mean) / se)) * chi2.pdf(q, df)

            def positive_tail_integrand(q):
                return norm.sf((width * np.sqrt(q / df) - true_mean) / se) * chi2.pdf(q, df)

            reject, _ = quad(rejection_integrand, 0, np.inf, epsabs=1e-10)
            constant_threshold = norm.sf((threshold - true_mean) / se) * chi2.cdf(cutoff, df)
            tail, _ = quad(positive_tail_integrand, cutoff, np.inf, epsabs=1e-10)
            effects.append({"true_geometric_reduction": reduction, "power_against_zero": float(reject),
                            "probability_both_statistical_gates": float(constant_threshold + tail)})
        needs.append({"scenario": row["scenario"], "paired_log_sd": sd, "planned_log_half_width": float(width),
                      "effects": effects})

    attrition = []
    for excluded in (.10, .15, .20, .25):
        eligible = 1 - excluded
        recruits = np.arange(n, 200)
        assurance = binom.sf(n - 1, recruits, eligible)
        attrition.append({"ineligibility": excluded, "expected_analyzable_at_42": 42 * eligible,
                          "probability_at_least_35_from_42": float(binom.sf(n - 1, 42, eligible)),
                          "planning_ceil": int(np.ceil(n / eligible)),
                          "recruits_for_80pct_assurance": int(recruits[np.flatnonzero(assurance >= .8)[0]]),
                          "recruits_for_90pct_assurance": int(recruits[np.flatnonzero(assurance >= .9)[0]])})
    leave_one_out_sd = [float(np.std(np.delete(differences, i), ddof=1)) for i in range(len(differences))]
    return {"analysis_n": n, "expected_effects_normal_iid": needs, "eligibility_binomial_iid": attrition,
            "pilot_leave_one_animal_out_paired_sd_range": [min(leave_one_out_sd), max(leave_one_out_sd)],
            "log_materiality_threshold": float(threshold), "log_precision_target": float(-np.log1p(-.01))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sensitivity", action="store_true", help="add effect, variance and attrition scenarios")
    args = parser.parse_args()
    path = args.archive / "08-distributional-followup/raw/memory/memory_results.json"
    scores = json.loads(path.read_text(encoding="utf-8"))["scores"]["evaluation"]
    a = scores["multiscale_C48_alpha10"]["per_animal_mse"]
    b = scores["multiscale_C192"]["per_animal_mse"]
    if set(a) != set(b):
        raise ValueError("unmatched historical animals")
    diffs = {k: float(np.log(a[k]/b[k])) for k in sorted(a)}
    paired = np.asarray(list(diffs.values()))
    result = {**plan(paired), "historical_log_differences": diffs}
    if args.sensitivity:
        result["sensitivity"] = sensitivity(result, paired)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["pilot_paired_log_sd"], result["scenarios"])


if __name__ == "__main__":
    main()
