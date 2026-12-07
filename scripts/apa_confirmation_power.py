"""Power and precision planning from historical paired log-MSE differences."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import nct, t


def plan(differences):
    estimate = float(np.std(differences, ddof=1))
    # Exact chi-square interval is only under an IID Normal model for the six paired log differences.
    from scipy.stats import chi2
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    path = args.archive / "08-distributional-followup/raw/memory/memory_results.json"
    scores = json.loads(path.read_text(encoding="utf-8"))["scores"]["evaluation"]
    a = scores["multiscale_C48_alpha10"]["per_animal_mse"]
    b = scores["multiscale_C192"]["per_animal_mse"]
    if set(a) != set(b):
        raise ValueError("unmatched historical animals")
    diffs = {k: float(np.log(a[k]/b[k])) for k in sorted(a)}
    result = {**plan(np.asarray(list(diffs.values()))), "historical_log_differences": diffs}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["pilot_paired_log_sd"], result["scenarios"])


if __name__ == "__main__":
    main()
