"""Coverage, PIT and sharpness audit for M4/M5."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_1samp, norm

from neurobranch.metric_audit.reference import (
    coverage_marginal,
    coverage_simultaneous,
    coverage_trajectory_cholesky,
    joint_law,
)
from neurobranch.metric_audit.reconstruct import load_params, load_split

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
V13 = ROOT / ".research" / "neurobranch-v13"
OUT = ROOT / ".research" / "neurobranch-v13-audit" / "raw"


def cluster(vals, seed=20261206):
    x = np.asarray(vals, float)
    rng = np.random.default_rng(seed)
    boot = rng.choice(x, size=(5000, x.size), replace=True).mean(1)
    return {"mean": float(x.mean()), "low": float(np.percentile(boot, 2.5)), "high": float(np.percentile(boot, 97.5)),
            "n_clusters": int(x.size)}


def main():
    by, split, _ = load_split()
    test = split["test"]
    Y = {t: by[t].Y[320:] for t in test}
    out = {"per_recording": {}, "mc_nominal": {}, "pit": {}, "sharpness": {}}
    for mid in ("M4", "M5"):
        p = load_params(mid)
        rows = json.load(gzip.open(V13 / "raw" / f"conditional_{mid}.json.gz", "rt"))
        per = {}
        for h in (5, 20):
            recs = {}
            for te in test:
                rr = [r for r in rows if r["test"] == te and r["horizon"] == h and r["window_horizon"] == 20]
                jr = [r for r in rows if r["test"] == te and r["horizon"] == h and r["window_horizon"] == h]
                recs[te] = {
                    "marginal": float(np.mean([r["e1_marginal_90"] for r in rr])),
                    "simultaneous": float(np.mean([r["e1_simultaneous_90"] for r in rr])),
                    "joint": float(np.mean([r["e2_joint_90"] for r in jr])),
                    "n_origins": len(rr),
                    "n_joint_origins": len(jr),
                }
            per[str(h)] = {"per_recording": recs,
                           "marginal": cluster([v["marginal"] for v in recs.values()]),
                           "simultaneous": cluster([v["simultaneous"] for v in recs.values()]),
                           "joint": cluster([v["joint"] for v in recs.values()])}
        out["per_recording"][mid] = per

        # Monte Carlo: draw from the model's own H5 law at one origin per recording.
        mc = {"marginal": [], "simultaneous": [], "joint": []}
        for te in test:
            yy = Y[te]
            t = 8
            law = joint_law(p["A"], p["G"], p["Q"], np.zeros((47, 47)), p["H"], p["R"], p["offset"],
                            np.r_[yy[t], yy[t] - yy[t - 1], 1.0], 5)
            rng = np.random.default_rng(20261213)
            S = rng.multivariate_normal(law.joint_mean, law.joint_covariance, size=1500).reshape(-1, 5, 23)
            mc["marginal"].append(float(np.mean([
                np.mean([coverage_marginal(y[k], law.means[k], law.covariances[k], 0.90) for k in range(5)]) for y in S
            ])))
            mc["simultaneous"].append(float(np.mean([
                np.mean([coverage_simultaneous(y[k], law.means[k], law.covariances[k], 0.90) for k in range(5)]) for y in S
            ])))
            mc["joint"].append(float(np.mean([coverage_trajectory_cholesky(y.reshape(-1), law.joint_mean, law.joint_covariance, 0.90) for y in S])))
        out["mc_nominal"][mid] = {
            "marginal": cluster(mc["marginal"]), "simultaneous": cluster(mc["simultaneous"]),
            "joint": cluster(mc["joint"]), "note": "Draws are from the model law; expected ~0.90 if the implementation is correct.",
        }

        # PIT and sharpness on all H5 origins, one row per unit/origin.
        hp = 5
        pit = []
        widths = []
        abs_err = []
        for te in test:
            yy = Y[te]
            for t in range(8, len(yy) - 21, 12):
                law = joint_law(p["A"], p["G"], p["Q"], np.zeros((47, 47)), p["H"], p["R"], p["offset"],
                                np.r_[yy[t], yy[t] - yy[t - 1], 1.0], hp)
                m, cov = law.means[hp - 1], law.covariances[hp - 1]
                y = yy[t + hp]
                sd = np.sqrt(np.maximum(np.diag(cov), 1e-300))
                pit.extend(norm.cdf((y - m) / sd).tolist())
                widths.append(float(2 * norm.ppf(0.95) * np.mean(sd)))
                abs_err.extend(np.abs(y - m).tolist())
        pit = np.asarray(pit)
        ks = ks_1samp(pit, norm.cdf)
        out["pit"][mid] = {
            "h": hp, "n": int(pit.size), "mean": float(pit.mean()), "median": float(np.median(pit)),
            "fraction_below_0.05": float(np.mean(pit < 0.05)), "fraction_above_0.95": float(np.mean(pit > 0.95)),
            "ks_statistic": float(ks.statistic), "ks_p_value_descriptive_only": float(ks.pvalue),
            "note": "PIT values are dependent across overlapping origins/units; the KS p-value is not a valid population test.",
        }
        out["sharpness"][mid] = {
            "h": hp, "mean_interval_width": float(np.mean(widths)),
            "mean_abs_error": float(np.mean(abs_err)), "q90_abs_error": float(np.quantile(abs_err, 0.9)),
            "width_over_q90": float(np.mean(widths) / np.quantile(abs_err, 0.9)),
            "note": "Coverage above nominal with a width much larger than the 90th percentile of absolute error is over-sharpness.",
        }
    (OUT / "coverage_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
