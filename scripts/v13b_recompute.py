"""V13-B recomputation of corrected calibration and joint scores for M4/M5.

Uses frozen fitted parameters, the independent reference law, and the final
evaluation_final scoring primitives.  No production metric function is called.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

from neurobranch.evaluation_final import (
    energy_score_empirical,
    energy_score_fair,
    joint_trajectory_energy,
    pit_summary,
    pit_values,
    temporal_variance_contract,
    variogram_pairs,
    variogram_score_empirical,
)
from neurobranch.metric_audit.reference import joint_law
from neurobranch.metric_audit.reconstruct import load_params, load_split

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
AUDIT = ROOT / ".research" / "neurobranch-v13-audit"
OUT = ROOT / ".research" / "neurobranch-v13-finalization" / "raw"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    by, split, _ = load_split()
    test = split["test"]
    Y = {t: by[t].Y[320:] for t in test}
    result = {
        "schema": "v13b-corrected-recompute-v1",
        "scope": "M4/M5 conditional H5 all origins; H20 subset; previously inspected recordings",
        "models": {},
        "notes": [
            "Complete trajectory samples; no independent horizon resampling.",
            "Joint Energy uses time-major H*N flattening and the fair estimator unless labelled empirical.",
            "PIT KS null CDF is Uniform(0,1); V13-A used norm.cdf and produced ~0.501 spuriously.",
        ],
    }
    for mid in ("M4", "M5"):
        p = load_params(mid)
        per_model = {"pit": {}, "scores_h5": [], "scores_h20": [], "coverage_by_recording": {}}
        # Correct PIT and sharpness at H5, all primary origins.
        pits, widths, abs_err = [], [], []
        per_rec_pit = {}
        for te in test:
            yy = Y[te]
            up, ww, ae = [], [], []
            for t in range(8, len(yy) - 21, 12):
                law = joint_law(p["A"], p["G"], p["Q"], np.zeros((47, 47)), p["H"], p["R"], p["offset"],
                                np.r_[yy[t], yy[t] - yy[t - 1], 1.0], 5)
                m, cov = law.means[4], law.covariances[4]
                y = yy[t + 5]
                sd = np.sqrt(np.maximum(np.diag(cov), 1e-300))
                u = pit_values(y, m, sd)
                up.extend(u.tolist())
                ww.append(float(2 * norm.ppf(0.95) * np.mean(sd)))
                ae.extend(np.abs(y - m).tolist())
            pits.extend(up); widths.extend(ww); abs_err.extend(ae)
            per_rec_pit[te] = pit_summary(np.asarray(up))
        pit_u = np.asarray(pits)
        per_model["pit"] = {
            **pit_summary(pit_u),
            "mean_interval_width": float(np.mean(widths)),
            "mean_abs_error": float(np.mean(abs_err)),
            "q90_abs_error": float(np.quantile(abs_err, 0.9)),
            "width_over_q90": float(np.mean(widths) / np.quantile(abs_err, 0.9)),
            "per_recording": per_rec_pit,
        }

        # Joint trajectory scores.
        for h, every in ((5, 1), (20, 3)):
            rows = []
            for te in test:
                yy = Y[te]
                origins = list(range(8, len(yy) - 21, 12))[::every]
                for t in origins:
                    law = joint_law(p["A"], p["G"], p["Q"], np.zeros((47, 47)), p["H"], p["R"], p["offset"],
                                    np.r_[yy[t], yy[t] - yy[t - 1], 1.0], h)
                    rng = np.random.default_rng(20261206 + 1000 * int(mid[1]) + 17 * t + h)
                    S = rng.multivariate_normal(law.joint_mean, law.joint_covariance, size=64).reshape(64, h, 23)
                    y = yy[t:t + h]
                    es_fair = joint_trajectory_energy(S, y, estimator="fair")
                    es_emp = joint_trajectory_energy(S, y, estimator="empirical")
                    es8_fair = energy_score_fair(S[:8].reshape(8, -1), y.reshape(-1))
                    es8_emp = energy_score_empirical(S[:8].reshape(8, -1), y.reshape(-1))
                    marginal = float(np.mean([energy_score_fair(S[:, k, :], y[k]) for k in range(h)]))
                    if h == 5:
                        tp = variogram_pairs(h, 23, "temporal", max_pairs=500)
                        sp = variogram_pairs(h, 23, "spatial", max_pairs=500)
                        st = variogram_pairs(h, 23, "spatiotemporal", max_pairs=500)
                        vt = variogram_score_empirical(S, y, tp)
                        vs = variogram_score_empirical(S, y, sp)
                        vst = variogram_score_empirical(S, y, st)
                    else:
                        vt = vs = vst = None
                    rows.append({
                        "recording": te, "origin": int(t), "h": int(h),
                        "energy_fair_64": es_fair, "energy_empirical_64": es_emp,
                        "energy_fair_8": es8_fair, "energy_empirical_8": es8_emp,
                        "marginal_energy_fair": marginal,
                        "trajectory_minus_marginal": es_fair - marginal,
                        "variogram_temporal": vt, "variogram_spatial": vs,
                        "variogram_spatiotemporal": vst,
                    })
            key = f"scores_h{h}"
            per_model[key] = rows

        def agg(rows, key):
            vals = [r[key] for r in rows if r.get(key) is not None]
            return float(np.mean(vals)) if vals else None
        for key in ("scores_h5", "scores_h20"):
            per_model[key + "_summary"] = {
                k: agg(per_model[key], k)
                for k in ("energy_fair_64", "energy_empirical_64", "energy_fair_8", "energy_empirical_8",
                          "marginal_energy_fair", "trajectory_minus_marginal",
                          "variogram_temporal", "variogram_spatial", "variogram_spatiotemporal")
            }
        result["models"][mid] = per_model
    result["runtime_seconds"] = time.time() - t0
    (OUT / "corrected_scores.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v.get("scores_h5_summary", {}) for k, v in result["models"].items()}, indent=2))
    print("runtime", result["runtime_seconds"])


if __name__ == "__main__":
    main()
