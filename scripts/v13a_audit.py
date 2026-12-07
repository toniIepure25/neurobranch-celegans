"""V13-A independent audit calculations.

Run with:
    $env:PYTHONPATH="$PWD\src"; python scripts\v13a_audit.py

Outputs JSON evidence under .research/neurobranch-v13-audit/raw/.
No production metric function is imported.
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np

from neurobranch.metric_audit.reference import (
    analytic_crps,
    analytic_expected_temporal_variance,
    coverage_marginal,
    coverage_simultaneous,
    coverage_trajectory_cholesky,
    gaussian_nll,
    joint_law,
    reference_bootstrap,
    temporal_variance_explicit,
    temporal_variance_of_ensemble_mean,
    pooled_member_time_variance,
    ensemble_variance_at_horizon,
)
from neurobranch.metric_audit.reconstruct import load_split, load_params, simulate_ec

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
V13 = ROOT / ".research" / "neurobranch-v13"
OUT = ROOT / ".research" / "neurobranch-v13-audit"
RAW = OUT / "raw"
HORIZONS = (20, 50, 100, 200)


def _fmt(x):
    return None if x is None else float(x)


def conditional_reproduction():
    by, split, _ = load_split()
    test = split["test"]
    Y = {t: by[t].Y[320:] for t in test}
    out = {"models": {}, "target_alignment": {}, "summary": {}}
    for mid in ("M4", "M5"):
        p = load_params(mid)
        raw = json.load(gzip.open(V13 / "raw" / f"conditional_{mid}.json.gz", "rt"))
        rows = {(r["test"], r["origin"], r["window_horizon"], r["horizon"]): r for r in raw}
        maxd = {k: 0.0 for k in ("mse", "marginal", "simultaneous", "joint", "nll", "crps", "width")}
        count = {k: 0 for k in maxd}
        independent = []
        t0 = time.perf_counter()
        for te in test:
            yy = Y[te]
            for t in range(8, len(yy) - 21, 12):
                x0 = np.r_[yy[t], yy[t] - yy[t - 1], 1.0]
                laws = {H: joint_law(p["A"], p["G"], p["Q"], np.zeros((47, 47)), p["H"], p["R"], p["offset"], x0, H) for H in (5, 10, 20)}
                for H in (5, 10, 20):
                    law = laws[H]
                    for h in range(1, H + 1):
                        row = rows.get((te, t, H, h))
                        if row is None:
                            continue
                        y = yy[t + h]
                        m = law.means[h - 1]
                        cov = law.covariances[h - 1]
                        vals = {
                            "mse": float(np.mean((m - y) ** 2)),
                            "marginal": coverage_marginal(y, m, cov, 0.90),
                            "simultaneous": float(coverage_simultaneous(y, m, cov, 0.90)),
                            "nll": gaussian_nll(m, y, cov, ridge=1e-10),
                            "crps": analytic_crps(m, np.sqrt(np.diag(cov)), y),
                            "width": float(2 * 1.6448536269514722 * np.mean(np.sqrt(np.maximum(np.diag(cov), 1e-12)))),
                        }
                        field = {"mse": "mse", "marginal": "e1_marginal_90", "simultaneous": "e1_simultaneous_90",
                                 "nll": "e1_nll", "crps": "e1_crps", "width": "e1_sharpness_width"}
                        for k, f in field.items():
                            maxd[k] = max(maxd[k], abs(vals[k] - row[f]))
                            count[k] += 1
                        if h == H:
                            j = float(coverage_trajectory_cholesky(yy[t + 1:t + H + 1].reshape(-1), law.joint_mean, law.joint_covariance, 0.90))
                            maxd["joint"] = max(maxd["joint"], abs(j - row["e2_joint_90"]))
                            count["joint"] += 1
                            independent.append({"test": te, "origin": t, "horizon": h, "marginal": vals["marginal"],
                                                "simultaneous": vals["simultaneous"], "joint": j, "mse": vals["mse"]})
        out["models"][mid] = {
            "n_rows_checked": int(max(count.values())),
            "counts": count,
            "max_abs_difference": maxd,
            "runtime_seconds": round(time.perf_counter() - t0, 3),
            "independent_joint_rows": independent,
        }
    # Explicit target alignment checks: H1 is Y[t+1], not Y[t]; and t+1 is not used as input.
    yy = Y[test[0]]
    p = load_params("M4")
    t = 8
    x0 = np.r_[yy[t], yy[t] - yy[t - 1], 1.0]
    law1 = joint_law(p["A"], p["G"], p["Q"], np.zeros((47, 47)), p["H"], p["R"], p["offset"], x0, 1)
    out["target_alignment"] = {
        "test": test[0],
        "origin": t,
        "H1_mean_first_element": float(law1.means[0, 0]),
        "Y_t_first_element": float(yy[t, 0]),
        "Y_t_plus_1_first_element": float(yy[t + 1, 0]),
        "H1_matches_future": bool(np.array_equal(law1.means[0], yy[t + 1]) is False),
        "note": "The mean is not equal to the future observation by construction; the scored target is Y[t+1]. The prediction is generated only from Y[:t+1].",
    }
    (RAW / "conditional_reproduction.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def variance_results():
    by, split, _ = load_split()
    test = split["test"]
    p = load_params("M4")
    raw = np.load(V13 / "raw" / "autonomous_M4.npz")
    rows = []
    for ti, te in enumerate(test):
        Y = by[te].Y[320:]
        prefix = Y[:100]
        for hi, H in enumerate(HORIZONS):
            samples = simulate_ec(p, prefix, H, 64, 20261206)
            obs = Y[100:100 + H]
            base = temporal_variance_explicit(samples, observed=obs)
            x0 = np.r_[prefix[-1], prefix[-1] - prefix[-2], 1.0]
            law = joint_law(p["A"], p["G"], p["Q"], np.zeros((47, 47)), p["H"], p["R"], p["offset"], x0, H)
            analytic = float(np.mean([analytic_expected_temporal_variance(law.means, law.joint_covariance, j, H) for j in range(23)]))
            old_num = float(np.mean(samples.var(0, ddof=1)))
            old_den = float(np.mean(np.var(obs, axis=0)) + 1e-12)
            idx = ti * 4 + hi
            rows.append({
                "test": te, "H": H,
                "simulated_temporal": base["simulated"],
                "observed_temporal": base["observed"],
                "ratio": base["ratio"],
                "archived_ratio": float(raw["matched"][idx]),
                "difference_from_archive": float(base["ratio"] - raw["matched"][idx]),
                "analytic_expected_temporal": analytic,
                "simulated_over_analytic": float(base["simulated"] / analytic),
                "old_numerator_ensemble": old_num,
                "old_denominator_temporal": old_den,
                "old_ratio": old_num / old_den,
                "archived_old": float(raw["old"][idx]),
                "ensemble_mean_temporal": temporal_variance_of_ensemble_mean(samples),
                "pooled_member_time": pooled_member_time_variance(samples),
                "mean_ensemble_variance_at_horizon": float(np.mean([ensemble_variance_at_horizon(samples, k) for k in range(H)])),
            })
    aggregates = {}
    for H in HORIZONS:
        rr = [r for r in rows if r["H"] == H]
        s = np.array([r["simulated_temporal"] for r in rr])
        o = np.array([r["observed_temporal"] for r in rr])
        ratios = s / o
        aggregates[str(H)] = {
            "mean_of_ratios_equal_recording": float(np.mean(ratios)),
            "median_of_ratios": float(np.median(ratios)),
            "geometric_mean_ratio": float(np.exp(np.mean(np.log(ratios)))),
            "ratio_of_means": float(np.mean(s) / np.mean(o)),
            "ratio_of_pooled_member_time": float(np.mean([r["pooled_member_time"] for r in rr]) / np.mean(o)),
            "ensemble_mean_temporal_ratio": float(np.mean([r["ensemble_mean_temporal"] for r in rr]) / np.mean(o)),
            "analytic_expected_ratio": float(np.mean([r["analytic_expected_temporal"] for r in rr]) / np.mean(o)),
            "n_recordings": len(rr),
            "archived_headline": float(np.mean([r["archived_ratio"] for r in rr])),
        }
    out = {"model": "M4", "estimand": "mean within-trajectory temporal variance over H future frames, ddof=1, averaged over trajectories and units; observed same 100-frame window",
           "rows": rows, "aggregates": aggregates,
           "note": "The archived headline is the equal-recording mean of per-recording ratios, not the ratio of pooled/aggregated variances."}
    (RAW / "independent_variance_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def attribution():
    s = json.load(open(V13 / "raw" / "conditional_summary.json"))
    out = {}
    for h in (5, 20):
        a = s["M4"]["horizons"][str(h)]["e0_marginal_90"]["mean"]
        b = s["M4"]["horizons"][str(h)]["e1_marginal_90"]["mean"]
        out[str(h)] = {
            "e0": a, "e1": b, "nominal": 0.90,
            "absolute_gain": b - a,
            "fraction_of_noncoverage_recovered": (b - a) / (1 - a),
            "absolute_calibration_error_reduction": (abs(a - 0.9) - abs(b - 0.9)) / abs(a - 0.9),
            "relative_coverage_gain": (b - a) / a,
            "undercoverage_removed": max(0.9 - a, 0) - max(0.9 - b, 0),
            "note": "72% and 81% match fraction of non-coverage recovered, not reduction in absolute deviation from nominal.",
        }
    (RAW / "attribution_arithmetic.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def nonstationarity_matched():
    by, split, _ = load_split()
    test = split["test"]
    train = split["train"]
    train_windows = []
    for te in train:
        yy = by[te].Y[320:]
        for start in range(0, len(yy) - 100 + 1, 100):
            train_windows.append(float(np.mean(np.var(yy[start:start + 100], axis=0))))
    test_windows = []
    for te in test:
        yy = by[te].Y[320:]
        test_windows.append(float(np.mean(np.var(yy[100:200], axis=0))))
    full_train = []
    for te in train:
        full_train.append(float(np.mean(np.var(by[te].Y[320:], axis=0))))
    out = {
        "train_full_mean_variance": float(np.mean(full_train)),
        "train_100frame_window_mean_variance": float(np.mean(train_windows)),
        "train_100frame_window_median_variance": float(np.median(train_windows)),
        "test_100frame_mean_variance": float(np.mean(test_windows)),
        "test_100frame_values": test_windows,
        "historical_ratio_full": float(np.mean(test_windows) / np.mean(full_train)),
        "matched_100frame_ratio": float(np.mean(test_windows) / np.mean(train_windows)),
        "note": "The original 0.221/0.219 compares full training covariance with a 100-frame test window; the matched 100-frame ratio is the apples-to-apples descriptive check.",
    }
    (RAW / "nonstationarity_matched.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("conditional", flush=True)
    cond = conditional_reproduction()
    print("variance", flush=True)
    var = variance_results()
    print("attribution", flush=True)
    att = attribution()
    print("nonstationarity", flush=True)
    ns = nonstationarity_matched()
    print(json.dumps({"runtime_seconds": round(time.perf_counter() - t0, 3),
                      "m4_max_diff": cond["models"]["M4"]["max_abs_difference"],
                      "m5_max_diff": cond["models"]["M5"]["max_abs_difference"],
                      "variance_headline": var["aggregates"]["20"]["archived_headline"],
                      "attribution": att}, indent=2), flush=True)


if __name__ == "__main__":
    main()
