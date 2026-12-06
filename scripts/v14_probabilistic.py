"""V14 Track C: restricted H5 probabilistic comparison under v14-eval-1."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

from neurobranch.evaluation_final import (
    MetricRequest,
    EvaluationSpec,
    joint_trajectory_energy,
    pit_summary,
    pit_values,
    variogram_pairs,
    variogram_score_empirical,
)
from neurobranch.evaluation_final.benchmark import run_benchmark_case
from neurobranch.evaluation_final.inference import cluster_bootstrap_ci
from neurobranch.metric_audit.reference import (
    coverage_marginal,
    coverage_simultaneous,
    coverage_trajectory_cholesky,
    gaussian_nll,
    joint_law,
)
from neurobranch.metric_audit.reconstruct import load_params
from neurobranch.v14 import RidgeNLinear, load_split, segment, windows

OUT = Path(r"D:\ComputaCenter\NeuroBranch\.research\neurobranch-v14\raw")
C, H, STRIDE = 48, 5, 16


def crps_normal(y, mu, sd):
    z = (np.asarray(y) - np.asarray(mu)) / np.asarray(sd)
    return np.asarray(sd) * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def shrink_cov(resid, mode, lam=0.2):
    r = resid.reshape(len(resid), -1)
    mu = r.mean(0)
    S = np.cov(r, rowvar=False)
    S = 0.5 * (S + S.T)
    if mode == "W0":
        S = np.diag(np.maximum(np.diag(S), 1e-8))
    elif mode == "W1":
        n = resid.shape[2]
        S = np.zeros_like(S)
        for k in range(resid.shape[1]):
            sl = slice(k * n, (k + 1) * n)
            b = np.cov(r[:, sl], rowvar=False)
            b = 0.5 * (b + b.T)
            b = (1 - lam) * b + lam * np.diag(np.maximum(np.diag(b), 1e-8))
            S[sl, sl] = b
    elif mode == "W2":
        S = (1 - lam) * S + lam * np.diag(np.maximum(np.diag(S), 1e-8))
    S = S + 1e-6 * np.eye(S.shape[0])
    return mu, S


def sample_law(mean, cov, rng, size=64):
    return rng.multivariate_normal(mean, cov, size=size, check_valid="raise")


def spec_for(model, origin, law):
    return EvaluationSpec(
        model_id=model, dataset_id="baskoylu-flavell-2026", recording_id="per-window",
        statistical_unit="recording", prediction_mode="conditional",
        information_contract="causal history only; no future inputs", forecast_origin=int(origin),
        context_length=C, horizon=H, target_population="23-neuron panel",
        predictive_law=law, units="z-scored fluorescence", axis_semantics="time-major",
        missing_data_mask="none", score_estimator="fair", aggregation="per_window", seed=20261206,
    )


def summarise(rows, model):
    keys = ["energy_fair_64", "marginal_crps", "nll_joint", "marginal_50", "marginal_90", "marginal_95",
            "simultaneous_90", "joint_90", "width90", "q90_abs", "width_over_q90",
            "variogram_temporal", "variogram_spatial", "variogram_spatiotemporal"]
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out["n_windows"] = len(rows)
    pit = np.concatenate([r["_pit"] for r in rows])
    out["pit"] = pit_summary(pit)
    by_rec = {}
    for rec in sorted(set(r["recording"] for r in rows)):
        rr = [r for r in rows if r["recording"] == rec]
        by_rec[rec] = {k: float(np.mean([r[k] for r in rr])) for k in ("energy_fair_64", "marginal_crps")}
        by_rec[rec]["n"] = len(rr)
    out["per_recording"] = by_rec
    out["recording_bootstrap"] = {
        "energy_fair_64": cluster_bootstrap_ci({r: by_rec[r]["energy_fair_64"] for r in by_rec}),
        "marginal_crps": cluster_bootstrap_ci({r: by_rec[r]["marginal_crps"] for r in by_rec}),
        "note": "six recording-level point estimates; interval is descriptive and may be unstable",
    }
    return out


def main():
    t0 = time.time(); split = load_split(2027)
    train = windows(split, split.train, C, H, stride=STRIDE)
    val = windows(split, split.val, C, H, stride=STRIDE)
    test = windows(split, split.test, C, H, stride=STRIDE)
    e1 = RidgeNLinear(alpha=1.0).fit(train)
    mu_val = e1.predict(val); mu_test = e1.predict(test)
    resid = val.y - mu_val
    means = {"E1_nlinear": mu_test}
    specs = {"E1_nlinear": e1}
    covs = {}
    for mode in ("W0", "W1", "W2"):
        m, S = shrink_cov(resid, mode)
        covs[mode] = (m, S)
    params = {mid: load_params(mid) for mid in ("M4", "M5")}
    tp = variogram_pairs(H, 23, "temporal", max_pairs=500)
    sp = variogram_pairs(H, 23, "spatial", max_pairs=500)
    st = variogram_pairs(H, 23, "spatiotemporal", max_pairs=500)
    pair_map = {"temporal": tp, "spatial": sp, "spatiotemporal": st}
    results = {}
    means_out = {"target": test.y, "origin": test.origins, "recording": test.recordings}
    # Build per-model per-window rows.
    model_rows = {k: [] for k in ("M4", "M5", "E1_W0", "E1_W1", "E1_W2")}
    for i, (t, rec, y) in enumerate(zip(test.origins, test.recordings, test.y)):
        rng = np.random.default_rng(20261206 + 17 * int(t) + 3 * i)
        for mid in ("M4", "M5"):
            p = params[mid]; Y = segment(split, rec); ti = int(t)
            law = joint_law(p["A"], p["G"], p["Q"], np.zeros((47, 47)), p["H"], p["R"], p["offset"],
                            np.r_[Y[ti - 1], Y[ti - 1] - Y[ti - 2], 1.0], H)
            mean = law.joint_mean.reshape(H, 23); cov = law.joint_covariance
            S = sample_law(law.joint_mean, cov, rng).reshape(64, H, 23)
            model_rows[mid].append(score_row(mid, rec, t, y, mean, cov, S, pair_map, rng))
            if i == 0:
                means_out[f"{mid}_mean"] = np.empty((len(test.x), H, 23))
            means_out[f"{mid}_mean"][i] = mean
        for mode in ("W0", "W1", "W2"):
            m, S = covs[mode]
            mean = mu_test[i].reshape(-1) + m
            Sm = sample_law(mean, S, rng).reshape(64, H, 23)
            model_rows[f"E1_{mode}"].append(score_row(f"E1_{mode}", rec, t, y, mean.reshape(H, 23), S, Sm, pair_map, rng))
            if i == 0:
                means_out[f"E1_{mode}_mean"] = np.empty((len(test.x), H, 23))
            means_out[f"E1_{mode}_mean"][i] = mean.reshape(H, 23)
    for name, rows in model_rows.items():
        results[name] = summarise(rows, name)
    results["_config"] = {"context": C, "horizon": H, "stride": STRIDE, "n_test_windows": len(test.x),
                          "n_val_windows": len(val.x), "score_estimator": "fair",
                          "ensemble_size": 64, "calibration": "five validation recordings",
                          "pit_null": "Uniform(0,1)", "note": "No IID KS p-value interpretation; overlapping windows."}
    (OUT / "probabilistic_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    np.savez_compressed(OUT / "probabilistic_predictions.npz", **means_out,
                        W0_mean=covs["W0"][0], W0_cov=covs["W0"][1],
                        W1_mean=covs["W1"][0], W1_cov=covs["W1"][1],
                        W2_mean=covs["W2"][0], W2_cov=covs["W2"][1])
    print(json.dumps({k: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()
                          if kk in ("energy_fair_64", "marginal_crps", "nll_joint", "marginal_90", "simultaneous_90", "joint_90", "width90")}
                     for k, v in results.items() if not k.startswith("_")}, indent=2))
    print("runtime", round(time.time() - t0, 2))


def score_row(model, rec, origin, y, mean, cov, samples, pair_map, rng):
    spec = spec_for(model, origin, "gaussian_joint")
    mr = MetricRequest("joint_trajectory_energy_fair", "joint", "joint_trajectory", "none")
    es = run_benchmark_case(spec, mr, samples, y)
    flat_mean = mean.reshape(-1)
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    crps = crps_normal(y.reshape(-1), flat_mean, sd)
    # Valid joint Gaussian NLL, with support-aware fallback handled by the reference.
    try:
        nll = gaussian_nll(flat_mean, y.reshape(-1), cov, ridge=1e-8)
    except Exception:
        nll = float("nan")
    u = pit_values(y.reshape(-1), flat_mean, sd)
    row = {"recording": rec, "origin": int(origin), "energy_fair_64": es,
           "marginal_crps": float(np.mean(crps)), "nll_joint": float(nll),
           "marginal_50": float(np.mean([coverage_marginal(y[k], mean[k], cov[k * 23:(k + 1) * 23, k * 23:(k + 1) * 23], .5) for k in range(H)])),
           "marginal_90": float(np.mean([coverage_marginal(y[k], mean[k], cov[k * 23:(k + 1) * 23, k * 23:(k + 1) * 23], .9) for k in range(H)])),
           "marginal_95": float(np.mean([coverage_marginal(y[k], mean[k], cov[k * 23:(k + 1) * 23, k * 23:(k + 1) * 23], .95) for k in range(H)])),
           "simultaneous_90": float(np.all([coverage_simultaneous(y[k], mean[k], cov[k * 23:(k + 1) * 23, k * 23:(k + 1) * 23], .9) for k in range(H)])),
           "joint_90": float(coverage_trajectory_cholesky(y.reshape(-1), flat_mean, cov, .9)),
           "width90": float(2 * norm.ppf(.95) * np.mean(sd)),
           "q90_abs": float(np.quantile(np.abs(y.reshape(-1) - flat_mean), .9)),
           "variogram_temporal": variogram_score_empirical(samples, y, pair_map["temporal"]),
           "variogram_spatial": variogram_score_empirical(samples, y, pair_map["spatial"]),
           "variogram_spatiotemporal": variogram_score_empirical(samples, y, pair_map["spatiotemporal"]),
           "_pit": u}
    row["width_over_q90"] = row["width90"] / row["q90_abs"] if row["q90_abs"] > 0 else float("nan")
    return row


if __name__ == "__main__":
    main()
