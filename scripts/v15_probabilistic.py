"""V15 Stage E/F: H5 joint probabilistic laws under v14-eval-1."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

from neurobranch.evaluation_final import (
    EvaluationSpec, MetricRequest, joint_trajectory_energy, pit_summary, pit_values,
    variogram_pairs, variogram_score_empirical,
)
from neurobranch.evaluation_final.benchmark import run_benchmark_case
from neurobranch.evaluation_final.inference import cluster_bootstrap_ci
from neurobranch.metric_audit.reference import (
    coverage_marginal, coverage_simultaneous, coverage_trajectory_cholesky,
    gaussian_nll, joint_law,
)
from neurobranch.metric_audit.reconstruct import load_params
from neurobranch.v14.models import M4Law, RidgeNLinear
from neurobranch.v15 import DirectRidge, Persistence, common_windows, load_split, segment
from neurobranch.v15.probabilistic import fit_covariance, sample_law

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
OUT = ROOT / ".research" / "neurobranch-v15" / "raw"
OUT.mkdir(parents=True, exist_ok=True)
C, H, STRIDE, ALPHA = 96, 5, 16, 100.0


def crps_normal(y, mu, sd):
    z = (np.asarray(y) - np.asarray(mu)) / np.asarray(sd)
    return np.asarray(sd) * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def spec_for(model, origin, law="gaussian_joint"):
    return EvaluationSpec(model_id=model, dataset_id="baskoylu-flavell-2026",
                          recording_id="per-window", statistical_unit="recording",
                          prediction_mode="conditional",
                          information_contract="causal history only; no future inputs",
                          forecast_origin=int(origin), context_length=C, horizon=H,
                          target_population="23-neuron panel", predictive_law=law,
                          units="z-scored fluorescence", axis_semantics="time-major",
                          missing_data_mask="none", score_estimator="fair",
                          aggregation="per_window", seed=20261206)


def score_row(model, rec, origin, y, mean, cov, samples, pair_map, rng):
    spec = spec_for(model, origin)
    mr = MetricRequest("joint_trajectory_energy_fair", "joint", "joint_trajectory", "none")
    es = run_benchmark_case(spec, mr, samples, y)
    flat_mean = mean.reshape(-1); sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    crps = crps_normal(y.reshape(-1), flat_mean, sd)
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


def summarise(rows):
    keys = ["energy_fair_64", "marginal_crps", "nll_joint", "marginal_50", "marginal_90",
            "marginal_95", "simultaneous_90", "joint_90", "width90", "q90_abs",
            "width_over_q90", "variogram_temporal", "variogram_spatial", "variogram_spatiotemporal"]
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out["n_windows"] = len(rows)
    out["pit"] = pit_summary(np.concatenate([r["_pit"] for r in rows]))
    by_rec = {}
    for rec in sorted(set(r["recording"] for r in rows)):
        rr = [r for r in rows if r["recording"] == rec]
        by_rec[rec] = {k: float(np.mean([r[k] for r in rr])) for k in ("energy_fair_64", "marginal_crps", "joint_90")}
        by_rec[rec]["n"] = len(rr)
    out["per_recording"] = by_rec
    out["recording_bootstrap"] = {
        "energy_fair_64": cluster_bootstrap_ci({r: by_rec[r]["energy_fair_64"] for r in by_rec}),
        "marginal_crps": cluster_bootstrap_ci({r: by_rec[r]["marginal_crps"] for r in by_rec}),
        "note": "six recording-level point estimates; descriptive interval",
    }
    return out


def light_score(y, mean, cov, rng):
    samples = sample_law(mean.reshape(-1), cov, rng, size=64).reshape(64, H, 23)
    spec = spec_for("selection", 192)
    mr = MetricRequest("joint_trajectory_energy_fair", "joint", "joint_trajectory", "none")
    es = run_benchmark_case(spec, mr, samples, y)
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    crps = crps_normal(y.reshape(-1), mean.reshape(-1), sd)
    return float(es), float(np.mean(crps))


def main():
    t0 = time.time(); split = load_split(2027)
    train = common_windows(split, split.train, C, H, min_origin=192)
    val = common_windows(split, split.val, C, H, min_origin=192)
    test = common_windows(split, split.test, C, H, min_origin=192)
    mean_model = DirectRidge(mode="shared", feature="raw", alpha=ALPHA).fit(train)
    mu_val = mean_model.predict(val); mu_test = mean_model.predict(test)
    # Cross-fitted train residuals.
    cross = np.empty_like(train.y)
    for rec in split.train:
        tr = train.recordings != rec
        te = train.recordings == rec
        m = DirectRidge(mode="shared", feature="raw", alpha=ALPHA).fit(
            type(train)(train.x[tr], train.y[tr], train.origins[tr], train.recordings[tr]))
        cross[te] = m.predict(type(train)(train.x[te], train.y[te], train.origins[te], train.recordings[te]))
    cal = train.y - cross
    val_resid = val.y - mu_val
    # Select U on validation using covariance fitted on cross-fitted train only.
    sel = {}
    for mode in ("U0_diagonal", "U1_horizon_block", "U2_full", "U3_lowrank"):
        m, S = fit_covariance(cal, mode)
        mu = mu_val.reshape(len(val.x), -1) + m
        rng = np.random.default_rng(20261206)
        energies, crps = [], []
        for i, y in enumerate(val.y):
            e, c = light_score(y, mu[i].reshape(H, 23), S, rng)
            energies.append(e); crps.append(c)
        sel[mode] = {"val_energy": float(np.mean(energies)), "val_crps": float(np.mean(crps))}
        print("select", mode, sel[mode], flush=True)
    chosen = min(sel, key=lambda k: (sel[k]["val_energy"], sel[k]["val_crps"]))
    # Final covariance uses train cross-fit + validation residuals.
    cal_all = np.concatenate([cal, val_resid], axis=0)
    covs = {}
    for mode in ("U0_diagonal", "U1_horizon_block", "U2_full", "U3_lowrank"):
        covs[mode] = fit_covariance(cal_all, mode)
    # E1 architecture refit at H5 and covariance fits on validation residuals.
    e1 = RidgeNLinear(alpha=1.0).fit(train)
    e1_val = e1.predict(val); e1_test = e1.predict(test)
    e1_resid = val.y - e1_val
    e1_covs = {"W0": fit_covariance(e1_resid, "U0_diagonal"),
               "W2": fit_covariance(e1_resid, "U2_full")}
    params = {mid: load_params(mid) for mid in ("M4", "M5")}
    tp = variogram_pairs(H, 23, "temporal", max_pairs=500)
    sp = variogram_pairs(H, 23, "spatial", max_pairs=500)
    st = variogram_pairs(H, 23, "spatiotemporal", max_pairs=500)
    pair_map = {"temporal": tp, "spatial": sp, "spatiotemporal": st}
    rows = {k: [] for k in ("M4", "M5", "E1_W0", "E1_W2", "V15_U0", "V15_U1", "V15_U2",
                              "V15_U3", "F1_structured", "F2_independent", "F3_M4_plus_U3",
                              "F4_direct_joint")}
    means_out = {"target": test.y, "origin": test.origins, "recording": test.recordings,
                 "selected_U": np.asarray([chosen])}
    # M4/M5 per-window laws; also collect validation M4 residuals for F3.
    m4_val_resid = []
    for rec, origin in zip(val.recordings, val.origins):
        p = params["M4"]; Y = segment(split, rec); t = int(origin)
        law = joint_law(p["A"], p["G"], p["Q"], np.zeros((47, 47)), p["H"], p["R"], p["offset"],
                        np.r_[Y[t - 1], Y[t - 1] - Y[t - 2], 1.0], H)
        m4_val_resid.append(val.y[np.where((val.recordings == rec) & (val.origins == origin))[0][0]].reshape(-1) - law.joint_mean)
    f3_cov = fit_covariance(np.asarray(m4_val_resid).reshape(-1, H, 23), "U3_lowrank")
    for i, (t, rec, y) in enumerate(zip(test.origins, test.recordings, test.y)):
        rng = np.random.default_rng(20261206 + 17 * int(t) + 3 * i)
        for mid in ("M4", "M5"):
            p = params[mid]; Y = segment(split, rec); ti = int(t)
            law = joint_law(p["A"], p["G"], p["Q"], np.zeros((47, 47)), p["H"], p["R"], p["offset"],
                            np.r_[Y[ti - 1], Y[ti - 1] - Y[ti - 2], 1.0], H)
            mean = law.joint_mean.reshape(H, 23); cov = law.joint_covariance
            S = sample_law(law.joint_mean, cov, rng).reshape(64, H, 23)
            rows[mid].append(score_row(mid, rec, t, y, mean, cov, S, pair_map, rng))
            if mid == "M4":
                m4_mean_test = mean
        for lab, m, S in (
            ("E1_W0", e1_covs["W0"][0], e1_covs["W0"][1]),
            ("E1_W2", e1_covs["W2"][0], e1_covs["W2"][1]),
            ("V15_U0", covs["U0_diagonal"][0], covs["U0_diagonal"][1]),
            ("V15_U1", covs["U1_horizon_block"][0], covs["U1_horizon_block"][1]),
            ("V15_U2", covs["U2_full"][0], covs["U2_full"][1]),
            ("V15_U3", covs["U3_lowrank"][0], covs["U3_lowrank"][1]),
        ):
            base = e1_test[i] if lab.startswith("E1") else mu_test[i]
            mean = base.reshape(-1) + m
            Samp = sample_law(mean, S, rng).reshape(64, H, 23)
            rows[lab].append(score_row(lab, rec, t, y, mean.reshape(H, 23), S, Samp, pair_map, rng))
        # Stage F attribution: new mean + selected structure / independent / full.
        for lab, src in (("F1_structured", "U3_lowrank"), ("F2_independent", "U0_diagonal"),
                         ("F4_direct_joint", "U2_full")):
            m, S = covs[src]; mean = mu_test[i].reshape(-1) + m
            Samp = sample_law(mean, S, rng).reshape(64, H, 23)
            rows[lab].append(score_row(lab, rec, t, y, mean.reshape(H, 23), S, Samp, pair_map, rng))
        m, S = f3_cov; mean = m4_mean_test.reshape(-1) + m
        Samp = sample_law(mean, S, rng).reshape(64, H, 23)
        rows["F3_M4_plus_U3"].append(score_row("F3_M4_plus_U3", rec, t, y, mean.reshape(H, 23), S, Samp, pair_map, rng))
    results = {k: summarise(v) for k, v in rows.items()}
    doc = {"schema": "v15-probabilistic-v1", "context": C, "horizon": H,
           "n_train": len(train.x), "n_val": len(val.x), "n_test": len(test.x),
           "u_selection": {"candidates": sel, "selected": chosen,
                           "criterion": "lowest validation fair Energy; CRPS tie-break; test not used"},
           "e1_comparator": "V14 NLinear architecture refit at H5 on train; W0/W2 covariance fitted on validation residuals",
           "m4m5": "frozen conditional laws on common H5 origins; native EC prefix",
           "results": results,
           "covariance_mean_norm": {k: float(np.linalg.norm(v[0])) for k, v in covs.items()},
           "runtime_seconds": time.time() - t0,
           "notes": ["Fair 64-member Energy; complete [H,N] trajectories.",
                     "PIT null Uniform(0,1); overlapping windows are not IID KS p-values.",
                     "F3 uses M4 mean plus U3 covariance fitted to validation M4 residuals.",
                     "U4/U5 not fitted: development diagnostics did not justify extra structure.",
                     "No autonomous simulation claim."]}
    np.savez_compressed(OUT / "v15_probabilistic_predictions.npz",
                        selected_U=np.asarray([chosen]),
                        **{f"cov_{k}": v[1] for k, v in covs.items()},
                        **{f"mean_{k}": v[0] for k, v in covs.items()},
                        selected_mean=mu_test, target=test.y, origin=test.origins,
                        recording=test.recordings)
    (OUT / "v15_probabilistic_results.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(json.dumps({"selected": chosen, "selection": sel,
                      "summary": {k: {kk: round(v[kk], 4) for kk in
                                      ("energy_fair_64", "marginal_crps", "nll_joint", "joint_90",
                                       "marginal_90", "variogram_temporal") if kk in v}
                                  for k, v in results.items()},
                      "runtime": doc["runtime_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
