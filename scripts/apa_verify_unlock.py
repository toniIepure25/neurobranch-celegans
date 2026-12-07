"""Recompute headline scores directly from frozen benchmark artifacts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import chi2, multivariate_normal, multivariate_t, norm


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fitted_log_densities(y, labels, fitting):
    out = {name: np.empty(len(y)) for name in (
        "gaussian", "student_t5", "pooled_diagonal_mixture", "conditional_diagonal_mixture",
        "conditional_gaussian_copula",
    )}
    for label in (0, 1):
        mask = labels == label
        x = y[mask]
        center = fitting["gaussian_centers"][label]
        cov = np.asarray(fitting["gaussian_covariances"][label])
        out["gaussian"][mask] = multivariate_normal.logpdf(x, center, cov)
        out["student_t5"][mask] = multivariate_t.logpdf(x, center, .6 * cov, df=5)
        mixtures = fitting["diagonal_mixture_condition0_condition1_pooled"]
        for name, pos in (("pooled_diagonal_mixture", 2), ("conditional_diagonal_mixture", label)):
            weights, means, variances = mixtures[pos]
            component_scores = [multivariate_normal.logpdf(x, mu, np.diag(var))
                                for mu, var in zip(means, variances)]
            out[name][mask] = logsumexp(component_scores, axis=0, b=np.asarray(weights)[:, None])
        copula = fitting["conditional_copula"][label]
        sd = np.asarray(copula["sd"])
        weights = np.asarray(copula["weights"])
        u = (x[..., None] - np.asarray(copula["means"])) / sd
        cdf = (weights * norm.cdf(u)).sum(axis=-1)
        survival = (weights * norm.sf(u)).sum(axis=-1)
        latent = np.where(cdf <= .5, norm.ppf(cdf), norm.isf(survival))
        margins = logsumexp(norm.logpdf(u) - np.log(sd), axis=-1, b=weights).sum(axis=-1)
        adjustment = multivariate_normal.logpdf(latent, cov=copula["correlation"]) - norm.logpdf(latent).sum(axis=-1)
        out["conditional_gaussian_copula"][mask] = margins + adjustment
    return out


def verify_non_gaussian(phase, checks):
    path = phase / "non_gaussian"
    report = load(path / "non_gaussian.json")
    with np.load(path / "non_gaussian_arrays.npz", allow_pickle=False) as arrays:
        for case, budgets in report["cases"].items():
            labels, y = arrays[f"{case}_bit"], arrays[f"{case}_y"]
            for budget, results in budgets.items():
                fitted = fitted_log_densities(y, labels, results["fit"])
                for name, row in results["score"].items():
                    key = f"{case}_{budget}_{name}"
                    for metric, expected in row.items():
                        array_key = f"{key}_{metric}"
                        if array_key in arrays:
                            checks[f"synthetic_{array_key}"] = abs(arrays[array_key].mean() - expected)
                    if name in fitted:
                        delta = arrays[f"{key}_joint_nll"] + fitted[name].reshape(192, -1).mean(axis=1)
                        checks[f"synthetic_independent_density_{key}"] = float(np.max(np.abs(delta)))


def verify(archive):
    phase = archive / "09-benchmark-unlock/raw"
    original = archive / "08-distributional-followup/raw"
    scores = load(phase / "frozen_replay.json")
    checks = {}
    with np.load(phase / "frozen_replay_predictions.npz", allow_pickle=False) as arrays:
        p, y = arrays["evaluation_point"], arrays["evaluation_target"]
        mse = np.mean((p-y)**2)
        checks["point_mse_delta"] = abs(mse - scores["point"]["mse"])
        checks["point_rmse_delta"] = abs(np.sqrt(mse) - scores["point"]["rmse"])
        checks["point_mae_delta"] = abs(np.mean(np.abs(p-y)) - scores["point"]["mae"])
        checks["point_r2_delta"] = abs(1 - mse / np.var(y) - scores["point"]["r2_pooled"])
        pc, yc = p - p.mean(axis=1, keepdims=True), y - y.mean(axis=1, keepdims=True)
        corr = (pc * yc).sum(axis=1) / (np.linalg.norm(pc, axis=1) * np.linalg.norm(yc, axis=1))
        checks["point_pearson_delta"] = abs(corr.mean() - scores["point"]["pearson_within_origin_channel"]["mean"])
        with np.load(archive / "05-transfer/raw/strict_predictions.npz", allow_pickle=False) as strict:
            persistence_mse = np.mean((strict["evaluation_persistence"] - y)**2)
        checks["prediction_score_delta"] = abs(1 - mse / persistence_mse - scores["point"]["prediction_score"])
        mean, cov = arrays["evaluation_joint_mean"], arrays["evaluation_joint_covariance"]
        y = y[:, :4, :8].reshape(len(y),-1)
        u = y - mean
        sign, logdet = np.linalg.slogdet(cov)
        if not (sign == 1).all():
            raise ValueError("invalid joint law determinant")
        chi = np.einsum("ni,ni->n", u, np.linalg.solve(cov, u[:,:,None])[:,:,0])
        joint = .5 * (logdet + y.shape[-1]*np.log(2*np.pi) + chi)
        checks["joint_nll_delta"] = abs(joint.mean() - scores["law_H4"]["joint_nll"])
        scale = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))
        z = u / scale
        pit = norm.cdf(z)
        law = scores["law_H4"]
        crps = scale * (z * (2 * pit - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
        checks["joint_crps_delta"] = abs(crps.mean() - law["crps"])
        checks["joint_marginal_coverage_delta"] = abs(np.mean((pit >= .05) & (pit <= .95)) - law["marginal_90_coverage"])
        checks["joint_ellipsoid_coverage_delta"] = abs(np.mean(chi <= chi2.ppf(.90, y.shape[-1])) - law["ellipsoid_90_coverage"])
        checks["joint_interval_width_delta"] = abs(2 * norm.ppf(.95) * scale.mean() - law["width_90"])
        checks["joint_pit_mean_delta"] = abs(pit.mean() - law["pit"])
    data = load(phase / "track_c/track_c.json")
    with np.load(phase / "track_c/track_c_arrays.npz", allow_pickle=False) as a:
        targets = a["evaluation_target"]
        for horizon in (24,40):
            y = targets[:, :horizon]
            p = a["evaluation_prediction"][:, :horizon]
            scores_h = data["score"]["evaluation"][f"first_{horizon}"]["local"]["equal_session"]
            checks[f"track_c_h{horizon}_mse_delta"] = abs(np.mean((y-p)**2) - scores_h["mse"])
            # The external-shaped reference evaluates correlations on the float32 exports.
            pc = p.astype(np.float32).astype(float)
            yc = y.astype(np.float32).astype(float)
            pc -= pc.mean(axis=1, keepdims=True)
            yc -= yc.mean(axis=1, keepdims=True)
            pearson = (pc * yc).sum(axis=1) / (np.linalg.norm(pc, axis=1) * np.linalg.norm(yc, axis=1))
            checks[f"track_c_h{horizon}_pearson_delta"] = abs(pearson.mean() - scores_h["pearson"])
    with np.load(original / "distribution/distribution_arrays.npz", allow_pickle=False) as arrays:
        bit, y = arrays["coextremes_bit"], arrays["coextremes_target"]
        scales = np.sqrt(np.array([[.09,.09,.09,.09],[1.91,1.91,1.91,1.91],
                                   [.09,1.91,.09,1.91],[1.91,.09,1.91,.09]]))
        logs = norm.logpdf(y[:,None,:], scale=scales).sum(axis=-1)
        all_laws = logsumexp(logs, axis=1) - np.log(4)
        own_law = logsumexp(logs[np.arange(len(bit))[:,None],2*bit[:,None]+[0,1]], axis=1) - np.log(2)
        gain = float(np.mean(own_law-all_laws))
    expected = load(original / "distribution/distribution_results.json")["cases"]["coextremes"]["reference"]
    checks["coextreme_oracle_nats_delta"] = abs(gain - expected["joint_gain_nats"])
    q0, q1 = 2*norm.sf(1.5/np.sqrt(np.array([.09,1.91])))
    if (phase / "non_gaussian/non_gaussian.json").is_file():
        verify_non_gaussian(phase, checks)
    maximum = max(checks.values())
    failed = {key: value for key, value in checks.items() if not np.isfinite(value) or value > 1e-10}
    if failed:
        raise ValueError(f"headline score mismatch: {failed}")
    checkpoint = phase/"frozen_copper_c192.npz"
    with checkpoint.open("rb") as fh:
        if hashlib.file_digest(fh,"sha256").hexdigest() != scores["artifact_sha256"]:
            raise ValueError("checkpoint hash mismatch")
    return {"checks":checks,"check_count":len(checks),"maximum_absolute_difference":maximum,
            "coextreme_joint_gain_nats":gain,"coextreme_recordings":48,
            "finite_absolute_exceedance_threshold":1.5,
            "two_unit_coextreme_probability_gap_at_threshold":float((q0-q1)**2/2)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.archive)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{result['check_count']} checks, maximum difference {result['maximum_absolute_difference']:.3g}")
