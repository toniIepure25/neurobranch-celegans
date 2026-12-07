"""Controlled independent confirmation of objective-dependent predictive information."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from neurobranch.apa.distribution import GaussianMixture, correlation

CASES = ("mean", "variance", "spatial", "temporal", "coextremes", "null", "regime", "reversal")
FACTORS = tuple(itertools.product((0, 1), repeat=3))


def components(case, group, bit, shifted=False):
    """Return exact equal-weight Gaussian components ordered by the time-major target."""
    means = np.zeros((len(bit), 2 if case == "coextremes" else 1, 4))
    covariance = np.broadcast_to(np.eye(4), (*means.shape, 4)).copy()
    sign = 2 * bit - 1
    if case in {"mean", "regime", "reversal"}:
        effect = np.array([.65, -.55, 1.0, -.75])
        active = group if case == "regime" else np.ones_like(group)
        direction = -1 if case == "reversal" and shifted else 1
        means[:, 0] = direction * (active * sign)[:, None] * effect
    elif case == "variance":
        variance = np.where(bit == 1, 1.6**2, .5**2)
        covariance *= variance[:, None, None, None]
    elif case == "spatial":
        covariance[:, 0, [0, 1, 2, 3], [1, 0, 3, 2]] = (.78 * sign)[:, None]
    elif case == "temporal":
        block = np.array([[.55, .18], [.18, .55]])
        covariance[:, 0, :2, 2:] = sign[:, None, None] * block
        covariance[:, 0, 2:, :2] = sign[:, None, None] * block
    elif case == "coextremes":
        scale_label = (np.arange(2)[None, :, None] + bit[:, None, None] * [0, 1, 0, 1]) % 2
        variance = np.where(scale_label == 0, .09, 1.91)
        covariance[..., np.arange(4), np.arange(4)] = variance
    return means, covariance


def mixture(means, covariance):
    return GaussianMixture(np.full(means.shape[:2], 1 / means.shape[1]), means, covariance)


def dataset(case, seed, recordings, shifted=False):
    rng = np.random.default_rng(seed)
    n = 12 * recordings
    group, bit = rng.integers(2, size=(2, n))
    mu, cov = components(case, group, bit, shifted)
    j = rng.integers(mu.shape[1], size=n)
    i = np.arange(n)
    observed = mu[i, j] + np.einsum("nij,nj->ni", np.linalg.cholesky(cov[i, j]), rng.normal(size=(n, 4)))
    return group, bit, observed


def fit_factors(group, bit, y):
    cell = 2 * group + bit
    cell_mean = np.asarray([y[cell == i].mean(axis=0) for i in range(4)])
    residual = y - cell_mean[cell]
    scale = np.asarray([residual[cell == i].std(axis=0, ddof=1) for i in range(4)])
    standardized = residual / scale[cell]
    corr = np.asarray([correlation(standardized[cell == i], .10) for i in range(4)])
    return (
        np.stack([cell_mean.reshape(2, 2, 4).mean(axis=1).repeat(2, axis=0), cell_mean]),
        np.stack([np.sqrt((scale**2).reshape(2, 2, 4).mean(axis=1)).repeat(2, axis=0), scale]),
        np.stack([corr.reshape(2, 2, 4, 4).mean(axis=1).repeat(2, axis=0), corr]),
    )


def exact_references(case, group, bit):
    joint = mixture(*components(case, group, bit, True))
    two = [components(case, group, np.full_like(bit, value), True) for value in (0, 1)]
    local = mixture(*(np.concatenate(parts, axis=1) for parts in zip(*two)))
    if case in {"spatial", "temporal", "null"}:
        independent = GaussianMixture.normal(np.zeros_like(joint.means[:, 0]), np.ones_like(joint.means[:, 0]), np.eye(4))
    else:
        source_mu = local.means[:, (0, 1) if case == "coextremes" else (0, -1)]
        source_sd = np.diagonal(
            local.covariances[:, (0, 1) if case == "coextremes" else (0, -1)], axis1=-2, axis2=-1
        )
        binary = np.asarray(list(itertools.product((0, 1), repeat=4)))
        mu = source_mu[:, binary, np.arange(4)]
        variance = source_sd[:, binary, np.arange(4)]
        independent = mixture(mu, variance[..., :, None] * np.eye(4))
    return {"oracle_joint": joint, "oracle_local_mixture": local, "oracle_independent_marginals": independent}


def summarize(per):
    return {key: float(item.mean()) for key, item in per.items()}


def run(out):
    start, cpu = time.monotonic(), time.process_time()
    report, raw = {}, {}
    for case in CASES:
        train = dataset(case, 81120, 32)
        group, bit, y = dataset(case, 81121, 48, True)
        index = 2 * group + bit
        mean, scale, corr = fit_factors(*train)
        raw.update({f"{case}_{k}": a for k, a in
                    zip(("development_group", "development_bit", "development_y"), train)})
        raw.update({f"{case}_{k}": a for k, a in
                    zip(("group", "bit", "target", "fit_mean", "fit_scale", "fit_corr"), (group, bit, y, mean, scale, corr))})
        models = exact_references(case, group, bit)
        for m, v, d in FACTORS:
            models[f"M{m}V{v}D{d}"] = GaussianMixture.normal(mean[m, index], scale[v, index], corr[d, index])
        scores = {}
        for name, law in models.items():
            per = law.score(y, 2, 2, seed=81122)
            scores[name] = summarize(per)
            scores[name]["recording_means"] = {key: a.reshape(48, 12, -1).mean(axis=(1, 2)).tolist()
                                                for key, a in per.items()}
        full = scores["oracle_joint"]
        local = scores["oracle_local_mixture"]
        marginal = 4 * (local["marginal_nll"] - full["marginal_nll"])
        joint = local["joint_nll"] - full["joint_nll"]
        full_law = models["oracle_joint"]
        local_law = models["oracle_local_mixture"]
        full_mean = np.einsum("nk,nkd->nd", full_law.weights, full_law.means)
        local_mean = np.einsum("nk,nkd->nd", local_law.weights, local_law.means)
        mean_information = np.mean(np.sum((full_mean - local_mean)**2, axis=1))
        rng = np.random.default_rng(34987)
        draws = rng.integers(48, size=(5000, 48))
        diffs = np.asarray(local["recording_means"]["joint_nll"]) - full["recording_means"]["joint_nll"]
        report[case] = {"scores": scores, "reference": {"mean_bayes_value_sum": float(mean_information),
                        "joint_gain_nats": joint, "marginal_gain_sum_nats": marginal,
                        "dependence_gain_nats": joint - marginal,
                        "paired_joint_gain_95": np.quantile(diffs[draws].mean(axis=1), [.025, .975]).tolist()}}
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "distribution_arrays.npz", **raw)
    doc = {"schema": "apa-distributional-value-01", "metric": "v14-eval-1 with analytic Gaussian mixture",
           "seeds": {"development": 81120, "confirmation": 81121, "scoring": 81122},
           "cases": report, "runtime": {"wall_seconds": time.monotonic()-start, "process_cpu_seconds": time.process_time()-cpu}}
    (out / "distribution_results.json").write_text(json.dumps(doc, allow_nan=False, separators=(",", ":")) + "\n",
                                                   encoding="utf-8")
    print({k: round(v["reference"]["joint_gain_nats"], 4) for k, v in report.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)


if __name__ == "__main__":
    main()
