"""Calibrate and falsify a finite APA gate family on known synthetic laws."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

from neurobranch.evaluation_final import EvaluationSpec, deterministic_panel


def sample(case, n, origins, seed):
    rng = np.random.default_rng(seed)
    state = np.logical_xor.accumulate(rng.random((n, origins)) < .2, axis=1)
    state ^= (rng.random(n) < .5)[:, None]
    sign = np.where(rng.random((n, origins)) < .5, -1, 1)
    last = rng.normal(size=(n, origins, 2))
    local = np.power(.7, np.arange(1, 5))[None, None, :, None] * last[:, :, None, :]
    loading = np.zeros_like(local)
    if case == "S1_static":
        loading[:] = 2.4
    elif case in {"S3_regime", "S13_shift"}:
        loading[:] = 2.4 * state[:, :, None, None]
        if case == "S13_shift":
            loading *= -1
    elif case == "S4_horizon":
        loading[:, :, 2:] = 2.4
    scale = np.ones_like(local) * .55
    if case == "S5_variance":
        scale[:] = np.where(sign > 0, 1.7, .35)[:, :, None, None]
    rho = .85 * sign if case == "S6_covariance" else np.zeros_like(sign)
    innovation = rng.normal(size=local.shape)
    innovation[..., 1] = rho[:, :, None] * innovation[..., 0] + np.sqrt(1 - rho[:, :, None]**2) * innovation[..., 1]
    oracle = local + sign[:, :, None, None] * loading
    observed = oracle + scale * innovation
    return {"sign": sign, "state": state, "last": last, "local": local, "oracle": oracle,
            "target": observed, "loading": loading, "scale": scale, "rho": rho}


def fit(data):
    target_residual = data["target"] - data["local"]
    signed_residual = data["sign"][:, :, None, None] * target_residual
    return np.stack([signed_residual[data["state"] == state].mean(axis=0) for state in (False, True)])


def actions(data, coefficient, cost, rng):
    return {
        "local": np.zeros_like(data["state"], dtype=float),
        "always": np.ones_like(data["state"], dtype=float),
        "high_state": data["state"].astype(float),
        "low_state": (~data["state"]).astype(float),
        "half_mixture": np.full_like(data["state"], .5, dtype=float),
        "random": (rng.random(data["state"].shape) < .5).astype(float),
        "learned": ((coefficient**2).mean(axis=(1, 2)) > cost)[data["state"].astype(int)].astype(float),
    }


def point_prediction(data, coefficient, action):
    corrected = data["local"] + data["sign"][:, :, None, None] * coefficient[data["state"].astype(int)]
    return np.where(action[:, :, None, None] == 0.0, data["local"],
                    data["local"] + action[:, :, None, None] * (corrected - data["local"]))


def clipped_risk(y, prediction, action, settings):
    loss = np.minimum((y - prediction)**2, settings["clip_squared_error"]).mean(axis=(2, 3))
    return (loss + settings["population_cost"] * (action > 0)).mean(axis=1)


def logpdf(y, mu, sigma, rho):
    z1, z2 = ((y - mu) / sigma).transpose(3, 0, 1, 2)
    r = rho[:, :, None]
    quadratic = (z1**2 + z2**2 - 2 * r * z1 * z2) / (1 - r**2)
    det_term = np.log(sigma).sum(axis=-1) + .5 * np.log1p(-r**2)
    return np.sum(-np.log(2 * np.pi) - det_term - .5 * quadratic, axis=-1)


def law_scores(case, data):
    y = data["target"]
    other_mean = 2 * data["local"] - data["oracle"]
    other_std = np.where(data["scale"] > 1, .35, 1.7) if case == "S5_variance" else data["scale"]
    true_log = logpdf(y, data["oracle"], data["scale"], data["rho"])
    other_log = logpdf(y, other_mean, other_std, -data["rho"])
    mixed_log = logsumexp(np.stack([true_log, other_log]), axis=0) - np.log(2.0)
    true_marginal = norm.logpdf(y, data["oracle"], data["scale"])
    other_marginal = norm.logpdf(y, other_mean, other_std)
    mixed_marginal = logsumexp(np.stack([true_marginal, other_marginal]), axis=0) - np.log(2.0)
    return {
        "population_joint_nll": float(-true_log.mean()), "local_mixture_joint_nll": float(-mixed_log.mean()),
        "joint_nll_gain": float((true_log - mixed_log).mean()),
        "marginal_nll_gain_per_coordinate": float((true_marginal - mixed_marginal).mean()),
        "exact_bayes_mean_value_per_horizon": (data["loading"]**2).mean(axis=(0, 1, 3)).tolist(),
    }


def run(protocol, out):
    started, cpu_started = time.monotonic(), time.process_time()
    settings = protocol["risk"]
    output = {"schema": protocol["schema"], "risk_settings": settings, "systems": {}}
    arrays = {}
    for case in protocol["hypotheses"]:
        fit_case = "S3_regime" if case == "S13_shift" else case
        splits = {}
        for split in ("development", "calibration", "evaluation"):
            part = protocol[split]
            splits[split] = sample(case if split == "evaluation" else fit_case,
                                   part["recordings"], protocol["origins_per_recording"], part["seed"])
        development, calibration, evaluation = [splits[k] for k in ("development", "calibration", "evaluation")]
        coefficient = fit(development)
        cost = settings["population_cost"]
        cal_actions = actions(calibration, coefficient, cost, np.random.default_rng(945))
        family = ("always", "high_state", "low_state", "half_mixture", "learned")
        base = clipped_risk(calibration["target"], calibration["local"], cal_actions["local"], settings)
        span = 2 * settings["clip_squared_error"] + settings["population_cost"]
        slack = span * np.sqrt(np.log(len(family) / settings["alpha"]) / (2 * len(base)))
        upper = {}
        calibration_risks = {}
        for name in family:
            p = point_prediction(calibration, coefficient, cal_actions[name])
            risk = clipped_risk(calibration["target"], p, cal_actions[name], settings)
            calibration_risks[name] = risk
            upper[name] = float((risk - base).mean() + slack)
        selected = min(("local", *(name for name in family if upper[name] <= settings["tolerance"])),
                       key=lambda name: upper.get(name, 0.0))
        eval_actions = actions(evaluation, coefficient, cost, np.random.default_rng(946))
        eval_actions["certified"] = eval_actions[selected]
        eval_predictions = {}
        result = law_scores(case, evaluation)
        result.update(gate_selected=selected, calibration_upper_bounds=upper, calibration_slack=float(slack), scores={})
        y = evaluation["target"]
        flat = y.reshape(-1, protocol["horizon"], protocol["channels"])
        reference = np.broadcast_to(evaluation["last"][:, :, None], y.shape).reshape(flat.shape)
        spec = EvaluationSpec(
            "synthetic gate", case, "synthetic recordings", "recording", "conditional",
            "last local observation and regime; optional contemporaneous population bit",
            1, 1, protocol["horizon"], "two synthetic channels", "deterministic", "synthetic units",
            "time-major", "none", "fair", "equal recording/pooled complete windows", protocol["evaluation"]["seed"],
        )
        result["scoring_contract"] = spec.to_dict()
        for name, action in eval_actions.items():
            p = point_prediction(evaluation, coefficient, action)
            eval_predictions[name] = p
            result["scores"][name] = {
                **deterministic_panel(p.reshape(flat.shape), flat, reference),
                "clipped_mse_plus_cost": float(clipped_risk(y, p, action, settings).mean()),
                "population_fraction": float((action > 0).mean()),
            }
        np.testing.assert_array_equal(eval_predictions["local"], evaluation["local"])
        all_errors = np.stack([(p - y)**2 for p in (evaluation["local"], eval_predictions["always"])])
        result["hindsight_mse"] = float(all_errors.mean(axis=(3, 4)).min(axis=0).mean())
        result["population_bayes_mse"] = float(np.mean(evaluation["scale"]**2))
        result["local_bayes_mse"] = float(np.mean(evaluation["scale"]**2 + evaluation["loading"]**2))
        result["certified_evaluation_excess_risk"] = (
            result["scores"]["certified"]["clipped_mse_plus_cost"] - result["scores"]["local"]["clipped_mse_plus_cost"]
        )
        output["systems"][case] = result
        arrays.update({f"{case}_{k}": a for k, a in evaluation.items()})
        arrays.update({f"{case}_pred_{k}": a for k, a in eval_predictions.items() if k != "local"})
        arrays.update({f"{case}_action_{k}": a for k, a in eval_actions.items()})
        arrays.update({f"{case}_calibration_risk_{k}": a for k, a in calibration_risks.items()})
        arrays[f"{case}_calibration_local"] = base
        arrays[f"{case}_coefficient"] = coefficient
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "synthetic_arrays.npz", **arrays)
    output["runtime"] = {"wall_seconds": time.monotonic() - started, "process_cpu_seconds": time.process_time() - cpu_started}
    (out / "synthetic_results.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({name: row["gate_selected"] for name, row in output["systems"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.protocol.read_text(encoding="utf-8")), args.out)


if __name__ == "__main__":
    main()
