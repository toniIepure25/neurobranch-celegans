"""Fit static and adaptive acquisition rules under controlled partial observation."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from neurobranch.evaluation_final import deterministic_panel


def simulate(config, split, probability):
    rng = np.random.default_rng(config["seed"][split])
    n, t, h = config["recordings"][split], config["origins"], config["horizon"]
    switches = rng.random((n, t)) < config["state_switch_probability"]
    state = np.logical_xor.accumulate(switches, axis=1) ^ (rng.random(n) < .5)[:, None]
    latest = rng.normal(size=(n, t))
    local = latest[:, :, None] * .7**np.arange(1, h + 1)
    latent = rng.normal(size=(n, t))
    loading = np.asarray(config["state_loadings"])[state.astype(int)]
    response = local + loading * latent[:, :, None] + rng.normal(scale=config["noise_sd"], size=local.shape)
    readings = rng.normal(scale=config["observation_noise_sd"], size=(n, t, 16))
    readings[:, :, :4] += latent[:, :, None]
    present = rng.random(size=readings.shape) < probability
    return {"state": state, "latest": latest, "local": local, "response": response,
            "latent": latent, "readings": readings, "present": present, "loading": loading}


def design(data, count):
    return np.where(data["present"][:, :, :count], data["readings"][:, :, :count], 0)


def count_informative(data, count):
    return data["present"][:, :, :min(count, 4)].sum(axis=2)


def fit(data, counts, penalty):
    coefficients = {}
    for count in counts[1:]:
        predictors = design(data, count)
        residual = data["response"] - data["local"]
        rows = []
        for state in (False, True):
            x = predictors[data["state"] == state]
            y = residual[data["state"] == state]
            rows.append(np.linalg.solve(x.T @ x + penalty * np.eye(count), x.T @ y))
        coefficients[count] = np.stack(rows)
    return coefficients


def forecasts(data, counts, coefficients):
    state = data["state"].astype(int)
    return np.stack([data["local"]] + [
        data["local"] + np.einsum("ntc,ntch->nth", design(data, count), coefficients[count][state])
        for count in counts[1:]
    ])


def calibration_table(data, predictions, counts):
    loss = ((predictions - data["response"])**2).mean(axis=-1)
    table = np.zeros((len(counts), 2, 5))
    sample_count = np.zeros_like(table, dtype=int)
    for i, count in enumerate(counts[1:], 1):
        sizes = count_informative(data, count)
        for state in (False, True):
            for size in np.unique(sizes):
                chosen = (data["state"] == state) & (sizes == size)
                sample_count[i, int(state), size] = chosen.sum()
                if chosen.any():
                    table[i, int(state), size] = (loss[0] - loss[i])[chosen].mean()
    return table, sample_count


def bayes_analysis(data, counts, config):
    variance = config["observation_noise_sd"]**2
    state_strength = np.mean(data["loading"]**2, axis=-1)
    known_risk = []
    predictions = []
    for count in counts:
        seen = count_informative(data, count)
        measurements = design(data, min(count, 4)).sum(axis=-1)
        posterior = measurements / (variance + seen)
        predictions.append(data["local"] + posterior[:, :, None] * data["loading"])
        known_risk.append(config["noise_sd"]**2 + state_strength * variance / (variance + seen))
    return np.stack(predictions), np.stack(known_risk)


def select(predictions, choices):
    return np.take_along_axis(predictions, choices[None, :, :, None], axis=0)[0]


def evaluate(config, out):
    started, cpu_started = time.monotonic(), time.process_time()
    summary, saved = {}, {}
    counts = np.asarray(config["candidate_channel_counts"])
    for label, probability in config["presence_probability"].items():
        dev, cal, test = [simulate(config, part, probability) for part in ("development", "calibration", "evaluation")]
        coefficients = fit(dev, counts, config["ridge_penalty"])
        p_cal = forecasts(cal, counts, coefficients)
        p_test = forecasts(test, counts, coefficients)
        table, ns = calibration_table(cal, p_cal, counts)
        test_state = test["state"].astype(int)
        gains = np.stack([table[i, test_state, count_informative(test, count)] for i, count in enumerate(counts)])
        oracle_predictions, oracle_risk = bayes_analysis(test, counts, config)
        target = test["response"]
        reference = np.broadcast_to(test["latest"][:, :, None], target.shape)
        for key, value in test.items():
            saved[f"{label}_{key}"] = value
        saved[f"{label}_learned_predictions"] = p_test
        saved[f"{label}_oracle_predictions"] = oracle_predictions
        saved[f"{label}_oracle_conditional_risk"] = oracle_risk
        saved[f"{label}_calibration_table"] = table
        saved[f"{label}_calibration_stratum_counts"] = ns
        saved.update({f"{label}_coefficient_{k}": value for k, value in coefficients.items()})
        scenarios = {}
        for cost in config["per_channel_costs"]:
            name = f"cost_{cost:g}"
            adjusted = oracle_risk + cost * counts[:, None, None]
            oracle = adjusted.argmin(axis=0)
            learned = (cost * counts[:, None, None] - gains).argmin(axis=0)
            losses = ((p_cal - cal["response"])**2).mean(axis=(1, 2, 3))
            static = (losses + cost * counts).argmin()
            rows = {}
            policies = {f"static_{count}": (p_test[i], np.full_like(oracle, i)) for i, count in enumerate(counts)}
            policies.update({"validation_static": (p_test[static], np.full_like(oracle, static)),
                             "learned": (select(p_test, learned), learned),
                             "oracle": (select(oracle_predictions, oracle), oracle)})
            for policy, (prediction, choices) in policies.items():
                score = deterministic_panel(prediction, target, reference)
                rows[policy] = {**score, "cost_adjusted_risk": score["mse"] + float(cost * counts[choices].mean()),
                                "mean_channels_requested": float(counts[choices].mean()),
                                "mean_bayes_cost_for_same_choices": float(
                                    np.take_along_axis(adjusted, choices[None], axis=0).mean()
                                ),
                                "route_frequencies": {str(count): float((choices == i).mean())
                                                      for i, count in enumerate(counts)}}
                if policy == "learned":
                    np.testing.assert_array_equal(prediction[choices == 0], test["local"][choices == 0])
            scenarios[name] = rows
            saved[f"{label}_{name}_oracle_choices"] = oracle
            saved[f"{label}_{name}_learned_choices"] = learned
        summary[label] = scenarios
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "acquisition_arrays.npz", **saved)
    report = {"schema": config["schema"], "metric_version": "v14-eval-1",
              "settings": config, "scenarios": summary,
              "runtime": {"wall_seconds": time.monotonic() - started, "process_cpu_seconds": time.process_time() - cpu_started}}
    (out / "acquisition_results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for label, scenarios in summary.items():
        print(label, {k: (v["learned"]["cost_adjusted_risk"], v["oracle"]["cost_adjusted_risk"])
                      for k, v in scenarios.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evaluate(json.loads(args.protocol.read_text(encoding="utf-8")), args.out)


if __name__ == "__main__":
    main()
