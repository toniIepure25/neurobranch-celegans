"""Outcome-causal online policy comparison with fixed delayed, full-information feedback."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import norm

H = 4
CLIP = 4
NAMES = ("R0_local", "R1_frozen_population", "R2_half_mixture", "R3_original_high_gate",
         "R4_context_risk", "R5_delayed_hedge", "R6_discounted_risk", "R7_change_fallback")


def stream(n, seed, scenario, t=240):
    rng = np.random.default_rng(seed)
    state = rng.integers(2, size=(n, t))
    bit = 2 * rng.integers(2, size=(n, t)) - 1
    coupling = np.ones(t)
    if scenario == "abrupt":
        coupling[80:160] = -1
    elif scenario == "gradual":
        coupling[50:110] = np.linspace(1, -1, 60)
        coupling[110:150] = -1
        coupling[150:210] = np.linspace(-1, 1, 60)
    elif scenario == "recurrent":
        coupling[40:80] = coupling[120:160] = coupling[200:] = -1
    elif scenario == "undetectable_at_start":
        coupling[:] = -1
    target = bit * (0.25 + .95 * state) * coupling + rng.normal(0, .45, size=(n, t))
    return state, bit, coupling, target


def forecast_weights(state, pop, target, context_gate):
    """Use only the prefix of outcomes whose t+H event has elapsed."""
    n, t = target.shape
    weights = np.zeros((len(NAMES), n, t))
    weights[1] = 1
    weights[2] = .5
    weights[3] = state
    weights[4] = context_gate[state]
    weights[7] = state
    experts = np.minimum(np.stack([target**2, (target - pop)**2]), CLIP)
    gain = experts[0] - experts[1]
    hedge = np.zeros((n, H))
    discounted = np.zeros(n)
    for now in range(t):
        j = now - H
        lane = now % H
        if j >= 0:
            hedge[:, lane] += .35 * gain[:, j]
            discounted = .85 * discounted + .15 * gain[:, j]
            if j >= 7:
                weights[7, :, now] = state[:, now] * (gain[:, max(0, j-11):j+1].mean(axis=1) > -.05)
        weights[5, :, now] = expit(hedge[:, lane])
        weights[6, :, now] = expit(5 * discounted)
    return weights, experts


def switching_loss(experts, switches=3):
    dp = np.zeros((*experts.shape[:2], switches + 1))
    for loss in np.moveaxis(experts, 2, 0):
        best = dp.copy()
        best[..., 1:] = np.minimum(best[..., 1:], dp[::-1, :, :-1])
        dp = best + loss[..., None]
    return dp.min(axis=(0, 2))


def escape_time(weight, coupling, direction, threshold):
    turning = np.flatnonzero(direction * coupling >= .5)
    if not len(turning):
        return {"median_origins": None, "events": 0, "censored": 0}
    starts = turning[np.r_[True, np.diff(turning) > 1]]
    stops = turning[np.r_[np.diff(turning) > 1, True]] + 1
    times, censored = [], 0
    for origin, stop in zip(starts, stops):
        if direction == 1 and origin == 0:
            continue
        for rec in weight:
            passed = np.flatnonzero(direction * (rec[origin:stop] - threshold) >= 0)
            if len(passed):
                times.append(int(passed[0]))
            else:
                censored += 1
    return {"median_origins": float(np.median(times)) if times else None, "events": len(times), "censored": censored}


def run(out):
    wall, cpu = time.monotonic(), time.process_time()
    s_dev, z_dev, _, y_dev = stream(96, 9711, "stable")
    coef = np.array([(z_dev[s_dev == k] * y_dev[s_dev == k]).mean() for k in (0, 1)])
    population_dev = z_dev * coef[s_dev]
    sd_local = max(.2, float(np.std(y_dev)))
    sd_population = max(.2, float(np.std(y_dev - population_dev)))
    gain = y_dev**2 - (population_dev - y_dev)**2
    context_gate = np.asarray([float(gain[s_dev == k].mean() > .1) for k in (0, 1)])
    rows, arrays = {}, {"coefficient": coef, "context_gate": context_gate,
                        "fitted_standard_deviations": np.array([sd_local, sd_population])}
    for scenario in ("stable", "abrupt", "gradual", "recurrent", "undetectable_at_start"):
        state, bit, coupling, y = stream(96, 9712, scenario)
        pop = bit * coef[state]
        weights, experts = forecast_weights(state, pop, y, context_gate)
        predictions = weights * pop
        err = (predictions - y)**2
        clipped = np.minimum(err, CLIP)
        # Regret uses the actual bounded mixture-of-expert loss used to update Hedge.
        bounded_aggregation_loss = (1-weights) * experts[0] + weights * experts[1]
        density = ((1-weights) * norm.pdf(y, 0, sd_local)
                   + weights * norm.pdf(y, pop, sd_population))
        best_static = experts.sum(axis=2).min(axis=0)
        best_switching = switching_loss(experts)
        crossings = np.flatnonzero(coupling < 0)
        changes = crossings[np.r_[True, np.diff(crossings) > 1]] if len(crossings) else []
        transition = np.asarray([any(k <= i < k+12 for k in changes) for i in range(y.shape[1])])
        positive_active = (coupling[None] >= .5) & (state == 1)
        rows[scenario] = {}
        for k, name in enumerate(NAMES):
            excess = err[k] - err[0]
            totals = excess.sum(axis=1)
            bounded = bounded_aggregation_loss[k].sum(axis=1)
            boot = np.random.default_rng(9542).integers(len(totals), size=(5000, len(totals)))
            high_response = weights[k].copy()
            # Next active decision after a regime transition is the first opportunity to act.
            high_response[state == 0] = np.nan
            rows[scenario][name] = {
                "mse": float(err[k].mean()), "mixture_nll": float(-np.log(np.maximum(density[k], 1e-300)).mean()),
                "cumulative_excess": float(totals.mean()),
                "cumulative_excess_95": np.quantile(totals[boot].mean(axis=1), [.025, .975]).tolist(),
                "clipped_point_excess": float((clipped[k] - clipped[0]).sum(axis=1).mean()),
                "aggregation_regret_to_static": float((bounded - best_static).mean()),
                "aggregation_regret_to_three_switches": float((bounded - best_switching).mean()),
                "false_fallback_rate": float((weights[k][positive_active] < .25).mean()) if positive_active.any() else None,
                "transition_excess_first_12": float(excess[:, transition].sum(axis=1).mean()) if transition.any() else None,
                "escape_after_negative": escape_time(high_response, coupling, -1, .25),
                "recovery_after_positive": escape_time(high_response, coupling, 1, .75),
            }
        arrays.update({f"{scenario}_{k}": a for k, a in
                       zip(("state", "bit", "coupling", "target", "population", "weight", "predictions", "target_at"),
                           (state, bit, coupling, y, pop, weights, predictions, np.arange(y.shape[1]) + H))})
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "online_arrays.npz", **arrays)
    doc = {"schema": "apa-delayed-regime-01", "metric": "original MSE, mixture NLL and bounded expert regret",
           "delay": H, "clip": CLIP, "cases": rows,
           "runtime": {"wall_seconds": time.monotonic()-wall, "process_cpu_seconds": time.process_time()-cpu}}
    (out / "online_results.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({case: [round(row["cumulative_excess"], 1) for row in outcomes.values()] for case, outcomes in rows.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)


if __name__ == "__main__":
    main()
