"""Static and conditional channel acquisition on the existing noisy latent assay."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from neurobranch.evaluation_final import mse

SIGNAL = np.array([1, 4, 9, 13])
BUDGETS = (0, 1, 2, 4, 8)


def simulate(seed, recordings, mode):
    rng = np.random.default_rng(seed)
    n = recordings * 16
    state = rng.integers(2, size=n)
    latent = rng.normal(size=n)
    x = rng.normal(size=(n, 16))
    x[:, SIGNAL] += latent[:, None]
    target_local = rng.normal(size=(n, 1)) * .7**np.arange(1, 5)
    effect = state[:, None] * np.array([.3, .6, 1, 1.4])
    target = target_local + effect * latent[:, None] + rng.normal(0, .5, size=target_local.shape)
    availability = np.ones(n) if mode == "complete" else np.full(n, .45)
    if mode == "state_dependent":
        availability = np.where(state == 0, .80, .25)
    observed = rng.random(x.shape) < availability[:, None]
    return x, observed, state, target_local, target, effect


def rankings(dev):
    x, observed, state, local, y, _ = dev
    train_mask = observed & (state[:, None] == 1)
    signal_estimate = np.sum(x * ((y-local)[:, -1] / 1.4)[:, None] * train_mask, axis=0)
    signal_estimate /= np.maximum(train_mask.sum(axis=0), 1)
    estimates = np.where(np.abs(signal_estimate) >= .25, signal_estimate, 0)
    return np.argsort(-np.abs(estimates), kind="stable"), estimates


def request(order, budget, state, observed, loading, conditional):
    chosen = np.zeros_like(observed)
    remaining = np.full(len(state), budget)
    for channel in order:
        needed = remaining > 0
        if conditional:
            needed &= (state == 1) & observed[:, channel] & (loading[channel] != 0)
        chosen[:, channel] = needed
        remaining -= needed
    return chosen


def execute(out):
    start, cpu = time.monotonic(), time.process_time()
    arrays, results = {}, {}
    oracle = np.zeros(16)
    oracle[SIGNAL] = 1
    rand = np.random.default_rng(81590).permutation(16)
    for mode in ("complete", "mcar", "state_dependent"):
        dev = simulate(43561, 128, mode)
        ranked, loading = rankings(dev)
        x, observed, state, local, y, effect = simulate(43562, 384, mode)
        modes = {
            "fixed": (np.arange(16), loading, False), "random": (rand, loading, False),
            "static_ranked": (ranked, loading, False), "conditional_ranked": (ranked, loading, True),
            "conditional_oracle": (np.argsort(-oracle, kind="stable"), oracle, True),
        }
        arrays.update({f"{mode}_{key}": arr for key, arr in
                       zip(("readings","availability","regime","local_mean","target","loading"), (x, observed, state, local, y, loading))})
        results[mode] = {}
        for budget in BUDGETS:
            rows = {}
            for name, (order, decoder, conditional) in modes.items():
                chosen = request(order, budget, state, observed, decoder, conditional)
                read = chosen & observed
                mean = np.sum(read * decoder * x, axis=1) / (1 + np.sum(read * decoder**2, axis=1))
                forecast = local + mean[:, None] * effect
                requested = chosen.sum(axis=1)
                np.testing.assert_array_less(requested, budget+1)
                by_rec = ((y-forecast)**2).reshape(384, 16, 4).mean(axis=(1, 2))
                base_rec = ((y-local)**2).reshape(384, 16, 4).mean(axis=(1, 2))
                draws = np.random.default_rng(81592).integers(384, size=(5000, 384))
                rows[name] = {"mse": mse(forecast, y), "mean_requested": float(requested.mean()),
                              "mean_read": float(read.sum(axis=1).mean()),
                              "mean_nonzero_encoded": float((read & (decoder != 0)).sum(axis=1).mean()),
                              "availability_bits_examined": 16 if conditional else 0,
                              "paired_gain_over_local_95": np.quantile((base_rec-by_rec)[draws].mean(axis=1), [.025, .975]).tolist()}
                arrays[f"{mode}_budget{budget}_{name}_requested"] = chosen
                arrays[f"{mode}_budget{budget}_{name}_pred"] = forecast
            results[mode][str(budget)] = rows
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "frontier_arrays.npz", **arrays)
    doc = {"schema": "apa-information-frontier-01", "metric": "v14-eval-1 MSE", "signal_channel_indices": SIGNAL.tolist(),
           "seed": {"development": 43561, "confirmation": 43562, "random_order": 81590},
           "coverage": results, "runtime": {"wall_seconds": time.monotonic()-start, "process_cpu_seconds": time.process_time()-cpu}}
    (out / "frontier.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({k: {n: (round(m["mse"], 4), round(m["mean_requested"], 3)) for n, m in b["4"].items()}
           for k, b in results.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    execute(parser.parse_args().out)


if __name__ == "__main__":
    main()
