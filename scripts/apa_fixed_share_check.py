"""Extend the frozen H4 online experiment with established delayed Fixed Share."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm

from apa_delayed_regimes import H, NAMES, forecast_weights, stream, switching_loss


def fixed_share_replay(experts, eta=.35, share=.04):
    """Track expert weights in delay-separated lanes using matured expert losses."""
    n, t = experts.shape[1:]
    current = np.full((n, H), .5)
    forecast = np.empty((n, t))
    for now in range(t):
        lane = now % H
        if now >= H:
            advantage = experts[0, :, now-H] - experts[1, :, now-H]
            posterior = expit(logit(current[:, lane]) + eta * advantage)
            current[:, lane] = (1-share) * posterior + share * (1-posterior)
        forecast[:, now] = current[:, lane]
    return forecast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    wall, cpu = time.monotonic(), time.process_time()
    base = args.archive / "08-distributional-followup/raw/online"
    original = json.loads((base / "online_results.json").read_text(encoding="utf-8"))
    rec = {}
    with np.load(base / "online_arrays.npz", allow_pickle=False) as arrays:
        coefficient = arrays["coefficient"]
        context_gate = arrays["context_gate"]
        sigma0, sigma1 = arrays["fitted_standard_deviations"]
        for case, results in original["cases"].items():
            y = arrays[f"{case}_target"]
            prediction = arrays[f"{case}_predictions"]
            losses = (y-prediction)**2
            gains = (losses - losses[0]).sum(axis=2).mean(axis=1)
            rec[case] = {}
            for idx, (name, row) in enumerate(results.items()):
                np.testing.assert_allclose(gains[idx], row["cumulative_excess"], atol=1e-11, rtol=0)
                rec[case][name] = float(gains[idx])
    raw, summary = {}, {}
    for case in original["cases"]:
        methods = {}
        for seed in range(7200, 7208):
            state, bit, _, y = stream(96, seed, case)
            population = bit * coefficient[state]
            weights, experts = forecast_weights(state, population, y, context_gate)
            losses_switch = switching_loss(experts)
            best_static = experts.sum(axis=2).min(axis=0)
            indices = (0, 2, 5, 6, 7)
            choices = {NAMES[i]: weights[i] for i in indices}
            choices["R8_delayed_fixed_share"] = fixed_share_replay(experts)
            density0 = norm.pdf(y, 0, sigma0)
            density1 = norm.pdf(y, population, sigma1)
            for name, weight in choices.items():
                squared = ((y-weight*population)**2-y**2).sum(axis=1)
                weighted = ((1-weight)*experts[0]+weight*experts[1]).sum(axis=1)
                density = (1-weight)*density0 + weight*density1
                log_score = -np.log(np.maximum(density, 1e-300)).mean(axis=1)
                rows = np.stack((squared, weighted-best_static, weighted-losses_switch, log_score), axis=1)
                raw[f"{case}_{seed}_{name}"] = rows
                methods.setdefault(name, []).append(rows.mean(axis=0))
        simultaneous = {}
        for name, result in methods.items():
            vals = np.stack(result)
            simultaneous[name] = {key: {"seed_mean": float(item.mean()), "seed_sd": float(item.std(ddof=1)),
                                         "seed_min": float(item.min()), "seed_max": float(item.max())}
                                  for key, item in zip(("unclipped_excess", "bounded_static_regret",
                                                        "bounded_three_switch_regret", "mixture_nll"), vals.T)}
        summary[case] = simultaneous
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "routing_seed_recording_metrics.npz", **raw)
    doc = {"schema": "apa-routing-fixed-share-1", "original_recomputed_excess": rec, "summary": summary,
           "delay": H, "recordings_per_seed": 96, "origins": 240, "noise_sd": .45,
           "fixed_share": {"eta": .35, "share": .04}, "fresh_seeds": list(range(7200, 7208)),
           "runtime": {"wall_seconds": time.monotonic()-wall, "process_cpu_seconds": time.process_time()-cpu}}
    (args.out / "routing_baselines.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({case:{k:round(v["unclipped_excess"]["seed_mean"], 2) for k,v in ms.items()} for case,ms in summary.items()})


if __name__ == "__main__":
    main()
