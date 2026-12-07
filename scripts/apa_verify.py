"""Check archived APA results against independent numerical formulas."""

import argparse
import json
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(base):
    errors = {}
    diagnostics = base / "02-diagnostics" / "raw"
    copper = load(diagnostics / "copper_results.json")["scores"]["evaluation"]
    with np.load(diagnostics / "copper_predictions.npz", allow_pickle=False) as arrays:
        target = arrays["evaluation_target"]
        local = arrays["evaluation_pred_local"]
        gate = arrays["gate_learned"]
        np.testing.assert_array_equal(
            (arrays["evaluation_pred_learned_gate"] - local).transpose(0, 2, 1)[~gate], 0
        )
        for kind, row in copper.items():
            residual = arrays[f"evaluation_pred_{kind}"] - target
            errors[f"copper_{kind}_mse"] = abs(np.var(residual) + residual.mean()**2 - row["pooled"]["mse"])
    law_dir = base / "04-probabilistic" / "raw"
    laws = load(law_dir / "copper_laws.json")
    with np.load(law_dir / "copper_laws.npz", allow_pickle=False) as arrays:
        cov = arrays["base_covariance"]
        y = arrays["target"][0].ravel()
        independent_white = np.random.default_rng(laws["seed"]).standard_normal((64, len(y)))
        correlated = independent_white @ np.linalg.cholesky(cov).T
        for kind in laws["scores"]:
            mean_name, law = kind.split("_mean_")
            state_name = law.removesuffix("_law")
            mean = arrays[f"mean_{mean_name}"][0].ravel()
            scale = np.ones_like(y)
            if state_name != "fixed":
                states = arrays[f"eval_state_{state_name}"][0]
                multiplier = arrays[f"scales_{state_name}"]
                scale = np.column_stack([multiplier[int(s), :, k] for k, s in enumerate(states)]).ravel()
            draws = mean + scale * correlated
            a = np.linalg.norm(draws - y, axis=1).mean()
            b = sum(np.linalg.norm(draws[i] - draws[j]) for i in range(64) for j in range(i)) / (64 * 63)
            errors[f"{kind}_energy_origin0"] = abs(a - b - arrays[f"{kind}_fair_energy_64"][0])
            sigma = scale[:, None] * cov * scale[None, :]
            sign, logdet = np.linalg.slogdet(sigma)
            assert sign == 1
            delta = y - mean
            nll = .5 * (len(y) * np.log(2 * np.pi) + logdet + delta @ np.linalg.solve(sigma, delta))
            errors[f"{kind}_nll_origin0"] = abs(nll - arrays[f"{kind}_joint_nll"][0])
    synth_dir = base / "03-synthetic" / "raw"
    synth = load(synth_dir / "synthetic_results.json")
    with np.load(synth_dir / "synthetic_arrays.npz", allow_pickle=False) as arrays:
        for name, result in synth["systems"].items():
            target = arrays[f"{name}_target"]
            protected = arrays[f"{name}_local"]
            pred = arrays[f"{name}_pred_certified"]
            route = arrays[f"{name}_action_certified"]
            np.testing.assert_array_equal((pred - protected)[route == 0], 0)
            errors[f"{name}_certified_mse"] = abs(
                np.mean((pred - target)**2) - result["scores"]["certified"]["mse"]
            )
        errors["S6_covariance_marginal_nll_gain"] = abs(
            synth["systems"]["S6_covariance"]["marginal_nll_gain_per_coordinate"]
        )
        assert synth["systems"]["S13_shift"]["certified_evaluation_excess_risk"] > 0
    with np.load(base / "05-transfer" / "raw" / "strict_predictions.npz", allow_pickle=False) as arrays:
        strict = load(base / "05-transfer" / "raw" / "strict_results.json")
        for name, row in strict["scores"]["evaluation"].items():
            errors[f"strict_{name}_mse"] = abs(
                np.mean((arrays[f"evaluation_{name}"] - arrays["evaluation_target"])**2) - row["equal_animal_mse"]
            )
    np.testing.assert_array_less(list(errors.values()), 1e-10)
    return {"absolute_errors": errors, "all_checks_passed": True,
            "note": "Same-agent independent formulas and exact fallback checks. Scientific replication remains open."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.archive)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{len(result['absolute_errors'])} numerical checks, maximum error {max(result['absolute_errors'].values()):.3g}")


if __name__ == "__main__":
    main()
