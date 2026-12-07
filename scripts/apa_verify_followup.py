"""Recompute follow-up metrics from archived arrays and verify immutable pod outputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load(file):
    return json.loads(file.read_text(encoding="utf-8"))


def verify(raw):
    hashes = load(raw / "pod_hashes.json")["sha256"]
    for path, digest in hashes.items():
        with (raw / path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"pod output hash mismatch: {path}")
    errors = {}
    memory = load(raw / "memory/memory_results.json")["scores"]["evaluation"]
    with np.load(raw / "memory/memory_arrays.npz", allow_pickle=False) as pack:
        target = pack["evaluation_target"]
        for model, original in memory.items():
            residual = pack[f"evaluation_{model}"] - target
            errors[f"memory_{model}"] = abs(np.var(residual) + residual.mean()**2 - original["mse"])
    online = load(raw / "online/online_results.json")["cases"]
    with np.load(raw / "online/online_arrays.npz", allow_pickle=False) as pack:
        for case, entries in online.items():
            target = pack[f"{case}_target"]
            prediction = pack[f"{case}_predictions"]
            weights = pack[f"{case}_weight"]
            np.testing.assert_array_equal(prediction[0], np.zeros_like(target))
            np.testing.assert_array_equal(weights[5:7, :, :4], .5)
            for idx, (model, row) in enumerate(entries.items()):
                gain = (((target - prediction[idx])**2).sum(axis=1) - (target**2).sum(axis=1)).mean()
                errors[f"{case}_{model}"] = abs(gain - row["cumulative_excess"])
    biology = load(raw / "biology/bio_dependence.json")["score"]
    with np.load(raw / "biology/bio_laws.npz", allow_pickle=False) as pack:
        full = "local_ownV_staticD"
        target = pack["target"]
        for other in ("M0V0D1", "own_activity_D", "independent_D"):
            np.testing.assert_array_equal(pack[f"{other}_scale"], pack[f"{full}_scale"])
            np.testing.assert_array_equal(pack[f"{other}_mean"], pack[f"{full}_mean"])
            np.testing.assert_array_equal(np.diagonal(pack[f"{other}_corr_bank"], axis1=1, axis2=2), 1)
        for model, row in biology.items():
            scale = pack[f"{model}_scale"]
            bank = pack[f"{model}_corr_bank"]
            choice = pack[f"{model}_route"]
            delta = target - pack[f"{model}_mean"]
            inv = np.linalg.inv(bank)[choice]
            determinant = np.linalg.slogdet(bank)[1][choice]
            diff = delta / scale
            likelihood = .5 * (target.shape[1] * np.log(2 * np.pi) + determinant
                               + np.einsum("ni,nij,nj->n", diff, inv, diff)) + np.log(scale).sum(axis=1)
            errors[f"bio_joint_nll_{model}"] = abs(likelihood.mean() - row["equal_recording"]["joint_nll"])
    frontier = load(raw / "frontier/frontier.json")["coverage"]
    with np.load(raw / "frontier/frontier_arrays.npz", allow_pickle=False) as pack:
        for case, results in frontier.items():
            y = pack[f"{case}_target"]
            for cost, rows in results.items():
                for name, row in rows.items():
                    pattern = f"{case}_budget{cost}_{name}"
                    requested = pack[f"{pattern}_requested"]
                    np.testing.assert_array_less(requested.sum(axis=1), int(cost) + 1)
                    pred = pack[f"{pattern}_pred"]
                    errors[pattern] = abs(np.linalg.norm(y - pred)**2 / y.size - row["mse"])
    np.testing.assert_array_less(list(errors.values()), 1e-10)
    return {"status": "passed", "pod_artifacts": len(hashes), "scientific_checks": len(errors),
            "max_abs_error": max(errors.values()), "checks": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.raw)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["scientific_checks"], result["max_abs_error"])


if __name__ == "__main__":
    main()
