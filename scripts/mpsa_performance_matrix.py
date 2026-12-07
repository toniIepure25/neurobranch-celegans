"""Assemble MODEL_PERFORMANCE_MATRIX.json from the raw experiment records."""

from __future__ import annotations

import argparse
import json

import numpy as np
from pathlib import Path


def row(experiment: str, model: str, metric: str, mean, ci=None, n=None, notes: str = "") -> dict:
    return {
        "experiment": experiment,
        "model": model,
        "metric": metric,
        "mean": mean,
        "ci95": ci,
        "n_units": n,
        "notes": notes,
    }


def add_forecasting(path: Path, rows: list[dict]) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    for h, block in d["horizons"].items():
        for name, v in block.items():
            rows.append(row("D1 forecasting", name, "normalized_mse", v["mean_nmse"], v["ci95"], v["n_subjects"], h))
    for name, v in d["markov"].items():
        rows.append(row("D1 markov diagnostic", name, "normalized_mse", v["mean_nmse"], v["ci95"], v["n_subjects"], "h=2"))
    for name, v in d.get("markov_k64", {}).items():
        rows.append(row("D1 markov diagnostic", name, "normalized_mse", v["mean_nmse"], v["ci95"], v["n_subjects"], "h=2, capacity-matched k=64"))


def add_decoding(path: Path, rows: list[dict]) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    for name, v in d["cross_subject"].items():
        rows.append(row("D1 decoding", name, "balanced_accuracy",
                        v.get("subject_mean_balanced_accuracy", v["balanced_accuracy"]),
                        v.get("subject_ci95"), v["n_subjects"], "cross-subject, 5-fold, subject-level"))
    for name, v in d["cross_run_within_subject"].items():
        rows.append(row("D1 decoding", name, "balanced_accuracy", v["mean_balanced_accuracy"], v["ci95"], v["n_subjects"], "cross-run within subject"))


def add_controls(path: Path, rows: list[dict]) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    for h, block in d["horizons"].items():
        for name, v in block.items():
            rows.append(row("D1 sufficiency controls", name, "normalized_mse", v["mean_nmse"], v["ci95"], v["n_subjects"], h))


def add_csp(path: Path, rows: list[dict]) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    for name, v in d["cross_subject"].items():
        rows.append(row("D1 decoding", f"csp_{name}", "balanced_accuracy",
                        v["subject_mean_balanced_accuracy"], v["subject_ci95"], None, "cross-subject, 5-fold, subject-level"))
    for name, v in d["cross_run"].items():
        rows.append(row("D1 decoding", f"csp_{name}", "balanced_accuracy",
                        v["mean_balanced_accuracy"], v["ci95"], v["n_subjects"], "cross-run within subject"))


def add_robustness(path: Path, rows: list[dict]) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    for h, block in d["horizons"].items():
        for name, v in block.items():
            rows.append(row("D1 robustness", name, "normalized_mse", v["mean_nmse"], v["ci95"], v["n_subjects"], h))


def add_encoder(path: Path, rows: list[dict]) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    for h, block in d["horizons"].items():
        for name, v in block.items():
            if isinstance(v, dict):
                rows.append(row("D1 encoder ablation", name, "normalized_mse", v["mean_nmse"], v["ci95"], v["n_subjects"], h))


def add_structured(path: Path, rows: list[dict]) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    for h, block in d["horizons"].items():
        for name, v in block.items():
            rows.append(row("D1 structured loss", name, "normalized_mse", v["mean_nmse"], v["ci95"], v["n_subjects"], h))


def add_adaptive(path: Path, rows: list[dict]) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    for h, block in d["horizons"].items():
        for name, v in block.items():
            if name == "comparison":
                continue
            rows.append(row("D1 adaptive memory", name, "normalized_mse", v["mean_nmse"], v["ci95"], v["n_subjects"], h))


def add_abstraction(path: Path, rows: list[dict]) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    for k, v in d["forecast_h2"].items():
        rows.append(row("D1 abstraction sweep", f"forecast_pca{k}", "normalized_mse", v["mean_nmse"], v["ci95"], v["n_subjects"], "h = 0.5 s"))
    for k, v in d["decoding"].items():
        rows.append(row("D1 abstraction sweep", f"decoding_pca{k}", "balanced_accuracy", v["subject_mean"], v["ci95"], v["n_subjects"], "cross-subject"))


def add_locked(path: Path, rows: list[dict]) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    for h, block in d["horizons"].items():
        for key in ("adaptive_vs_best_fixed_locked", "adaptive_vs_8w", "adaptive_vs_16w"):
            v = block[key]
            rows.append(
                row(
                    "D1 locked test",
                    f"adaptive_vs_{v['base']}",
                    "normalized_mse_difference",
                    v["mean_difference"],
                    v["ci95_difference"],
                    v["n_subjects"],
                    h,
                )
            )


def add_v3(path: Path, rows: list[dict]) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    for h, block in d["horizons"].items():
        for key in ("vs_best_fixed", "vs_8w", "vs_16w"):
            v = block[key]
            rows.append(
                row(
                    "D1 v3 estimation",
                    f"adaptive_vs_{v['base']}",
                    "normalized_mse_difference",
                    v["mean_difference"],
                    v["ci95_difference"],
                    v["n_subjects"],
                    h,
                )
            )


def add_probabilistic(path: Path, rows: list[dict]) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    for name, metrics in d["results"].items():
        for metric in ("crps", "nll", "coverage90", "pit_ks", "sharpness"):
            v = metrics[metric]
            rows.append(row("D1 distributional", name, metric, v["mean"], v["ci95"], metrics["n_subjects"], "h = 0.5 s"))


def add_alignment(path: Path, rows: list[dict]) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    for key, label in (("frozen", "frozen_tangent"), ("aligned", "euclidean_alignment")):
        v = d[key]
        rows.append(row("D1 alignment", label, "balanced_accuracy", v["subject_mean"], v["ci95"], v["n_subjects"], "cross-subject"))
    v = d["paired_difference"]
    rows.append(row("D1 alignment", "ea_minus_frozen", "balanced_accuracy_difference", v["mean"], v["ci95"], v["n_subjects"], "cross-subject"))


def add_bundle(path: Path, rows: list[dict]) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    for kind, seeds in d.items():
        for model in ("pca_ridge", "mlp_pred", "sup_mlp", "bundle_g0.9", "bundle_g0.5"):
            for metric in ("latent_r2", "behaviour_r2"):
                vals = [seeds[s][model][metric] for s in seeds if metric in seeds[s].get(model, {})]
                if not vals:
                    continue
                rows.append(row("synthetic bundle probe", f"{kind}_{model}", metric, float(np.mean(vals)), [float(np.min(vals)), float(np.max(vals))], 3, "3 seeds, range shown"))


def add_synthetic(path: Path, rows: list[dict]) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    for kind in ("linear", "switching", "markov"):
        for h in ("h1", "h4"):
            block = d[kind][h]
            for name in ("L1", "L2", "L4", "L8", "L16", "L32", "raw_L1", "raw_L32", "pca32_L32"):
                if name not in block:
                    continue
                v = block[name]
                rows.append(row(f"synthetic {kind}", name, "normalized_mse", v["mean_nmse"], v["ci95"], v["n_subjects"], h))
            rec = block["latent_recovery"]
            for tag in ("L1", "L32", "raw_L32"):
                if tag not in rec:
                    continue
                rows.append(row(f"synthetic {kind}", f"latent_recovery_{tag}", "r2", rec[tag]["mean_r2"], rec[tag]["ci95"], None, h))
            if block["oracle"]["mean_nmse"] is not None:
                rows.append(row(f"synthetic {kind}", "oracle", "normalized_mse", block["oracle"]["mean_nmse"], None, block["oracle"]["n_subjects"], h))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=".research/neurobranch-mpsa/raw")
    ap.add_argument("--out", default=".research/neurobranch-mpsa/MODEL_PERFORMANCE_MATRIX.json")
    args = ap.parse_args()
    raw = Path(args.raw)
    rows: list[dict] = []
    for name, fn in (
        ("eeg_forecasting_results.json", add_forecasting),
        ("eeg_decoding_results.json", add_decoding),
        ("eeg_sufficiency_controls.json", add_controls),
        ("eeg_csp_results.json", add_csp),
        ("eeg_robustness_results.json", add_robustness),
        ("eeg_encoder_ablation.json", add_encoder),
        ("eeg_structured_dropout.json", add_structured),
        ("eeg_adaptive_memory.json", add_adaptive),
        ("eeg_abstraction_levels.json", add_abstraction),
        ("eeg_locked_adaptive_check.json", add_locked),
        ("eeg_v3_effect_estimate.json", add_v3),
        ("eeg_probabilistic_metrics.json", add_probabilistic),
        ("eeg_alignment.json", add_alignment),
        ("synthetic_bundle_net_probe.json", add_bundle),
        ("synthetic_context_results.json", add_synthetic),
    ):
        path = raw / name
        if path.exists():
            fn(path, rows)
        else:
            print(f"missing {path}")
    payload = {
        "schema": "mpsa-model-performance-matrix-1",
        "created": "2026-12-07",
        "note": "Rows are transcribed mechanically from the raw result JSON. Metrics are not comparable across experiments unless the protocol matches.",
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.out} with {len(rows)} rows")


if __name__ == "__main__":
    main()
