"""Rescore frozen NeuroBranch point predictions without fitting or modifying the archives."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from neurobranch.apa.metrics import EXTENSION_VERSION, point_panel
from neurobranch.evaluation_final import EvaluationSpec
from neurobranch.v15 import DirectRidge, FrozenNLinear, common_windows, load_split, v14_full_windows

SOURCES = {
    "v14_full_h16": ("v14", "deterministic", "pred_E0_persistence", 48, 48, "9842fa8", "52a86c5"),
    "v15_common_h16": ("v15", "v15_deterministic", "pred_A0_persistence", 192, 192, "9e3ba87", "722c6b9"),
    "v15_population_h16": ("v15", "v15_population", None, 96, 192, "9e3ba87", "722c6b9"),
}
CONTEXT = {"A0_persistence": 1, "E0_persistence": 1,
           "A1_frozen_ar3": 3, "A2_recursive": 24, "A3_per_neuron": 48,
           "A4_frozen_nlinear": 48, "A6_mlp": 48, "N1_ar3": 3, "N3_var1": 1,
           "N6_m4": 2, "N7_m5": 2}


def source(path, root):
    return {"path": path.relative_to(root).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def legacy_scores(root):
    entries = {}
    for version, settings in {
        "v14": ("raw/probabilistic_results.json", None, 48, 48),
        "v15": ("raw/v15_probabilistic_results.json", "results", 96, 192),
        "v13-finalization": ("CORRECTED_MODEL_PERFORMANCE_MATRIX.json", None, None, None),
    }.items():
        relative, key, context, origin = settings
        path = root / f"neurobranch-{version}" / relative
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw = path.parent
        predictions = {
            "v14": raw / "probabilistic_predictions.npz",
            "v15": raw / "v15_probabilistic_predictions.npz",
        }
        entries[version] = {
            "status": "archived reported scores",
            "source": source(path, root),
            "archived_partial_or_complete_law_arrays": (
                source(predictions[version], root) if version in predictions else None
            ),
            "context_label": context,
            "minimum_origin": origin,
            "protocol_note": {
                "v14": "H5 only; E1 laws in arrays, M4/M5 use reconstructed parameters.",
                "v15": "H5 only; selected_mean stores the uncorrected local prediction. Add mean_<U> for each archived U law.",
                "v13-finalization": "Apply the V13-B erratum. No cross-version Energy ranking.",
            }[version],
            "results": payload[key] if key else payload,
        }
    return entries


def recover(root):
    split = load_split(2027)
    full = v14_full_windows(split, split.test, 48, 16)
    common = common_windows(split, split.test, 192, 16)
    output = {"schema": "apa-current-performance-1", "metric_version": "v14-eval-1",
              "extension": EXTENSION_VERSION, "dataset": split.audit,
              "split": {"seed": 2027, "train": split.train, "val": split.val, "evaluation": split.test},
              "targets": {"segment_start_frame": 320, "target_frame": "320 + origin + horizon_index_0",
                          "stride": 16, "mask": "none after frozen preprocessing"},
              "protocols": {}, "coefficient_replay": {},
              "archived_probabilistic_results": legacy_scores(root)}
    for name, (version, stem, reference_key, context, origin, code, archive) in SOURCES.items():
        directory = root / f"neurobranch-{version}" / "raw"
        path = directory / f"{stem}_predictions.npz"
        windows = full if version == "v14" else common
        with np.load(path, allow_pickle=False) as arrays:
            target, recording = arrays["target"], arrays["recording"]
            np.testing.assert_array_equal(target, windows.y)
            np.testing.assert_array_equal(recording, windows.recordings)
            np.testing.assert_array_equal(arrays["origin"], windows.origins)
            reference = np.broadcast_to(windows.x[:, -1:, :], target.shape)
            if reference_key:
                np.testing.assert_array_equal(reference, arrays[reference_key])
            protocol = {"source": source(path, root), "model_code_commit": code,
                        "reported_results": source(directory / f"{stem}_results.json", root),
                        "archive_commit": archive, "n_origins": len(target),
                        "models": {}, "status": "rescored frozen prediction arrays"}
            for key in arrays.files:
                if key in {"target", "recording", "origin"}:
                    continue
                model = key.removeprefix("pred_")
                prediction = arrays[key]
                suffix = model.rsplit("_C", 1)
                model_context = int(suffix[1]) if len(suffix) == 2 else CONTEXT.get(model, context)
                spec = EvaluationSpec(
                    model, "baskoylu-flavell-2026", "six historical recordings", "recording",
                    "conditional", "frozen historical model and causal prefix; see source protocol",
                    origin, model_context, 16, "23 neuron-class means", "deterministic",
                    "prefix-z-scored fluorescence", "time-major", "none", "fair",
                    "pooled origin/horizon/channel", 2027,
                )
                pooled = point_panel(spec, prediction, target, reference)
                mse_reference = np.linalg.norm((prediction - target).ravel()) ** 2 / target.size
                np.testing.assert_allclose(pooled["mse"], mse_reference, rtol=1e-12, atol=1e-14)
                by_recording = {
                    rec: point_panel(replace(spec, recording_id=rec), prediction[take], target[take], reference[take])
                    for rec in split.test for take in [recording == rec]
                }
                protocol["models"][model] = {
                    "prediction_key": key, "spec": spec.to_dict(), "pooled": pooled,
                    "per_recording": by_recording,
                    "per_horizon": [
                        point_panel(replace(spec, horizon=1), prediction[:, h:h+1], target[:, h:h+1], reference[:, h:h+1])
                        for h in range(16)
                    ],
                    "per_class": {
                        label: point_panel(spec, prediction[:, :, i:i+1], target[:, :, i:i+1], reference[:, :, i:i+1])
                        for i, label in enumerate(split.audit["panel"])
                    },
                }
            if version == "v14":
                fit_path = directory / "fitted_models.npz"
                chosen = FrozenNLinear(fit_path).fit(full).predict(full)
                expected = arrays["pred_E1_nlinear"]
            elif name == "v15_common_h16":
                fit_path = directory / "v15_fitted_models.npz"
                with np.load(fit_path, allow_pickle=False) as fit:
                    model = DirectRidge(mode="shared", feature="raw", alpha=float(fit["alpha"][0]))
                    model.W, model.xm, model.xs, model.ym = [fit[f"selected_{k}"] for k in ("W", "xm", "xs", "ym")]
                    model.b = None
                chosen = model.predict(replace(common, x=common.x[:, -96:]))
                expected = arrays["pred_L1_C96"]
            else:
                fit_path = None
            if fit_path:
                np.testing.assert_allclose(chosen, expected, rtol=1e-12, atol=1e-12)
                output["coefficient_replay"][name] = {
                    "parameters": source(fit_path, root), "max_abs_difference": float(np.max(np.abs(chosen - expected))),
                }
        output["protocols"][name] = protocol
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = recover(args.research_root)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["coefficient_replay"])


if __name__ == "__main__":
    main()
