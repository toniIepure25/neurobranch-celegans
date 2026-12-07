"""V14 Track B matched deterministic benchmark, C=48 H=16."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from neurobranch.evaluation_final import EvaluationSpec, deterministic_panel
from neurobranch.evaluation_final.inference import (
    cluster_bootstrap_ci,
    exact_sign_flip_paired,
    leave_one_recording_out,
)
from neurobranch.v14 import AR3, M4Law, Persistence, RidgeNLinear, TorchMLP, VAR1, load_split, windows
from neurobranch.v14.evaluate import final_deterministic

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
OUT = ROOT / ".research" / "neurobranch-v14" / "raw"
OUT.mkdir(parents=True, exist_ok=True)
C, H, STRIDE = 48, 16, 16


def main():
    t0 = time.time()
    split = load_split(2027)
    train = windows(split, split.train, C, H, stride=STRIDE)
    val = windows(split, split.val, C, H, stride=STRIDE)
    test = windows(split, split.test, C, H, stride=STRIDE)
    models = {
        "E0_persistence": Persistence(),
        "E1_nlinear": RidgeNLinear(alpha=1.0),
        "E2_mlp": TorchMLP(hidden=64, epochs=50, seed=20261206),
        "N1_ar3": AR3(alpha=100.0),
        "N3_var1": VAR1(alpha=1000.0),
        "N6_m4": M4Law("M4"),
        "N7_m5": M4Law("M5"),
    }
    preds, panels, timings = {}, {}, {}
    for name, model in models.items():
        ts = time.time()
        if name in ("E0_persistence",):
            model.fit(train)
        elif name in ("E1_nlinear", "E2_mlp"):
            model.fit(train)
        elif name == "N1_ar3":
            model.fit(train, split)
        elif name == "N3_var1":
            model.fit(train, split)
        else:
            model.fit(train)
        preds[name] = model.predict(test, split) if name in ("N6_m4", "N7_m5") else model.predict(test)
        timings[name] = time.time() - ts
    ref = preds["E0_persistence"]
    spec = EvaluationSpec(model_id="multi_model", dataset_id="baskoylu-flavell-2026",
                          recording_id="pooled-six-test-recordings", statistical_unit="recording",
                          prediction_mode="conditional", information_contract="causal 48-frame context; no future inputs",
                          forecast_origin=48, context_length=48, horizon=16,
                          target_population="23-neuron panel", predictive_law="deterministic",
                          units="z-scored fluorescence", axis_semantics="time-major",
                          missing_data_mask="none", score_estimator="fair", aggregation="pooled",
                          seed=20261206)
    for name, p in preds.items():
        panel = final_deterministic(spec, p, test.y, ref)
        per_rec = {}
        for rec in split.test:
            m = test.recordings == rec
            per_rec[rec] = deterministic_panel(p[m], test.y[m], ref[m])
        panels[name] = {"panel": panel, "per_recording": per_rec}
    # Recording-level inference.
    inf = {"statistical_unit": "recording", "n_recordings": len(split.test),
           "comparisons_vs_persistence": {}, "primary_model": "E1_nlinear"}
    for name in models:
        vals = {r: panels[name]["per_recording"][r]["mse"] for r in split.test}
        ref_vals = {r: panels["E0_persistence"]["per_recording"][r]["mse"] for r in split.test}
        d = np.array([vals[r] - ref_vals[r] for r in split.test])
        inf["comparisons_vs_persistence"][name] = {
            "mse_by_recording": vals, "bootstrap": cluster_bootstrap_ci(vals),
            "paired_difference": exact_sign_flip_paired(d),
            "leave_one_out": leave_one_recording_out(vals),
            "mean_per_recording_ratio": float(np.mean([vals[r] / ref_vals[r] for r in split.test])),
        }
    # Pairwise primary vs N6/N7 and E1/E2.
    pairs = {}
    for a in ("E1_nlinear", "E2_mlp", "N6_m4", "N7_m5"):
        for b in ("E0_persistence", "N1_ar3", "N3_var1", "N6_m4", "N7_m5", "E2_mlp"):
            if a == b or (a, b) in pairs or (b, a) in pairs:
                continue
            d = np.array([panels[a]["per_recording"][r]["mse"] - panels[b]["per_recording"][r]["mse"] for r in split.test])
            pairs[f"{a}__minus__{b}"] = exact_sign_flip_paired(d)
    inf["pairwise_mse_differences"] = pairs
    np.savez_compressed(OUT / "deterministic_predictions.npz", **{f"pred_{k}": v for k, v in preds.items()},
                        target=test.y, origin=test.origins, recording=test.recordings)
    result = {"schema": "v14-deterministic-v1", "context": C, "horizon": H, "stride": STRIDE,
              "train_recordings": split.train, "val_recordings": split.val, "test_recordings": split.test,
              "n_train_windows": len(train.x), "n_test_windows": len(test.x),
              "models": {k: {"panel": v["panel"], "per_recording": v["per_recording"],
                             "runtime_seconds": timings[k],
                             "parameters": int(getattr(models[k], "params", 0))} for k, v in panels.items()},
              "evaluation_spec": spec.to_dict(),
              "inference": inf, "runtime_seconds": time.time() - t0,
              "notes": ["Prior-used recordings; no new data.", "M4/M5 use EC prefix state (last 2 frames), not the full C=48 context.",
                        "NLinear and MLP are independent implementations of published architectures, not official POCO checkpoints.",
                        "M4/M5 predictions are conditional means; no autonomous claim."]}
    (OUT / "deterministic_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: {"mse": round(v["panel"]["mse"], 6), "prediction_score": round(v["panel"]["prediction_score"], 4),
                          "params": int(getattr(models[k], "params", 0))} for k, v in panels.items()}, indent=2))
    print("runtime", round(result["runtime_seconds"], 2))


if __name__ == "__main__":
    main()
