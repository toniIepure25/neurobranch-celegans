"""Frozen V15 deterministic scoring on the six historical evaluation recordings.

The configuration is read from V15_FROZEN_CONFIG.json.  No configuration is selected
using test outcomes in this script.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np

from neurobranch.evaluation_final import EvaluationSpec
from neurobranch.evaluation_final.inference import cluster_bootstrap_ci, leave_one_recording_out
from neurobranch.v14.evaluate import final_deterministic
from neurobranch.v15 import (
    DirectRidge, FrozenAR3, FrozenMLP, FrozenNLinear, Persistence, RecursiveAR,
    common_windows, load_split, v14_full_windows,
)

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
V14 = ROOT / ".research" / "neurobranch-v14" / "raw"
OUT = ROOT / ".research" / "neurobranch-v15" / "raw"
OUT.mkdir(parents=True, exist_ok=True)


def exact_sign_flip(d):
    d = np.asarray(d, float); obs = abs(float(d.mean()))
    vals = [abs(float(np.dot(s, d) / len(d))) for s in itertools.product((-1.0, 1.0), repeat=len(d))]
    return {"mean_difference": float(d.mean()), "n_pairs": int(len(d)),
            "p_two_sided_exact": float(np.mean(np.asarray(vals) >= obs - 1e-15)),
            "n_enumeration": int(2 ** len(d))}


def spec(model_id, C, H):
    return EvaluationSpec(model_id=model_id, dataset_id="baskoylu-flavell-2026",
                          recording_id="pooled-six-test-recordings", statistical_unit="recording",
                          prediction_mode="conditional",
                          information_contract=f"causal {C}-frame context; no future inputs",
                          forecast_origin=192, context_length=C, horizon=H,
                          target_population="23-neuron panel", predictive_law="deterministic",
                          units="z-scored fluorescence", axis_semantics="time-major",
                          missing_data_mask="none", score_estimator="fair", aggregation="pooled",
                          seed=20261206)


def per_horizon(pred, target):
    return [float(np.mean((pred[:, h, :] - target[:, h, :]) ** 2)) for h in range(target.shape[1])]


def fit_predict(label, split, C, H):
    tr = common_windows(split, split.train, C, H, min_origin=192)
    te = common_windows(split, split.test, C, H, min_origin=192)
    if label == "A0_persistence":
        m = Persistence()
    elif label == "A1_frozen_ar3":
        m = FrozenAR3(V14 / "fitted_models.npz")
    elif label == "A2_recursive":
        m = RecursiveAR(p=24, alpha=10.0)
    elif label == "A3_per_neuron":
        m = DirectRidge(mode="per_neuron", feature="raw", alpha=100.0)
    elif label == "A4_frozen_nlinear":
        m = FrozenNLinear(V14 / "fitted_models.npz")
    elif label == "A5_shared_C48":
        m = DirectRidge(mode="shared", feature="raw", alpha=100.0)
    elif label == "A6_mlp":
        m = FrozenMLP(V14 / "e2_mlp_state.pt")
    elif label.startswith("T1_C"):
        m = DirectRidge(mode="shared", feature="raw", alpha=100.0)
    elif label.startswith("T2_C"):
        m = DirectRidge(mode="shared", feature="multiscale", alpha=100.0)
    elif label.startswith("T3_C"):
        m = DirectRidge(mode="shared", feature="trend", alpha=100.0)
    elif label == "L0_C96":
        m = DirectRidge(mode="per_neuron", feature="raw", alpha=100.0)
    elif label == "L1_C96":
        m = DirectRidge(mode="shared", feature="raw", alpha=100.0)
    elif label == "L2_C96":
        m = DirectRidge(mode="shared_intercept", feature="raw", alpha=100.0)
    else:
        raise ValueError(label)
    m.fit(tr, split)
    return m, te, m.predict(te)


def main():
    t0 = time.time(); split = load_split(2027)
    frozen = json.loads((ROOT / ".research" / "neurobranch-v15" / "V15_FROZEN_CONFIG.json").read_text(encoding="utf-8"))
    selected = frozen["selected_model"]
    contexts = {
        "A0_persistence": 48, "A1_frozen_ar3": 48, "A2_recursive": 48,
        "A3_per_neuron": 48, "A4_frozen_nlinear": 48, "A5_shared_C48": 48,
        "A6_mlp": 48, "T1_C48": 48, "T1_C96": 96, "T1_C192": 192,
        "T2_C192": 192, "T3_C192": 192, "L0_C96": 96, "L1_C96": 96,
        "L2_C96": 96,
    }
    configs = list(contexts)
    preds, panels, timings, te_by_c, model_params = {}, {}, {}, {}, {}
    for label in configs:
        C = contexts[label]
        ts = time.time()
        m, te, p = fit_predict(label, split, C, 16)
        key = label
        preds[key] = p; te_by_c[key] = te; model_params[key] = int(getattr(m, "params", 0))
        panels[key] = final_deterministic(spec(label, C, 16), p, te.y, Persistence().predict(te))
        timings[key] = time.time() - ts
        print(label, round(panels[key]["mse"], 6), round(panels[key]["prediction_score"], 4),
              flush=True)
    selected_pred = preds[selected]; selected_te = te_by_c[selected]
    # Historical V14 E1 full-origin replay, as a separate diagnostic.
    full = v14_full_windows(split, split.test, 48, 16, stride=16)
    e1 = FrozenNLinear(V14 / "fitted_models.npz").fit(None)
    p_full = e1.predict(full)
    v14_full = {"mse": float(np.mean((p_full - full.y) ** 2)),
                "n_windows": len(full.x),
                "prediction_score": float(1 - np.mean((p_full - full.y) ** 2) /
                                          max(np.mean((Persistence().predict(full) - full.y) ** 2), 1e-15)),
                "note": "This is a replay of frozen V14 E1 on the V14 full-origin test windows; it is not the V15 common-origin ranking."}
    # Recording-level inference.
    per_rec = {k: {r: final_deterministic(spec(k, contexts[k], 16), preds[k][te_by_c[k].recordings == r],
                                         te_by_c[k].y[te_by_c[k].recordings == r],
                                         Persistence().predict(te_by_c[k])[te_by_c[k].recordings == r])
                   for r in split.test} for k in configs}
    inf = {"selected": selected, "selected_mse": panels[selected]["mse"],
           "selected_prediction_score": panels[selected]["prediction_score"],
           "selected_context": frozen["selected_config"]["context"],
           "selected_alpha": frozen["selected_alpha"],
           "relative_reduction_vs_A4_common": float((panels["A4_frozen_nlinear"]["mse"] - panels[selected]["mse"]) /
                                                    panels["A4_frozen_nlinear"]["mse"]),
           "relative_reduction_vs_A1_common": float((panels["A1_frozen_ar3"]["mse"] - panels[selected]["mse"]) /
                                                    panels["A1_frozen_ar3"]["mse"]),
           "pairwise": {}}
    for other in ("A1_frozen_ar3", "A2_recursive", "A3_per_neuron", "A4_frozen_nlinear",
                  "A5_shared_C48", "T1_C48", "T1_C192", "T2_C192", "L0_C96", "L2_C96"):
        d = np.array([per_rec[selected][r]["mse"] - per_rec[other][r]["mse"] for r in split.test])
        inf["pairwise"][f"{selected}__minus__{other}"] = exact_sign_flip(d)
    inf["leave_one_out_selected"] = leave_one_recording_out({r: per_rec[selected][r]["mse"] for r in split.test})
    inf["bootstrap_selected"] = cluster_bootstrap_ci({r: per_rec[selected][r]["mse"] for r in split.test})
    # Secondary horizons for the frozen feature/context/alpha.
    secondary = {}
    for H in (1, 5, 10, 20):
        m, te, p = fit_predict(selected, split, 96, H)
        ref = Persistence().predict(te)
        panel = final_deterministic(spec(f"{selected}_H{H}", 96, H), p, te.y, ref)
        secondary[f"H{H}"] = {"panel": panel, "per_horizon_mse": per_horizon(p, te.y),
                              "n_windows": len(te.x), "runtime_seconds": None}
        print("secondary", H, panel["mse"], panel["prediction_score"], flush=True)
    # Per-horizon selected H16.
    per_h = per_horizon(selected_pred, selected_te.y)
    doc = {
        "schema": "v15-final-deterministic-v1", "frozen_config": frozen,
        "candidates": {k: {"panel": panels[k], "per_recording": per_rec[k],
                           "params": model_params[k],
                           "runtime_seconds": timings[k]} for k in configs},
        "selected": {"label": selected, "panel": panels[selected],
                     "per_horizon_mse": per_h, "n_windows": len(selected_te.x),
                     "prediction_shape": list(selected_pred.shape)},
        "inference": inf, "v14_full_origin_replay": v14_full,
        "secondary_horizons": secondary,
        "runtime_seconds": time.time() - t0,
        "notes": ["Common-origin evaluation begins at origin 192 for every context length.",
                  "Frozen V14 A1/A4/A6 are references; A4 full-origin replay reproduces the historical V14 E1 run separately.",
                  "No test outcome selected the frozen configuration.",
                  "Six recording-level clusters; inference is descriptive."]
    }
    np.savez_compressed(OUT / "v15_deterministic_predictions.npz",
                        **{f"pred_{k}": v for k, v in preds.items()},
                        target=selected_te.y, origin=selected_te.origins,
                        recording=selected_te.recordings)
    (OUT / "v15_deterministic_results.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(json.dumps({"selected": selected, "mse": panels[selected]["mse"],
                      "score": panels[selected]["prediction_score"],
                      "vs_A4_common": inf["relative_reduction_vs_A4_common"],
                      "vs_A1_common": inf["relative_reduction_vs_A1_common"],
                      "v14_full_replay": v14_full["mse"],
                      "runtime": doc["runtime_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
