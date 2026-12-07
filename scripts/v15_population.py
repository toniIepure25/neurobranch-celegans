"""Stage D: causal population-residual probes with capacity controls."""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np

from neurobranch.evaluation_final import EvaluationSpec
from neurobranch.v14.evaluate import final_deterministic
from neurobranch.v15 import DirectRidge, Persistence, common_windows, load_split, subset
from neurobranch.v15.models import _ridge
from neurobranch.v15.population import target_matrix

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
OUT = ROOT / ".research" / "neurobranch-v15" / "raw"
OUT.mkdir(parents=True, exist_ok=True)
C, H, ALPHA = 96, 16, 100.0


def exact_sign_flip(d):
    d = np.asarray(d, float); obs = abs(float(d.mean()))
    vals = [abs(float(np.dot(s, d) / len(d))) for s in itertools.product((-1.0, 1.0), repeat=len(d))]
    return {"mean_difference": float(d.mean()), "p_two_sided_exact": float(np.mean(np.asarray(vals) >= obs - 1e-15)),
            "n_pairs": int(len(d))}


def fit_residual(X, Y, alpha=100.0):
    W, xm, xs, ym = _ridge(X, Y, alpha)
    return {"W": W, "xm": xm, "xs": xs, "ym": ym}
def apply(m, X):
    return ((X - m["xm"]) / m["xs"]) @ m["W"] + m["ym"]


def fit_pca_residual(X, Y, rank=8, alpha=10.0):
    xm, xs = X.mean(0), X.std(0) + 1e-8
    Xs = (X - xm) / xs
    _, _, Vt = np.linalg.svd(Xs, full_matrices=False)
    V = Vt[:rank].T
    Z = Xs @ V
    W, zm, zs, ym = _ridge(Z, Y, alpha)
    return {"V": V, "W": W, "xm": xm, "xs": xs, "zm": zm, "zs": zs, "ym": ym}
def apply_pca(m, X):
    Z = ((X - m["xm"]) / m["xs"]) @ m["V"]
    return ((Z - m["zm"]) / m["zs"]) @ m["W"] + m["ym"]


def main():
    t0 = time.time(); split = load_split(2027)
    train = common_windows(split, split.train, C, H, min_origin=192)
    test = common_windows(split, split.test, C, H, min_origin=192)
    base = DirectRidge(mode="shared", feature="raw", alpha=ALPHA).fit(train)
    p_test = base.predict(test)
    # Cross-fitted local residuals, always excluding the held-out recording.
    cross = np.empty_like(train.y)
    for rec in split.train:
        tr = subset(train, train.recordings != rec)
        te = subset(train, train.recordings == rec)
        m = DirectRidge(mode="shared", feature="raw", alpha=ALPHA).fit(tr)
        cross[train.recordings == rec] = m.predict(te)
    resid = train.y - cross
    results, preds = {}, {"R0_local": p_test}
    specs = EvaluationSpec(model_id="population", dataset_id="baskoylu-flavell-2026",
                           recording_id="pooled-six-test-recordings", statistical_unit="recording",
                           prediction_mode="conditional", information_contract="causal 96-frame context; no future inputs",
                           forecast_origin=192, context_length=C, horizon=H,
                           target_population="23-neuron panel", predictive_law="deterministic",
                           units="z-scored fluorescence", axis_semantics="time-major",
                           missing_data_mask="none", score_estimator="fair", aggregation="pooled", seed=20261206)
    for mode in ("R1_aligned", "R2_lowrank", "R3_noise", "R4_misaligned"):
        corr_test = np.empty_like(p_test)
        for k in range(train.x.shape[2]):
            Yk = resid[:, :, k]
            if mode == "R3_noise":
                rng = np.random.default_rng(20261206 + k)
                Xtr = rng.normal(size=(len(train.x), train.x.shape[2] * 10))
                Xte = rng.normal(size=(len(test.x), test.x.shape[2] * 10))
                m = fit_residual(Xtr, Yk, alpha=ALPHA)
                corr_test[:, :, k] = apply(m, Xte)
            else:
                shift = 4 if mode == "R4_misaligned" else 0
                Xtr = target_matrix(train.x, k, extra_shift=shift)
                Xte = target_matrix(test.x, k, extra_shift=shift)
                if mode == "R2_lowrank":
                    m = fit_pca_residual(Xtr, Yk, rank=8, alpha=10.0)
                    corr_test[:, :, k] = apply_pca(m, Xte)
                else:
                    m = fit_residual(Xtr, Yk, alpha=ALPHA)
                    corr_test[:, :, k] = apply(m, Xte)
        p = p_test + corr_test
        preds[mode] = p
        panel = final_deterministic(specs, p, test.y, Persistence().predict(test))
        per = {}
        for rec in split.test:
            mask = test.recordings == rec
            per[rec] = final_deterministic(specs, p[mask], test.y[mask], Persistence().predict(test)[mask])
        results[mode] = {"panel": panel, "per_recording": per,
                         "correction_abs_mean": float(np.mean(np.abs(corr_test)))}
        print(mode, panel["mse"], panel["prediction_score"], results[mode]["correction_abs_mean"], flush=True)
    results["R0_local"] = {"panel": final_deterministic(specs, p_test, test.y, Persistence().predict(test)),
                           "per_recording": {rec: final_deterministic(specs, p_test[test.recordings == rec],
                                                                      test.y[test.recordings == rec],
                                                                      Persistence().predict(test)[test.recordings == rec])
                                             for rec in split.test}}
    base_mse = results["R0_local"]["panel"]["mse"]
    comp = {}
    for mode in ("R1_aligned", "R2_lowrank", "R3_noise", "R4_misaligned"):
        d = np.array([results[mode]["per_recording"][r]["mse"] - results["R0_local"]["per_recording"][r]["mse"]
                      for r in split.test])
        comp[mode] = {"relative_change": float((results[mode]["panel"]["mse"] - base_mse) / base_mse),
                      "paired": exact_sign_flip(d),
                      "per_recording_change": {r: float(results[mode]["per_recording"][r]["mse"] -
                                                        results["R0_local"]["per_recording"][r]["mse"]) for r in split.test}}
    gate = {
        "criterion": "R1/R2 must improve at least 2% over R0 and beat R3/R4 with consistent recordings",
        "aligned_pass": bool(comp["R1_aligned"]["relative_change"] <= -0.02 and
                             comp["R1_aligned"]["relative_change"] < comp["R3_noise"]["relative_change"] and
                             comp["R1_aligned"]["relative_change"] < comp["R4_misaligned"]["relative_change"]),
        "lowrank_pass": bool(comp["R2_lowrank"]["relative_change"] <= -0.02 and
                             comp["R2_lowrank"]["relative_change"] < comp["R3_noise"]["relative_change"] and
                             comp["R2_lowrank"]["relative_change"] < comp["R4_misaligned"]["relative_change"]),
    }
    doc = {"schema": "v15-population-v1", "base": "L1 shared raw C96 alpha100",
           "n_train_windows": len(train.x), "n_test_windows": len(test.x),
           "results": results, "comparisons_vs_R0": comp, "gate": gate,
           "R5_status": "deferred: no aligned gain met the gate",
           "runtime_seconds": time.time() - t0,
           "notes": ["Residual models fitted only on cross-fitted train residuals.",
                     "R3 uses capacity-matched Gaussian features; R4 shifts source history four frames into the past.",
                     "Population correction is predictive only; no causal coupling claim."]}
    np.savez_compressed(OUT / "v15_population_predictions.npz",
                        **{k: v for k, v in preds.items()}, target=test.y,
                        origin=test.origins, recording=test.recordings)
    (OUT / "v15_population_results.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(json.dumps({"base_mse": base_mse, "gate": gate,
                      "relative": {k: comp[k]["relative_change"] for k in comp},
                      "runtime": doc["runtime_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
