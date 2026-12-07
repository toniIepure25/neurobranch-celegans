"""Bounded V15 checks of V14 context, population and sign-flip artefacts."""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np

from neurobranch.evaluation_final import mse
from neurobranch.v14 import PopulationLinear, load_split, windows
from neurobranch.v14.population import _fit_predict
from neurobranch.v15.data import common_windows

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
V14 = ROOT / ".research" / "neurobranch-v14"
OUT = ROOT / ".research" / "neurobranch-v15" / "raw"
OUT.mkdir(parents=True, exist_ok=True)


def exact_sign_flip(d):
    d = np.asarray(d, float); obs = abs(float(d.mean())); n = len(d)
    vals = []
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        vals.append(abs(float(np.dot(signs, d) / n)))
    return {"mean_difference": float(d.mean()), "n_pairs": int(n),
            "p_two_sided_exact": float(np.mean(np.asarray(vals) >= obs - 1e-15)),
            "n_enumeration": int(2 ** n)}


def context_audit(split):
    out = {}
    for C in (12, 24, 48, 96, 192):
        tr = windows(split, split.train, C, 16, stride=16)
        te = windows(split, split.test, C, 16, stride=16)
        common = common_windows(split, split.test, C, 16, min_origin=192)
        key = f"C{C}"
        out[key] = {
            "v14_train_windows": len(tr.x), "v14_test_windows": len(te.x),
            "common_train_windows": len(common_windows(split, split.train, C, 16).x),
            "common_test_windows": len(common.x),
            "v14_test_origins_first_last": [int(te.origins.min()), int(te.origins.max())],
            "common_origins_first_last": [int(common.origins.min()), int(common.origins.max())],
            "common_origin_per_recording": len(common.origins) // len(split.test),
        }
    # Target identity on the shared origin set: compare C=48 target rows by
    # recording/origin key with C=12 and C=192.
    def keyed(w):
        return {(str(r), int(o)): y for r, o, y in zip(w.recordings, w.origins, w.y)}
    base = keyed(common_windows(split, split.test, 48, 16))
    for C in (12, 24, 96, 192):
        other = keyed(common_windows(split, split.test, C, 16))
        same = set(base) == set(other)
        maxdiff = max(float(np.max(np.abs(base[k] - other[k]))) for k in base) if same else None
        out[f"C{C}"]["targets_identical_to_C48_common"] = same
        out[f"C{C}"]["target_max_abs_difference"] = maxdiff
    intersect = None
    sets = {}
    for C in (12, 24, 48, 96, 192):
        w = common_windows(split, split.test, C, 16)
        sets[C] = {(str(r), int(o)) for r, o in zip(w.recordings, w.origins)}
    intersect = set.intersection(*sets.values())
    out["common_origin_intersection_all_contexts"] = len(intersect)
    out["common_origin_union_all_contexts"] = len(set.union(*sets.values()))
    return out


def population_audit(split):
    C, H = 48, 16
    tr = windows(split, split.train, C, H, stride=16)
    te = windows(split, split.test, C, H, stride=16)
    p2 = PopulationLinear("aligned", alpha=10.0)
    rows, ys, tids = p2._features(tr, True)
    X = np.vstack(rows); Y = np.vstack(ys)
    # Alignment check for a few rows: the overwritten target block must equal the
    # target neuron's own context.
    checks = []
    for k in (0, 1, 22):
        idx = np.where(tids == k)[0][0]
        sample = idx - k * len(tr.x)
        checks.append(bool(np.allclose(X[idx, k * C:(k + 1) * C], tr.x[sample, :, k])))
    xm, xs = X.mean(0), X.std(0) + 1e-8
    Xs = (X - xm) / xs
    sv = np.linalg.svd(Xs, compute_uv=False)
    # Full P2 refit on V14 train and its residual-target variant.
    p2.fit(tr); pred = p2.predict(te)
    rows_te, _, _ = p2._features(te, False)
    Xte = np.vstack(rows_te)
    Xte_s = (Xte - p2.s[0]) / p2.s[1]
    pred_delta = Xte_s @ p2.W + p2.s[2]
    pred_resid = pred_delta.reshape(len(te.x), 23, H).transpose(0, 2, 1) + te.x[:, -1:, :]
    # Own-only shared local (population block zeroed) diagnostic, same row layout.
    own_rows = []
    for k in range(23):
        f = np.zeros((len(tr.x), C * 23))
        f[:, k * C:(k + 1) * C] = tr.x[:, :, k]
        oh = np.zeros((len(tr.x), 23)); oh[:, k] = 1.0
        own_rows.append(np.concatenate([f, oh], axis=1))
    Xo = np.vstack(own_rows)
    Wo = _fit_predict(Xo, Y, Xo, 10.0)[1]
    xmo = Xo.mean(0); xso = Xo.std(0) + 1e-8; ymo = Y.mean(0)
    own_te = []
    for k in range(23):
        f = np.zeros((len(te.x), C * 23))
        f[:, k * C:(k + 1) * C] = te.x[:, :, k]
        oh = np.zeros((len(te.x), 23)); oh[:, k] = 1.0
        own_te.append(np.concatenate([f, oh], axis=1))
    Xot = np.vstack(own_te)
    own_pred = ((Xot - xmo) / xso) @ Wo + ymo
    own_pred = own_pred.reshape(len(te.x), 23, H).transpose(0, 2, 1) + te.x[:, -1:, :]
    return {
        "feature_shape": list(X.shape), "target_rows": list(Y.shape),
        "target_alignment_checks": checks,
        "condition_number_standardized": float(sv[0] / max(sv[-1], 1e-15)),
        "numerical_rank": int(np.sum(sv > 1e-10)),
        "p2_mse_reproduction": float(mse(pred, te.y)),
        "p2_residualized_mse": float(mse(pred_resid, te.y)),
        "own_only_shared_mse": float(mse(own_pred, te.y)),
        "p2_params": int(p2.params),
        "notes": [
            "P2 features contain all-neuron contexts and a target identity block; the target own-neuron block is preserved.",
            "Residualized P2 predicts the future difference from the same features and adds the last frame.",
            "Own-only zeroes the population block while preserving row layout and identity.",
        ],
    }


def main():
    t0 = time.time(); split = load_split(2027)
    ctx = context_audit(split)
    pop = population_audit(split)
    v14 = json.loads((V14 / "raw" / "deterministic_results.json").read_text(encoding="utf-8"))
    recs = v14["test_recordings"]
    pair_id = "E1_nlinear__minus__N1_ar3"
    d = np.array([v14["models"]["E1_nlinear"]["per_recording"][r]["mse"] -
                  v14["models"]["N1_ar3"]["per_recording"][r]["mse"] for r in recs])
    exact = exact_sign_flip(d)
    doc = {
        "schema": "v15-targeted-diagnostics-v1",
        "context": ctx,
        "v14_sign_flip": {
            "reported": v14["inference"]["pairwise_mse_differences"][pair_id],
            "exact_enumeration": exact,
            "note": "V14 helper is Monte Carlo with 20,000 draws despite its name; n=6 exact enumeration has 64 sign patterns and a 0.03125 floor.",
        },
        "population": pop,
        "runtime_seconds": time.time() - t0,
    }
    (OUT / "v14_targeted_diagnostics.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(json.dumps({"context_keys": list(ctx), "population": {k: pop[k] for k in
                     ("feature_shape", "condition_number_standardized", "numerical_rank",
                      "p2_mse_reproduction", "p2_residualized_mse", "own_only_shared_mse")},
                     "exact": exact}, indent=2))
    print("runtime", round(doc["runtime_seconds"], 2))


if __name__ == "__main__":
    main()
