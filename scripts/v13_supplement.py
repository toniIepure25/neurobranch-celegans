"""Supplementary V13 diagnostics: Mode B, initialization sensitivity, temporal controls."""

from __future__ import annotations

import gzip
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from neurobranch.metric_integrity import (
    across_origin_variance,
    compare_variance_estimates,
    lagged_covariance,
    stationary_process_variance,
)
from neurobranch.v13.reevaluation import (
    _from_increment,
    _from_local_ar,
    build_registry,
    evaluate_conditional,
    independent_noise_candidate,
    persistence_candidate,
)
from neurobranch.v12.data import load_baskoylu
from neurobranch.v12.metrics import ac1, variogram_score
from neurobranch.v12.models import fit_increment_ar, fit_local_ar

from v13_run import cluster_bootstrap, split_recs, summarize_conditional

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / ".research" / "neurobranch-v13"


def phase_randomize(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = np.empty_like(x)
    n = x.shape[0]
    freqs = np.fft.rfftfreq(n)
    for j in range(x.shape[1]):
        spec = np.fft.rfft(x[:, j])
        phase = rng.uniform(0, 2 * np.pi, spec.shape)
        phase[0] = 0.0
        if n % 2 == 0:
            phase[-1] = 0.0
        out[:, j] = np.fft.irfft(np.abs(spec) * np.exp(1j * phase), n=n)
    return out


def main():
    t0 = time.perf_counter()
    recs, _ = load_baskoylu()
    split = split_recs(recs)
    by = {r.recording_id: r for r in recs}
    Y = {k: v.Y[320:] for k, v in by.items()}
    test_ids = list(split["test"])
    pack = build_registry(recs, split)
    glob = pack["global_models"]

    all_models = [(mid, {te: glob[mid] for te in test_ids}) for mid in ("M4", "M5", "M6", "M7", "M8", "M9", "M10", "M11")]
    for mid, p in (("M1", 1), ("M2", 3)):
        per = {te: _from_local_ar(fit_local_ar(by[te].Y[:320], p), mid, "per test 320-frame prefix") for te in test_ids}
        all_models.append((mid, per))
    all_models.append(
        ("M3", {te: _from_increment(fit_increment_ar(by[te].Y[:320], 3), "M3", "per test 320-frame prefix") for te in test_ids})
    )
    ctrl = {"M0": {}, "M12": {}}
    for te in test_ids:
        ctrl["M0"][te] = persistence_candidate(by[te].Y[:320], "M0")
        ctrl["M12"][te] = independent_noise_candidate(by[te].Y[:320], "M12")
    all_models.extend(ctrl.items())

    mode_b = {}
    mode_b_rows = {}
    for mid, per in all_models:
        rows = []
        for te, c in per.items():
            item = evaluate_conditional(c, Y[te], [199], horizons=(100,), joint_horizons=())
            for row in item["rows"]:
                row["test"] = te
            rows.extend(item["rows"])
        mode_b_rows[mid] = rows
        if rows:
            mode_b[mid] = {
                "n": len(rows),
                "mse": cluster_bootstrap(rows, "mse", None),
                "e1_marginal_90": cluster_bootstrap(rows, "e1_marginal_90", None),
                "e1_simultaneous_90": cluster_bootstrap(rows, "e1_simultaneous_90", None),
                "e1_nll": cluster_bootstrap(rows, "e1_nll", None),
                "e1_crps": cluster_bootstrap(rows, "e1_crps", None),
                "finite_rows": int(sum(bool(np.isfinite(r["mse"])) for r in rows)),
            }
    with gzip.open(OUT / "raw" / "mode_b_rows.json.gz", "wt", encoding="utf-8") as f:
        json.dump(mode_b_rows, f)
    (OUT / "raw" / "mode_b_summary.json").write_text(json.dumps(mode_b, indent=2), encoding="utf-8")

    # Initialization sensitivity for the only true latent-filter model with a nonzero P0.
    init = {}
    for scale in (0.0, 1.0, 4.0):
        c = replace(glob["M11"], meta={**glob["M11"].meta, "p0_scale": scale})
        rows = []
        for te in test_ids:
            item = evaluate_conditional(c, Y[te], list(range(8, len(Y[te]) - 21, 12)), horizons=(1, 5), joint_horizons=())
            for row in item["rows"]:
                row["test"] = te
            rows.extend(item["rows"])
        init[str(scale)] = summarize_conditional(rows, f"M11_p0_scale_{scale}", horizons=(1, 5), joint_horizons=())
    (OUT / "raw" / "initialization_sensitivity.json").write_text(json.dumps(init, indent=2), encoding="utf-8")

    # V2 across-origin variance, matched to the observed origins.
    v2 = {}
    for mid, per in all_models:
        vals = []
        for te, c in per.items():
            starts = list(range(8, len(Y[te]) - 21, 12))
            prep = c.prepare(Y[te])
            pred = np.array([c.marginals(Y[te], t, 5, prep)[0] for t in starts])
            truth = np.array([Y[te][t + 1 : t + 6] for t in starts])
            a = across_origin_variance(pred, horizon=5)
            b = across_origin_variance(truth, horizon=5)
            cmp = compare_variance_estimates(a, b)
            vals.append({"test": te, "ratio": cmp.get("ratio"), "comparable": cmp.get("comparable"), "reason": cmp.get("reason")})
        ratios = [v["ratio"] for v in vals if v["ratio"] is not None]
        v2[mid] = {"per_test": vals, "mean_ratio": float(np.mean(ratios)) if ratios else None, "n": len(ratios)}
    (OUT / "raw" / "v2_across_origin.json").write_text(json.dumps(v2, indent=2), encoding="utf-8")

    # V4 stationary process variance, and V6 lagged covariance for one test.
    v4 = {}
    v6 = {}
    for mid, c in glob.items():
        augmented = bool(c.meta.get("augmented_constant"))
        A = c.A[:-1, :-1] if augmented else c.A
        Q = c.q_state[:-1, :-1] if augmented else c.q_state
        C = c.H[:, :-1] if augmented else c.H
        est = stationary_process_variance(A, Q, C=C, R=c.R)
        v4[mid] = est.as_dict()
        te = test_ids[0]
        sim = c.simulate(Y[te][:100], 100, 32, 20261206, c.prepare(Y[te][:100]))
        a = lagged_covariance(sim, 1)
        b = lagged_covariance(Y[te][100:200], 1)
        v6[mid] = {"simulated": a.as_dict(), "observed": b.as_dict(), "comparison": compare_variance_estimates(a, b)}
    (OUT / "raw" / "v4_stationary.json").write_text(json.dumps(v4, indent=2), encoding="utf-8")
    (OUT / "raw" / "v6_lagged.json").write_text(json.dumps(v6, indent=2), encoding="utf-8")

    # V5 across-recording variance of 100-frame means (recording is the unit).
    rec_means = np.array([Y[te][100:200].mean(0) for te in test_ids])
    v5 = {
        "unit": "recording",
        "n": len(test_ids),
        "mean_unit_variance_of_recording_means": float(np.mean(np.var(rec_means, axis=0, ddof=1))),
        "per_unit": np.var(rec_means, axis=0, ddof=1).tolist(),
        "note": "only six test recordings; descriptive, no stable across-recording population claim",
    }
    (OUT / "raw" / "v5_across_recording.json").write_text(json.dumps(v5, indent=2), encoding="utf-8")

    # Temporal controls on the same 100-frame window used by autonomous mode.
    rng = np.random.default_rng(20261206)
    controls = {"observed": {}, "shuffled": {}, "phase_randomized": {}}
    for te in test_ids:
        win = Y[te][100:200]
        controls["observed"][te] = {
            "temporal_variance": float(np.mean(np.var(win, axis=0))),
            "ac1": float(ac1(win)),
            "variogram": float(variogram_score(win[None, ...], win)),
        }
        perm = win[rng.permutation(len(win))]
        controls["shuffled"][te] = {
            "temporal_variance": float(np.mean(np.var(perm, axis=0))),
            "ac1": float(ac1(perm)),
            "variogram": float(variogram_score(perm[None, ...], win)),
        }
        phr = phase_randomize(win, rng)
        controls["phase_randomized"][te] = {
            "temporal_variance": float(np.mean(np.var(phr, axis=0))),
            "ac1": float(ac1(phr)),
            "variogram": float(variogram_score(phr[None, ...], win)),
        }
    (OUT / "raw" / "temporal_controls.json").write_text(json.dumps(controls, indent=2), encoding="utf-8")
    print(json.dumps({"runtime_seconds": time.perf_counter() - t0, "mode_b_models": len(mode_b)}, indent=2))


if __name__ == "__main__":
    main()
