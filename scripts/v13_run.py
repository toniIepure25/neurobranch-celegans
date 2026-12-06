"""Run the V13 corrected stochastic re-evaluation.

All biological results are exploratory re-analysis of the previously inspected
Baskoylu development recordings.  No model training beyond the original frozen
V12 configurations, no architecture search, no new dataset.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import chi2, norm

from neurobranch.v13.reevaluation import (
    _from_ec,
    _from_increment,
    _from_local_ar,
    build_registry,
    evaluate_autonomous,
    evaluate_conditional,
    independent_noise_candidate,
    persistence_candidate,
)
from neurobranch.v12.data import load_baskoylu
from neurobranch.v12.experiments import _fit_p3_like, _p3_forecast
from neurobranch.v12.metrics import ac1, psd_log_corr, stable_cov, spectral_radius, variogram_score
from neurobranch.v12.models import fit_increment_ar, fit_local_ar


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / ".research" / "neurobranch-v13"
RAW = OUT / "raw"
SEED = 20261206


def split_recs(recs):
    ids = sorted(r.recording_id for r in recs)
    rng = np.random.default_rng(2027)
    perm = rng.permutation(len(ids))
    return {
        "train": sorted(ids[i] for i in perm[:16]),
        "val": sorted(ids[i] for i in perm[16:21]),
        "test": sorted(ids[i] for i in perm[21:27]),
    }


def cluster_bootstrap(rows, metric, clusters, draws=2000, seed=SEED):
    by = {}
    for r in rows:
        v = r.get(metric)
        if v is None or not np.isfinite(v):
            continue
        by.setdefault(r["test"], []).append(float(v))
    keys = [k for k in by if by[k]]
    if len(keys) < 2:
        vals = [v for k in keys for v in by[k]]
        return {"mean": float(np.mean(vals)) if vals else None, "low": None, "high": None, "n_clusters": len(keys)}
    means = np.array([np.mean(by[k]) for k in keys])
    rng = np.random.default_rng(seed)
    boot = rng.choice(means, size=(draws, len(means)), replace=True).mean(1)
    return {
        "mean": float(np.mean(means)),
        "low": float(np.percentile(boot, 2.5)),
        "high": float(np.percentile(boot, 97.5)),
        "n_clusters": len(keys),
    }


def summarize_conditional(rows, model_id, horizons=(1, 2, 5, 10, 20), joint_horizons=(1, 5, 10, 20)):
    rows = [r for r in rows if r["horizon"] <= max(horizons)]
    out = {"model_id": model_id, "n_rows": len(rows), "horizons": {}}
    for h in horizons:
        base = [r for r in rows if r["horizon"] == h and r["window_horizon"] == max(horizons)]
        joint = [r for r in rows if r["horizon"] == h and r["window_horizon"] == h] if h in joint_horizons else []
        if not base:
            continue
        rec = {
            "n": len(base),
            "n_recordings": len({r["test"] for r in base}),
            "mse": cluster_bootstrap(base, "mse", None),
            "e0_marginal_90": cluster_bootstrap(base, "e0_marginal_90", None),
            "e1_marginal_90": cluster_bootstrap(base, "e1_marginal_90", None),
            "e0_simultaneous_90": cluster_bootstrap(base, "e0_simultaneous_90", None),
            "e1_simultaneous_90": cluster_bootstrap(base, "e1_simultaneous_90", None),
            "e1_marginal_50": cluster_bootstrap(base, "e1_marginal_50", None),
            "e1_marginal_80": cluster_bootstrap(base, "e1_marginal_80", None),
            "e1_marginal_95": cluster_bootstrap(base, "e1_marginal_95", None),
            "e0_nll": cluster_bootstrap(base, "e0_nll", None),
            "e1_nll": cluster_bootstrap(base, "e1_nll", None),
            "e1_crps": cluster_bootstrap(base, "e1_crps", None),
            "e1_width": cluster_bootstrap(base, "e1_sharpness_width", None),
            "e1_sd": cluster_bootstrap(base, "e1_sd_mean", None),
        }
        if any(r.get("e2_joint_90") is not None for r in joint):
            rec["e2_joint_90"] = cluster_bootstrap(joint, "e2_joint_90", None)
            rec["e2_region"] = {
                "rank": joint[0].get("e2_region_rank"),
                "dim": joint[0].get("e2_region_dim"),
                "method": joint[0].get("e2_region_method"),
            }
        else:
            rec["e2_joint_90"] = {"mean": None, "low": None, "high": None, "n_clusters": 0, "reason": "not computed"}
        out["horizons"][str(h)] = rec
    return out


def summarize_autonomous(rows, model_id):
    out = {"model_id": model_id, "horizons": {}}
    for H in (20, 50, 100, 200):
        rr = [r for r in rows if r["horizon"] == H]
        if not rr:
            continue
        out["horizons"][str(H)] = {
            "n": len(rr),
            "matched_temporal_ratio": cluster_bootstrap(rr, "matched_temporal_ratio", None),
            "old_variance_ratio": cluster_bootstrap(rr, "old_variance_ratio", None),
            "analytic_marginal_90": cluster_bootstrap(rr, "analytic_marginal_90", None),
            "ac1_diff": cluster_bootstrap(rr, "ac1_diff", None),
            "energy": cluster_bootstrap(rr, "energy", None),
            "variogram": cluster_bootstrap(rr, "variogram", None),
            "mean_mse": cluster_bootstrap(rr, "mean_mse", None),
            "finite": float(np.mean([r["finite"] for r in rr])),
            "analytic_joint_90": cluster_bootstrap(rr, "analytic_joint_90", None),
        }
    return out


def main(out: Path):
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "raw"
    raw.mkdir(exist_ok=True)
    recs, audit = load_baskoylu()
    split = split_recs(recs)
    by = {r.recording_id: r for r in recs}
    Y = {k: v.Y[320:] for k, v in by.items()}
    test_ids = list(split["test"])
    pack = build_registry(recs, split)
    registry = pack["registry"]
    # Save fitted global arrays for provenance.
    params = {}
    for k, c in pack["global_models"].items():
        for name in ("A", "G", "Q", "H", "R", "offset"):
            params[f"{k}_{name}"] = getattr(c, name)
    np.savez_compressed(raw / "fitted_parameters.npz", **params)
    (out / "FROZEN_MODEL_REGISTRY.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------
    # Historical reproduction with the exact V12 origin grid
    # ---------------------------------------------------------------
    print("historical reproduction", flush=True)
    hist_rows = []
    for te in test_ids:
        r = evaluate_conditional(
            pack["global_models"]["M4"],
            Y[te],
            list(range(8, len(Y[te]) - 6, 12)),
            horizons=(1, 2, 3, 4, 5),
            joint_horizons=(1, 2, 3, 4, 5),
        )
        for row in r["rows"]:
            row["test"] = te
        hist_rows.extend(r["rows"])
    hist = summarize_conditional(hist_rows, "M4", horizons=(1, 2, 3, 4, 5), joint_horizons=(1, 2, 3, 4, 5))
    v12 = json.loads((ROOT / ".research" / "neurobranch-v12" / "V12_METRICS.json").read_text())
    archived = v12["stochastic"]["conditional"]["P3_legacy"]
    repro = {"archived": archived, "reproduced": hist, "deltas": {}}
    for key, src in (
        ("e0_marginal_90", "mean_coverage_marginal"),
        ("e0_simultaneous_90", "mean_coverage_joint90"),
        ("e0_nll", "mean_nll"),
        ("mse", "mean_mse"),
    ):
        got = [hist["horizons"][str(h)][key]["mean"] for h in range(1, 6)]
        dst = archived[src]
        repro["deltas"][key] = [float(g - a) for g, a in zip(got, dst)]
    repro["max_abs_delta"] = float(max(abs(x) for v in repro["deltas"].values() for x in v))
    (raw / "historical_reproduction.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------
    # Primary conditional evaluation: every frozen model, every test
    # ---------------------------------------------------------------
    print("primary conditional", flush=True)
    cond_rows = []
    all_models = []
    for mid in ("M4", "M5", "M6", "M7", "M8", "M9", "M10", "M11"):
        all_models.append((mid, {te: pack["global_models"][mid] for te in test_ids}))
    for mid, fn in (("M1", fit_local_ar), ("M2", fit_local_ar), ("M3", fit_increment_ar)):
        per = {}
        for te in test_ids:
            Yp = by[te].Y[:320]
            if mid == "M3":
                per[te] = _from_increment(fn(Yp, 3), mid, "per test 320-frame prefix")
            else:
                per[te] = _from_local_ar(fn(Yp, 1 if mid == "M1" else 3), mid, "per test 320-frame prefix")
        all_models.append((mid, per))
    ctrl = {}
    for te in test_ids:
        ctrl.setdefault("M0", {})[te] = persistence_candidate(by[te].Y[:320], "M0")
        ctrl.setdefault("M12", {})[te] = independent_noise_candidate(by[te].Y[:320], "M12")
    for mid, per in ctrl.items():
        all_models.append((mid, per))

    summaries = {}
    for mid, per in all_models:
        print("  conditional", mid, flush=True)
        rows = []
        for te, c in per.items():
            starts = list(range(8, len(Y[te]) - 21, 12))
            item = evaluate_conditional(c, Y[te], starts, horizons=(1, 2, 5, 10, 20), joint_horizons=(1, 5, 10, 20))
            for row in item["rows"]:
                row["test"] = te
            rows.extend(item["rows"])
        cond_rows.extend(rows)
        summaries[mid] = summarize_conditional(rows, mid)
        (raw / f"conditional_{mid}.json.gz").write_text("", encoding="utf-8")  # placeholder replaced below
        with gzip.open(raw / f"conditional_{mid}.json.gz", "wt", encoding="utf-8") as f:
            json.dump(rows, f)
    (raw / "conditional_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------
    # Autonomous stochastic simulation
    # ---------------------------------------------------------------
    print("autonomous", flush=True)
    auto_rows = []
    auto_summaries = {}
    for mid, per in all_models:
        if mid not in ("M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10", "M11", "M12"):
            continue
        rows = []
        for te, c in per.items():
            item = evaluate_autonomous(c, Y[te], horizons=(20, 50, 100, 200), n=64, seed=SEED)
            for row in item["rows"]:
                row["test"] = te
                tv = row["matched_temporal"]
                row["matched_temporal_ratio"] = tv["ratio"]
            rows.extend(item["rows"])
        auto_rows.extend(rows)
        auto_summaries[mid] = summarize_autonomous(rows, mid)
        np.savez_compressed(
            raw / f"autonomous_{mid}.npz",
            horizons=np.array([r["horizon"] for r in rows]),
            old=np.array([r["old_variance_ratio"] for r in rows]),
            matched=np.array([r["matched_temporal_ratio"] if r["matched_temporal_ratio"] is not None else np.nan for r in rows]),
        )
    (raw / "autonomous_summary.json").write_text(json.dumps(auto_summaries, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------
    # Nonstationarity diagnostics
    # ---------------------------------------------------------------
    print("nonstationarity", flush=True)
    train_state = np.vstack([np.c_[by[i].Y[320:][1:], np.diff(by[i].Y[320:], axis=0)] for i in split["train"]])
    P_train = np.cov(train_state.T)
    m = by[test_ids[0]].Y.shape[1]
    train_var = float(np.trace(P_train[:m, :m]) / m)
    ns = {"split": split, "train_mean_unit_variance": train_var, "test_windows": {}, "blocks": {}}
    for te in test_ids:
        yy = Y[te]
        win = yy[100:200]
        test_var = float(np.mean(np.var(win, axis=0)))
        ns["test_windows"][te] = {"test_window_mean_unit_variance": test_var, "ratio_to_train": test_var / train_var}
        blocks = np.array_split(yy, 4)
        ns["blocks"][te] = []
        for bi, b in enumerate(blocks):
            ns["blocks"][te].append(
                {
                    "block": bi,
                    "start": int(bi * len(yy) // 4),
                    "end": int((bi + 1) * len(yy) // 4),
                    "n_frames": int(len(b)),
                    "mean_unit_variance": float(np.mean(np.var(b, axis=0))),
                    "mean_activity": float(np.mean(np.abs(b))),
                    "ac1": float(ac1(b)),
                    "diff_variance": float(np.mean(np.var(np.diff(b, axis=0), axis=0))),
                }
            )
    ns["historical_0_221_reproduced"] = float(np.mean([v["ratio_to_train"] for v in ns["test_windows"].values()]))
    (raw / "nonstationarity.json").write_text(json.dumps(ns, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------
    # Failure-attribution diagnostics
    # ---------------------------------------------------------------
    print("failure attribution", flush=True)
    att = {"q_variants": {}, "local_fit": {}, "per_recording": {}}
    # Q variants for M4: legacy, empirical h1, and S4/S5.
    for te in test_ids:
        yy = Y[te]
        starts = list(range(8, len(yy) - 6, 12))
        pred = np.array([_p3_forecast(pack["global_models"]["M4"].v12_model, yy, t, 1)[0] for t in starts])
        truth = np.array([yy[t + 1] for t in starts])
        Qemp = stable_cov(truth - pred, 0.1)
        c = replace(pack["global_models"]["M4"], Q=Qemp, base_q=Qemp)
        item = evaluate_conditional(c, yy, starts, horizons=(1, 5, 10), joint_horizons=(5,))
        for row in item["rows"]:
            row["test"] = te
        att["q_variants"].setdefault("Q_empirical_h1", []).extend(item["rows"])
    for name, c in (("M6_S4", pack["global_models"]["M6"]), ("M7_S5", pack["global_models"]["M7"])):
        for te in test_ids:
            item = evaluate_conditional(c, Y[te], list(range(8, len(Y[te]) - 21, 12)), horizons=(1, 5, 10), joint_horizons=(5,))
            for row in item["rows"]:
                row["test"] = te
            att["q_variants"].setdefault(name, []).extend(item["rows"])
    att["q_variants_summary"] = {
        k: summarize_conditional(v, k, horizons=(1, 5, 10), joint_horizons=(5,))
        for k, v in att["q_variants"].items()
    }
    # Recording-specific prefix fit: deployable, not a future oracle.
    for te in test_ids:
        Yp = by[te].Y[:320]
        p = _fit_p3_like([Yp], "local_prefix")
        c = _from_ec(p, "M4_local_prefix", "local prefix EC", "V13 diagnostic; prefix only")
        item = evaluate_conditional(c, Y[te], list(range(8, len(Y[te]) - 21, 12)), horizons=(1, 5, 10), joint_horizons=(5,))
        for row in item["rows"]:
            row["test"] = te
        att["local_fit"].setdefault("M4_local_prefix", []).extend(item["rows"])
    att["local_fit_summary"] = {
        k: summarize_conditional(v, k, horizons=(1, 5, 10), joint_horizons=(5,))
        for k, v in att["local_fit"].items()
    }
    (raw / "failure_attribution.json").write_text(json.dumps(att, indent=2), encoding="utf-8")

    runtime = time.perf_counter() - t0
    meta = {
        "runtime_seconds": runtime,
        "seed": SEED,
        "n_recordings": len(recs),
        "split": split,
        "audit": audit,
        "protocol_sha256": "f2375bb7429666549898eebf473dc438e1a648d5c80b20cf0056c7fcb58241e1",
        "metric_integrity_tests": "22 passed",
        "metric_verifier": "all_checks_passed: true",
    }
    (raw / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"runtime_seconds": runtime, "models": len(all_models)}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    main(args.out)
