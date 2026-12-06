"""Build V15 performance matrix, reproducibility registry and evidence ledger."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
ARC = ROOT / ".research" / "neurobranch-v15"
RAW = ARC / "raw"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    det = json.loads((RAW / "v15_deterministic_results.json").read_text(encoding="utf-8"))
    cv = json.loads((RAW / "stage_abc_cv.json").read_text(encoding="utf-8"))["candidates"]
    pop = json.loads((RAW / "v15_population_results.json").read_text(encoding="utf-8"))
    prob = json.loads((RAW / "v15_probabilistic_results.json").read_text(encoding="utf-8"))
    frozen = json.loads((ARC / "V15_FROZEN_CONFIG.json").read_text(encoding="utf-8"))
    e1 = det["candidates"]["A4_frozen_nlinear"]["panel"]["mse"]
    cv_alias = {"A2_recursive": "A2_recursive", "A3_per_neuron": "A3_per_neuron_direct",
                "A5_shared_C48": "A5_shared_direct", "T1_C48": "T1_raw_C48",
                "T1_C96": "T1_raw_C96", "T1_C192": "T1_raw_C192",
                "T2_C192": "T2_multiscale_C192", "T3_C192": "T3_trend_C192",
                "L0_C96": "L0_at_T2_multiscale_C192", "L1_C96": "L1_at_T2_multiscale_C192",
                "L2_C96": "L2_at_T2_multiscale_C192"}
    rows = {}
    for k, v in det["candidates"].items():
        key = cv_alias.get(k)
        rows[k] = {"stage": "A/B/C", "context": det["frozen_config"]["selected_config"]["context"] if k == "L1_C96" else None,
                   "params": v["params"], "cv_mse": cv[key]["cv_mse"] if key and key in cv else None,
                   "test_mse": v["panel"]["mse"], "prediction_score": v["panel"]["prediction_score"],
                   "relative_vs_A4_common": (v["panel"]["mse"] - e1) / e1,
                   "per_recording_mse": {r: x["mse"] for r, x in v["per_recording"].items()},
                   "status": "selected_provisional" if k == "L1_C96" else
                             ("validated_baseline" if k == "A4_frozen_nlinear" else "comparator_or_exploratory")}
    matrix = {"schema": "v15-model-performance-matrix-v1",
              "dataset": "baskoylu-flavell-2026", "split_seed": 2027,
              "test_recordings": sorted(det["candidates"]["L1_C96"]["per_recording"]),
              "metric_contract": "v14-eval-1", "common_origin_min": 192, "stride": 16,
              "primary_horizon": 16, "reference": "A4_frozen_nlinear common-origin",
              "deterministic": rows,
              "secondary_horizons": {k: {"n_windows": v["n_windows"], "mse": v["panel"]["mse"],
                                          "prediction_score": v["panel"]["prediction_score"]}
                                     for k, v in det["secondary_horizons"].items()},
              "population": {k: {"mse": v["panel"]["mse"], "prediction_score": v["panel"]["prediction_score"]}
                             for k, v in pop["results"].items()},
              "probabilistic_H5": {k: {x: v[x] for x in ("energy_fair_64", "marginal_crps", "nll_joint",
                                                          "joint_90", "marginal_90", "variogram_temporal")}
                                    for k, v in prob["results"].items()},
              "selected_config": frozen,
              "notes": ["T2 and A2 are post-selection exploratory test observations.",
                        "CV is LORO within the 16 training recordings; test not used for selection.",
                        "No SOTA or independent-animal claim."]}
    (ARC / "MODEL_PERFORMANCE_MATRIX.json").write_text(json.dumps(matrix, indent=2), encoding="utf-8")

    artifacts = {}
    for p in sorted(RAW.iterdir()):
        if p.is_file():
            artifacts[f"raw/{p.name}"] = {"sha256": sha(p), "bytes": p.stat().st_size}
    for p in (ARC / "V15_RESEARCH_PROTOCOL.md", ARC / "V15_FROZEN_CONFIG.json"):
        artifacts[p.name] = {"sha256": sha(p), "bytes": p.stat().st_size}
    registry = {"schema": "v15-model-reproducibility-registry-v1",
                "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "branch": "research/multiscale-probabilistic-neural-dynamics",
                "base_code_commit": "9842fa8", "base_archive_commit": "52a86c5",
                "v15_code_commit": "pending local commit; use post-commit HANDOFF_CURRENT.md",
                "dataset": {"name": "baskoylu-flavell-2026", "aggregate_sha256": "59e33754e9feaac9f7932fb36de46a329e858268b679fd2e8bad3eb760fb6726",
                            "split_seed": 2027, "n_train": 16, "n_val": 5, "n_test": 6},
                "environment": {"python": "3.11+", "gpu": "none", "compute_budget_cpu_hours": 4},
                "commands": {
                    "diagnostics": "python scripts/v15_targeted_diagnostics.py",
                    "selection": "python scripts/v15_stage_abc.py",
                    "sharing_C96": "python scripts/v15_stage_c_context.py",
                    "deterministic": "python scripts/v15_final_deterministic.py",
                    "population": "python scripts/v15_population.py",
                    "probabilistic": "python scripts/v15_probabilistic.py",
                    "export_replay": "python scripts/v15_export_params.py",
                    "adapter_tests": "python -m pytest -q tests/test_v14_adapters.py tests/test_v15_adapters.py",
                    "metric_verifier": "python scripts/verify_metric_integrity.py --out ../.research/neurobranch-v15/raw/metric_integrity.json"},
                "artifacts": artifacts,
                "replay": json.loads((RAW / "v15_param_replay.json").read_text(encoding="utf-8")),
                "known_environment_failures": ["Full pytest suite has 4 Kato-data-missing failures and 2 skips; not caused by V15. Focused V14/V15 suite: 15 passed."],
                "test_embargo": "V15_FROZEN_CONFIG.json written before test scoring; selection scripts do not load test windows."}
    (ARC / "MODEL_REPRODUCIBILITY_REGISTRY.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")

    ledger = []
    def add(eid, claim, evidence, locator, role="result", certainty="exploratory", falsification="independent recordings"):
        ledger.append({"evidence_id": eid, "claim": claim, "supporting_artifacts": evidence,
                       "locator": locator, "report_role": role, "certainty": certainty,
                       "falsification_test": falsification})
    add("V15-E01", "V14 E1 full-origin replay reproduces 0.9384", ["raw/v15_deterministic_results.json"],
        "v14_full_origin_replay.mse=0.9383527757", certainty="verified_local")
    add("V15-E02", "C96 shared direct improves common-origin E1 by 1.93%", ["raw/v15_deterministic_results.json"],
        "inference.relative_reduction_vs_A4_common=0.019329", certainty="exploratory")
    add("V15-E03", "The 3% materiality target is not met", ["raw/v15_deterministic_results.json", "V15_FROZEN_CONFIG.json"],
        "selected MSE 0.932029 vs 0.950399", certainty="verified_local")
    add("V15-E04", "Shared L1 beats per-neuron L0 in CV by 3.19%", ["raw/stage_c_context.json"],
        "L0 1.264136 vs L1 1.223771", certainty="exploratory")
    add("V15-E05", "T2 multiscale is exploratory, not selected", ["raw/stage_abc_cv.json", "raw/v15_deterministic_results.json"],
        "T2 CV 1.211387; test 0.918472", certainty="exploratory")
    add("V15-E06", "Population low-rank residual misses 2% gate", ["raw/v15_population_results.json"],
        "R2 relative -0.004304", certainty="exploratory")
    add("V15-E07", "U2 improves joint calibration but not Energy", ["raw/v15_probabilistic_results.json"],
        "U2 Energy 5.4930 joint 0.9142; E1 W2 Energy 5.4734", certainty="exploratory")
    add("V15-E08", "U3 low-rank joint law fails coverage", ["raw/v15_probabilistic_results.json"],
        "joint_90=0.0466", certainty="verified_local")
    add("V15-E09", "Stage G autonomous dynamics not established", ["RECURSIVE_DYNAMICS_RESULTS.md"],
        "Stage G deferred; no trajectories", role="background", certainty="verified_scope", falsification="coherent generative validation")
    add("V15-E10", "V15 selected coefficients replay exactly", ["raw/v15_param_replay.json", "raw/v15_fitted_models.npz"],
        "max_abs_difference=0.0", certainty="verified_local")
    with (ARC / "EVIDENCE_LEDGER.jsonl").open("w", encoding="utf-8") as f:
        for row in ledger:
            f.write(json.dumps(row) + "\n")
    print(json.dumps({"matrix_rows": len(rows), "artifacts": len(artifacts),
                      "ledger": len(ledger)}, indent=2))


if __name__ == "__main__":
    main()
