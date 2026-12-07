"""Assemble the V13-A deliverable JSON records from independent evidence."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
AUD = ROOT / ".research" / "neurobranch-v13-audit"
RAW = AUD / "raw"
V13 = ROOT / ".research" / "neurobranch-v13"


def load(name):
    return json.loads((RAW / name).read_text(encoding="utf-8"))


def main():
    cond = load("conditional_reproduction.json")
    e0 = load("e0_reproduction.json")
    var = load("independent_variance_results.json")
    cov = load("predictive_covariance_results.json")
    leak = load("leakage_tests.json")
    score = load("score_reconstruction.json")
    coverage = load("coverage_results.json")
    nonstat = load("nonstationarity_decomposition.json")
    attr = load("attribution_arithmetic.json")
    mut = load("mutation_test_results.json")
    syn = load("synthetic_ground_truth_results.json")
    raw_summary = json.loads((V13 / "raw" / "conditional_summary.json").read_text(encoding="utf-8"))

    repro = {
        "schema": "v13a-independent-reproduction-v1",
        "generated": "2026-12-06",
        "scope": "M4 and M5 conditional rows at H5/H10/H20; E0 and E1; autonomous M4",
        "conditional": {
            mid: {
                "rows_checked": cond["models"][mid]["n_rows_checked"],
                "counts": cond["models"][mid]["counts"],
                "max_abs_difference": cond["models"][mid]["max_abs_difference"],
                "runtime_seconds": cond["models"][mid]["runtime_seconds"],
            }
            for mid in ("M4", "M5")
        },
        "e0": e0,
        "headline_summary_archived": {
            "M4_h5": {
                "marginal": raw_summary["M4"]["horizons"]["5"]["e1_marginal_90"],
                "simultaneous": raw_summary["M4"]["horizons"]["5"]["e1_simultaneous_90"],
                "joint": raw_summary["M4"]["horizons"]["5"]["e2_joint_90"],
            },
            "M4_h20": {
                "marginal": raw_summary["M4"]["horizons"]["20"]["e1_marginal_90"],
                "simultaneous": raw_summary["M4"]["horizons"]["20"]["e1_simultaneous_90"],
                "joint": raw_summary["M4"]["horizons"]["20"]["e2_joint_90"],
            },
        },
        "variance": {
            "aggregates": var["aggregates"],
            "per_recording": [{k: r[k] for k in ("test", "H", "simulated_temporal", "observed_temporal", "ratio", "archived_ratio", "analytic_expected_temporal")} for r in var["rows"]],
        },
        "coverage": coverage["per_recording"],
        "coverage_mc_nominal": coverage["mc_nominal"],
        "pit": coverage["pit"],
        "sharpness": coverage["sharpness"],
        "covariance": cov,
        "leakage": leak,
        "scores": score,
        "conclusion": {
            "G2_core_formulas": "PASS for M4/M5: max abs difference 0.0 on 22,050 E1 rows each and 22,050 E0 rows each.",
            "G3_temporal_variance": "PASS for M4 per-recording replay: max abs difference < 5e-16; aggregation estimand caveat.",
            "G4_covariance_coverage": "PASS for reproducibility of M4/M5 row values; MC nominal coverage confirms implementation.",
            "G5_scores": "CRPS/NLL/MSE exact; energy is biased by 8/64 subsampling and self-pairs; variogram is marginal-only.",
            "G9_headline": "M4/M5 headline values reproduced; interpretation corrections required.",
        },
    }
    (AUD / "INDEPENDENT_V13_REPRODUCTION.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")

    # Metric specification registry.
    metrics = [
        ("MSE", "mean((pred-truth)^2) over all horizon/neuron/origin rows", "conditional mean error", "observation", "elementwise", "mean over rows"),
        ("marginal_coverage_90", "mean over units/horizons of 1{|y-mu| <= z_0.95 sqrt(diag Sigma)}", "marginal central interval calibration", "observation", "per unit", "mean over rows"),
        ("simultaneous_coverage_90", "1{(y-mu)^T Sigma^+ (y-mu) <= chi2_0.90(rank)} with off-support rejection", "simultaneous region calibration", "observation vector", "full vector", "mean over rows"),
        ("joint_trajectory_coverage_90", "same simultaneous test on the full horizon-major vector with block covariance", "trajectory calibration", "trajectory", "full vector", "mean over rows"),
        ("gaussian_nll", "0.5*(m log 2pi + logdet Sigma + d^T Sigma^-1 d); production adds 1e-10 I", "proper score", "observation", "full covariance", "mean over rows"),
        ("crps_marginal", "sd*(z(2Phi(z)-1)+2phi(z)-1/sqrt(pi)), z=(y-mu)/sd", "proper marginal score", "unit", "marginal", "mean over units/horizons"),
        ("sharpness_width_90", "2*z_0.95*mean(sd)", "sharpness", "unit", "marginal", "mean over rows"),
        ("ac1", "mean per-unit Pearson correlation of x_t and x_{t+1}", "temporal dependence", "unit", "lag-1", "mean over units"),
        ("energy_score", "mean||S-y|| - 0.5 mean||S-S'||; self-pairs included in production", "proper joint score (empirical)", "observation vector", "per horizon", "mean over horizons"),
        ("variogram_score", "mean_{i<j}(|y_i-y_j|^0.5 - mean_n |S_{n,i}-S_{n,j}|^0.5)^2", "cross-neuron structure", "neuron pair", "per horizon", "mean over horizons"),
        ("within_trajectory_temporal_variance", "mean_{traj,unit} sum_t (x_t - mean_t)^2/(H-1)", "temporal amplitude", "unit", "time", "mean over trajectories/units"),
        ("old_variance_ratio", "mean_h mean_n var(S_{n,h}) / mean_j var(y_{h,j})", "ensemble-at-horizon vs temporal (historical defect)", "observation", "mixed", "mean over horizons/units"),
        ("stationary_process_variance", "mean diag(C P C^T) with P=A P A^T+Q", "infinite-horizon stationary variance", "unit", "stationary", "mean over units"),
        ("lagged_covariance", "mean_{traj,unit} mean_t (x_t-mean_a)(x_{t+1}-mean_b); split centering", "lag-1 covariance", "unit", "lag", "mean over trajectories/units"),
        ("across_origin_variance", "variance across forecast origins of predicted means or targets", "origin-to-origin variation", "origin", "across origins", "mean over units/horizons"),
        ("across_recording_variance", "variance across the six test recordings of 100-frame means", "recording-level heterogeneity", "recording", "across recordings", "mean over units"),
        ("cluster_bootstrap", "percentile bootstrap of equal-recording means over six test recordings", "recording-level uncertainty", "recording", "cluster", "2.5/97.5 percentiles"),
    ]
    registry = {
        "schema": "v13a-metric-specification-registry-v1",
        "principle": "A metric is registered with its estimand, target, unit, aggregation and uncertainty; a number without these is not comparable.",
        "metrics": [
            {"metric_id": f"MS-{i+1:02d}", "name": n, "definition": d, "estimand": e, "unit": u,
             "axis": a, "aggregation": g,
             "production_locator": "src/neurobranch/v13/reevaluation.py; src/neurobranch/v12/metrics.py; src/neurobranch/metric_integrity/*.py",
             "independent_locator": "src/neurobranch/metric_audit/reference.py",
             "nominal": 0.90 if "coverage" in n else None,
             "known_limitations": ""}
            for i, (n, d, e, u, a, g) in enumerate(metrics)
        ],
        "estimands_that_must_not_be_conflated": [
            "within-trajectory temporal variance",
            "temporal variance of the ensemble mean",
            "ensemble variance at a fixed horizon",
            "pooled member-time variance",
            "across-origin variance",
            "across-recording variance",
            "population/stationary variance",
            "neuron-specific variance",
            "detrended temporal variance",
        ],
    }
    (AUD / "METRIC_SPECIFICATION_REGISTRY.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")

    corrections = {
        "schema": "v13a-corrected-metric-registry-v1",
        "policy": "Additive only; every corrected value names the superseded value and the reason. Frozen V13 is not edited.",
        "corrections": [
            {"id": "COR-001", "metric": "M4 autonomous temporal ratio H20", "superseded": 1.8866035925780171,
             "reported_estimand": "equal-recording mean of per-recording simulated/observed temporal variance ratios",
             "corrected_reporting": {"mean_of_ratios": 1.8866035925780171, "ratio_of_means": 1.62531, "analytic_expected_ratio": 1.591262},
             "reason": "The headline is a mean-of-ratios, not a ratio of aggregated variances; both are legitimate but not interchangeable.",
             "status": "reporting correction; original number reproduced"},
            {"id": "COR-002", "metric": "Nonstationarity test/train ratio", "superseded": 0.2189,
             "reported_estimand": "pooled training covariance (including between-recording means) / test 100-frame within variance",
             "corrected_reporting": {"matched_test_over_train_100frame": 0.6731204668889945, "within_test_over_train_full_segment": 0.6643424107991494, "pooled_test_over_train": 0.6059692597544329, "between_share_train": 0.39072277905728964},
             "reason": "Different estimands; 39% of the training pooled variance is between-recording mean variance.",
             "status": "HIGH correction; F5 downgraded to weak/partial"},
            {"id": "COR-003", "metric": "E0 to E1 marginal coverage attribution", "superseded": {"h5": 0.72, "h20": 0.81},
             "reported_estimand": "fraction of non-coverage recovered",
             "corrected_reporting": {"h5_fraction_noncoverage": 0.71597265382225, "h5_absolute_calibration_error_reduction": 0.6975692481628041, "h20_fraction_noncoverage": 0.8142664872139971, "h20_absolute_calibration_error_reduction": 0.9232480533926588},
             "reason": "72/81 are fractions of 1-E0, not fractions of the 0.10 nominal gap; the text called them 'shortfall below nominal'.",
             "status": "arithmetic clarification"},
            {"id": "COR-004", "metric": "M4 autonomous energy H20", "superseded": 4.048966173749842,
             "reported_estimand": "mean over horizons of 8-member self-pair empirical energy",
             "corrected_reporting": {"energy_64": 3.5657047164921756, "energy_8_unbiased": 3.524849233608163, "energy_8_self_pairs": 4.048966173749842},
             "reason": "8/64 subsampling and self-pairs give a finite-ensemble upward bias; the archived number is reproducible but not comparable to a 64-member unbiased estimator.",
             "status": "scoring correction"},
            {"id": "COR-005", "metric": "Variogram/energy as trajectory metrics", "superseded": "called trajectory scores",
             "corrected_reporting": {"variogram": "cross-neuron, per-horizon; no temporal pairs", "energy": "per-horizon marginal; no cross-horizon joint"},
             "reason": "A common horizon permutation leaves both scores unchanged while AC1 changes; they cannot support a full-trajectory realism claim.",
             "status": "scientific-validity correction"},
            {"id": "COR-006", "metric": "Joint undercoverage claim", "superseded": "joint process is under-covered",
             "corrected_reporting": {"h5_joint": 0.834920634920635, "h5_ci": [0.7000000000000001, 0.9412698412698414], "h20_joint": 0.7619047619047619, "h20_ci": [0.5523809523809524, 0.9412698412698414]},
             "reason": "Point estimates below 0.90, but the six-recording percentile intervals include 0.90; the claim is a point-estimate description, not a statistically established failure.",
             "status": "inference correction"},
        ],
    }
    (AUD / "CORRECTED_METRIC_REGISTRY.json").write_text(json.dumps(corrections, indent=2), encoding="utf-8")

    defects = {
        "schema": "v13a-defect-register-v1",
        "defects": [
            {"id": "D-001", "severity": "HIGH", "level": "scientific validity", "title": "Nonstationarity ratio conflates pooled and within-recording variance", "evidence": ["EV-009", "EV-015"], "impact": "F5 'supported contributor' is overstated; 39% of the training pooled variance is between-recording mean variance.", "required_action": "Report matched 100-frame ratio 0.673 and within ratio 0.664; downgrade F5 to weak/partial.", "status": "open; correction documented"},
            {"id": "D-002", "severity": "HIGH", "level": "computational/statistical validity", "title": "Energy score uses 8 of 64 members and self-pairs", "evidence": ["EV-010", "EV-016"], "impact": "Archived 4.049 vs 3.566 (64 members) and 3.525 (unbiased cross-pairs); model comparisons are biased.", "required_action": "Use all members and cross-pairs, or report the estimator explicitly.", "status": "open; correction documented"},
            {"id": "D-003", "severity": "HIGH", "level": "scientific validity", "title": "Energy/variogram are marginal-only, not trajectory scores", "evidence": ["EV-010", "EV-016", "EV-013"], "impact": "A common horizon permutation leaves both unchanged; they cannot establish temporal or full-trajectory realism.", "required_action": "Relabel; add lagged/joint scores for trajectory claims.", "status": "open; correction documented"},
            {"id": "D-004", "severity": "MEDIUM", "level": "scientific validity", "title": "Temporal headline is an equal-recording mean-of-ratios", "evidence": ["EV-019"], "impact": "H20 1.887 vs ratio-of-means 1.625; H200 2.246 vs 1.885; conclusion survives but magnitude is aggregation-dependent.", "required_action": "Name the estimand and report both.", "status": "open; reporting correction"},
            {"id": "D-005", "severity": "MEDIUM", "level": "mathematical/communication", "title": "72/81 percentages use non-coverage, not nominal shortfall", "evidence": ["EV-009", "EV-015", "EV-018"], "impact": "H5 .9-.778=.122, not .222; absolute calibration-error reductions are 69.8%/92.3%.", "required_action": "Rewrite as fraction of non-coverage recovered.", "status": "open; arithmetic clarified"},
            {"id": "D-006", "severity": "MEDIUM", "level": "statistical validity", "title": "Joint undercoverage claim ignores wide six-cluster intervals", "evidence": ["EV-011", "EV-019"], "impact": "H5 CI [0.700,0.941] and H20 [0.552,0.941] include nominal 0.90.", "required_action": "State point estimate and uncertainty; do not call statistically established.", "status": "open; inference correction"},
            {"id": "D-007", "severity": "MEDIUM", "level": "scientific validity", "title": "Observed variogram control is a self-score of zero", "evidence": ["EV-010"], "impact": "It is not a calibration target and cannot be compared to simulated scores as if 0 were truth.", "required_action": "Use a reference distribution or remove from comparative claims.", "status": "open"},
            {"id": "D-008", "severity": "LOW", "level": "computational validity", "title": "cluster_bootstrap ignores its clusters argument", "evidence": ["EV-005"], "impact": "No current effect because it groups by 'test', but the API invites wrong use.", "required_action": "Remove parameter or enforce it.", "status": "open"},
            {"id": "D-009", "severity": "LOW", "level": "computational validity", "title": "Rank tolerance differs between e1_rank and region rank", "evidence": ["EV-004"], "impact": "Near-singular covariances can report different rank.", "required_action": "Use one tolerance contract.", "status": "open"},
            {"id": "D-010", "severity": "LOW", "level": "computational validity", "title": "maxH filter drops valid short-horizon origins near segment end", "evidence": ["EV-002"], "impact": "Primary grid avoids it; generic use loses data.", "required_action": "Filter per H.", "status": "open"},
            {"id": "D-011", "severity": "MEDIUM", "level": "reproducibility", "title": "Archive lacks prediction/covariance arrays; local/control parameters missing", "evidence": ["EV-003", "EV-006"], "impact": "Only M4-M11 parameter arrays exist; M1/M2/M3/M0/M12 require refit; exact replay of local/control claims is not possible from archive alone.", "required_action": "Save arrays and parameter dumps for every model.", "status": "open"},
            {"id": "D-012", "severity": "LOW", "level": "mathematical validity", "title": "Lagged covariance uses split centering", "evidence": ["EV-004"], "impact": "Not the classical autocovariance; difference O(1/T), small here.", "required_action": "Name the convention; add common-centering sensitivity.", "status": "open"},
            {"id": "D-013", "severity": "LOW", "level": "mathematical validity", "title": "CRPS/NLL variance floors make zero-variance scores finite", "evidence": ["EV-004"], "impact": "Undefined/degenerate cases get artificial finite scores.", "required_action": "Return undefined for zero variance.", "status": "open"},
            {"id": "D-014", "severity": "LOW", "level": "computational validity", "title": "E0 pseudoinverse/chi-square uses full dimension for possibly singular Q", "evidence": ["EV-004"], "impact": "Forensic E0 only; not used for corrected metrics.", "required_action": "Document rank or use support-aware region.", "status": "open"},
            {"id": "D-015", "severity": "MEDIUM", "level": "scientific validity", "title": "Marginal coverage hides PIT miscalibration and over-wide intervals", "evidence": ["EV-011"], "impact": "PIT mean .474, KS .501; width/q90 2.44 at H5; 'marginal calibration' is incomplete.", "required_action": "Report PIT and sharpness; do not equate coverage with calibration.", "status": "open"},
        ],
    }
    (AUD / "DEFECT_REGISTER.json").write_text(json.dumps(defects, indent=2), encoding="utf-8")

    claims = {
        "schema": "v13a-scientific-claim-audit-v1",
        "claims": [
            {"id": "C-01", "claim": "The E0 evaluator defect caused a large part of the historical marginal/simultaneous undercoverage.", "status": "supported", "certainty": "high for arithmetic", "evidence_ids": ["EV-001", "EV-004", "EV-018", "EV-019"], "independent_sources": 3, "correction": "72/81 are noncoverage fractions; absolute calibration-error reductions 69.8%/92.3%.", "falsification_test": "Recompute E0/E1 on identical means; if E1 remains at E0, reject."},
            {"id": "C-02", "claim": "M4/M5 marginal 90% coverage is near nominal (0.924-0.938).", "status": "supported", "certainty": "moderate (six clusters)", "evidence_ids": ["EV-011", "EV-019"], "independent_sources": 2, "correction": "Point estimates overcover; PIT is not uniform; intervals are wide.", "falsification_test": "New untouched recordings; nominal coverage with sharp intervals."},
            {"id": "C-03", "claim": "Joint trajectory coverage is below nominal, especially H20.", "status": "partially_supported", "certainty": "low/moderate", "evidence_ids": ["EV-011", "EV-019"], "independent_sources": 2, "correction": "Point estimates .835/.762; six-cluster CIs [.700,.941]/[.552,.941] include .90.", "falsification_test": "Independent recordings with corrected joint region; test whether CI excludes .90."},
            {"id": "C-04", "claim": "Matched autonomous temporal variance is about 2x observed at H20-H200.", "status": "supported_with_correction", "certainty": "moderate", "evidence_ids": ["EV-019"], "independent_sources": 2, "correction": "Headline is mean-of-ratios; ratio-of-means 1.625/1.849/2.119/1.885; analytic 1.591/1.853/2.124/1.934.", "falsification_test": "Matched variance on untouched recordings; ratio-of-means <=1.5."},
            {"id": "C-05", "claim": "Nonstationarity (training variance 4.22 vs test .925) is a supported contributor to overdispersion.", "status": "unsupported_as_stated", "certainty": "high that the stated ratio is cross-estimand; low that F5 is a strong contributor", "evidence_ids": ["EV-009", "EV-015"], "independent_sources": 2, "correction": "Matched 100-frame ratio 0.673; 39% of train pooled variance is between-recording; downgrade F5 to weak/partial.", "falsification_test": "Fit noise scale on disjoint calibration recordings; test residual overdispersion."},
            {"id": "C-06", "claim": "Cross-recording heterogeneity is large (M4 H5 joint .524-.981).", "status": "supported_descriptive", "certainty": "high descriptive / low population", "evidence_ids": ["EV-011", "EV-019"], "independent_sources": 2, "correction": "Six recordings only; range is not a population interval.", "falsification_test": "More recordings; variance components."},
            {"id": "C-07", "claim": "M3 is competitive/best at H5 by NLL/CRPS.", "status": "unverified", "certainty": "low", "evidence_ids": ["EV-003"], "independent_sources": 1, "correction": "M1-M3 parameters are not archived; values were read, not independently replayed.", "falsification_test": "Archive M3 parameters/predictions and replay."},
            {"id": "C-08", "claim": "M9/M10 simultaneous coverage is .35-.50.", "status": "unverified", "certainty": "low", "evidence_ids": ["EV-003"], "independent_sources": 1, "correction": "Read from archive; not independently replayed.", "falsification_test": "Replay M9/M10 with saved states."},
            {"id": "C-09", "claim": "P0 scaling changes H5 marginal only .903-.915.", "status": "unverified", "certainty": "low", "evidence_ids": ["EV-003"], "independent_sources": 1, "correction": "Read from initialization_sensitivity.json; not independently replayed.", "falsification_test": "Replay P0 scales with saved filter states."},
            {"id": "C-10", "claim": "Energy/variogram show trajectory realism.", "status": "unsupported_as_stated", "certainty": "high", "evidence_ids": ["EV-010", "EV-016", "EV-013"], "independent_sources": 2, "correction": "Marginal-only; horizon permutation leaves both unchanged; energy 8-member self-pair bias.", "falsification_test": "Lag/joint score that distinguishes temporal permutations."},
            {"id": "C-11", "claim": "M4/M5 AC1 error is 0.09-0.14.", "status": "supported", "certainty": "moderate", "evidence_ids": ["EV-019"], "independent_sources": 2, "correction": "Independent M4 means .088-.138; H20 observed .512 vs simulated .641.", "falsification_test": "Untouched recordings."},
            {"id": "C-12", "claim": "Stationary M4 observation variance is 4.30.", "status": "supported_math_limited", "certainty": "high math / low relevance", "evidence_ids": ["EV-017"], "independent_sources": 2, "correction": "Infinite-horizon stationary law; rho .9919; not a finite H20-H200 calibration.", "falsification_test": "Finite-horizon analytic variance vs 4.30."},
            {"id": "C-13", "claim": "The old variance ratio was 3.78.", "status": "context_only", "certainty": "high for historical S0", "evidence_ids": ["EV-018"], "independent_sources": 1, "correction": "3.78 is historical V12 S0; V13 M4 old ratio is 3.99 at H20. Do not conflate.", "falsification_test": "Reproduce V12 S0 separately."},
            {"id": "C-14", "claim": "M4 H20 joint CI is [0.552,0.941].", "status": "supported", "certainty": "high arithmetic", "evidence_ids": ["EV-019"], "independent_sources": 2, "correction": "Exact percentile bootstrap of six recording means.", "falsification_test": "Recompute with independent bootstrap code."},
            {"id": "C-15", "claim": "No animal-level or confirmatory claim is made.", "status": "supported_limitation", "certainty": "high", "evidence_ids": ["EV-006", "EV-009"], "independent_sources": 1, "correction": "Six reused test recordings; no independent cohort.", "falsification_test": "Untouched animal/recording cohort."},
        ],
    }
    (AUD / "SCIENTIFIC_CLAIM_AUDIT.json").write_text(json.dumps(claims, indent=2), encoding="utf-8")

    property_results = {
        "schema": "v13a-property-test-results-v1",
        "command": "python -m pytest tests/test_metric_audit_reference.py -q",
        "result": "13 passed",
        "tests": [
            "covariance matches Monte Carlo",
            "analytic expected temporal variance matches Monte Carlo",
            "absolute-coordinate region with nonzero mean",
            "singular support off-support fails",
            "trajectory cholesky matches support region",
            "known scores (NLL/CRPS/energy/variogram)",
            "temporal variance explicit and analytic",
            "translation and scale properties",
            "neuron permutation invariance",
            "ensemble permutation invariance",
            "lagged covariance centering difference",
            "AC1 constant signal is NaN",
            "NLL ridge is small perturbation",
        ],
        "note": "These are property tests of the independent reference path, not tests of biological validity.",
    }
    (AUD / "PROPERTY_TEST_RESULTS.json").write_text(json.dumps(property_results, indent=2), encoding="utf-8")

    # Copy exact raw evidence with deliverable names.
    for src, dst in [
        ("mutation_test_results.json", "MUTATION_TEST_RESULTS.json"),
        ("synthetic_ground_truth_results.json", "SYNTHETIC_GROUND_TRUTH_RESULTS.json"),
        ("independent_variance_results.json", "INDEPENDENT_VARIANCE_RESULTS.json"),
    ]:
        shutil.copyfile(RAW / src, AUD / dst)

    print(json.dumps({"repro": str(AUD / "INDEPENDENT_V13_REPRODUCTION.json"),
                      "claim_status": {c["id"]: c["status"] for c in claims["claims"]},
                      "defects": len(defects["defects"]),
                      "mutation": mut["detected"], "synthetic": syn["n_pass"]}, indent=2))


if __name__ == "__main__":
    main()
