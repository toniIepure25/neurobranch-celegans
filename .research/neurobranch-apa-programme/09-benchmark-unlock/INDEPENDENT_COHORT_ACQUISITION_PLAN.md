# Untouched cohort acquisition

The leading **confirmation target** is a new Copper-compatible freely moving NeuroPAL cohort supplied independently by a data owner, with no asset ancestry shared with the 27 development recordings. No existing public cohort currently meets all criteria. The leading **public transfer candidate** is DANDI 000981 v0.260910.1747, with 47 records/subject identifiers and CC-BY-4.0. Its microfluidic cue protocol, different indicator and approximately 2.67 Hz imaging make it cross-assay evidence. It requires its own prespecified transfer protocol and any input harmonization must precede evaluation. This dataset was previously investigated as metadata, so test each proposed asset for prior exposure before treating it as unseen. [DANDI 000981](https://dandiarchive.org/dandiset/000981) · [Study methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC12139928/)

| Candidate | Eligibility decision |
|---|---|
| New same-acquisition cohort | Preferred. Awaits owner-verified roster and evidence of adequate unexposed eligible animals. |
| Existing Copper and Kramer Dryad records | Exposed. Copper underlies prior experiments and Kramer already appears in local development phases. |
| DANDI 000981 | Cross-assay contingency, with primary homology and prior-use reconciliation still needed. |
| DANDI 000692 | Available for metadata-only assay feasibility. Nine subject identifiers cannot meet the current planned confirmation precision. Different imaging restriction and acquisition conditions. |
| DANDI 000776 Atanas | 38 cached recordings previously analyzed. Remaining identifiers may support a future transfer subset only after trace-level exposure, author mapping and preprocessing are resolved. |
| Dunn DANDI 001623 | Ninety-five recording identifiers, zero verified independent animal linkages in the earlier audit. Two samples already accessed. Reliable time/plane linkage and raw trace provenance remain gating. |

[Prior eligibility inventory](../05-transfer/INDEPENDENT_VALIDATION_READINESS.md) · [Archive-wide prior exposure](../../neurobranch-parallel-data-recovery/PRIOR_EXPOSURE_AUDIT.md) · [Dunn trace and animal audit](../../neurobranch-dunn2025-acquisition/V12_READINESS_DECISION.md)

**Owner request.** Provide a metadata-only CSV with one row per asset, including `study, release, asset_uri, sha256, animal_id, session_id, acquisition_date, strain, sex, preparation, indicator, sample_rate_hz, n_frames, n_valid_contiguous_frames, class_manifest, trace_field, preprocessing_provenance, invalidity_mask, primary_use_eligibility, prior_exposure, pretraining_overlap, license`. Include the definitions of timestamps, averaging/bleed correction, assignment of NeuroPAL classes and opt-out or data-use restrictions. Keep a separate key linking any previously released aliases. Deliver a single approved development schema fixture from a nonconfirmatory animal and keep the confirmatory targets inaccessible until the roster and protocol pass review.

The metadata acceptance review will verify one-animal linkage, sufficient comparable contiguous traces and common masks. If fewer eligible records than the precision scenario are available, report a cross-assay or feasibility study under a new protocol rather than altering the primary freeze. The minimum same-assay planning target is 35 analyzable independent animals under the stated 1.5× pilot SD assumption. [Power and precision](POWER_AND_PRECISION_ANALYSIS.md)
