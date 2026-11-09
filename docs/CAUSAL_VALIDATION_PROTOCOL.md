# Proposed causal-validation protocol (not executed)

**Status:** design proposal, 2026-11-09. No animals were perturbed in the H100
program. This document specifies what would be required to turn the current
predictive/observational work into a causal test.

## Objective

Test whether optogenetic perturbation of a pre-specified set of *C. elegans*
neurons causes the downstream neural and behavioural effects predicted by a
frozen model, and whether those effects are specific to the targeted cells.

The experiment is designed to **falsify** the model, not to illustrate it. A
null result is informative: it means the model's proposed mechanism is incomplete
or wrong.

## Hypotheses

- **H1 (downstream neural effect):** activating the target set changes calcium
  activity in pre-specified downstream cells relative to sham/light-only and
  opsin-negative controls.
- **H2 (specificity):** the effect is larger for connectome-predicted downstream
  cells than for matched non-downstream cells.
- **H3 (behaviour):** the perturbation changes a pre-specified behavioural
  readout (for example reversal rate or turn bias) in the predicted direction.
- **H4 (model prediction):** the frozen model's predicted response pattern
  correlates with the observed pattern across animals and targets.

H4 is the model-validation hypothesis. H1–H3 are causal hypotheses about the
biological system. They must not be conflated.

## Design

### Animals and preparation

- Young adult hermaphrodites, standardized cultivation and imaging conditions.
- Pan-neuronal or cell-type-specific GCaMP imaging; head-restrained or
  freely-moving preparation chosen before the study and held fixed.
- Opsin expression in the target set under a validated promoter; matched
  opsin-negative and promoter-only controls.
- Sample size and exclusion criteria fixed before data collection.

### Arms and randomization

| Arm | Light | Opsin | Purpose |
|---|---|---|---|
| Target activation | Target protocol | Active opsin | H1–H4 |
| Target inhibition | Target protocol | Inhibitory opsin | Directional test |
| Sham | Same light | Active opsin, no target | Light/heat control |
| Opsin-negative | Same light | No opsin | Expression control |
| Off-target | Same light | Active opsin in matched non-target cells | Specificity |

Randomize arm and block order within the imaging session using a pre-generated
seed. The experimenter analysing traces is blind to arm and target identity;
the stimulation file is decoded only after preprocessing and QC are frozen.

### Target and outcome selection

- Target panel selected from the Randi/Phase 8 work **before** new data collection,
  using training-only reliability and connectome criteria.
- Downstream outcome cells pre-specified; no outcome switching after seeing the
  response.
- Behavioural readout pre-specified with a fixed tracking pipeline and QC.
- The model is frozen and hashed before the experiment. No retraining on the
  experimental animals.

### Stimulation

- Within-animal blocks: baseline, stimulation, recovery.
- Multiple trials per animal; inter-trial interval fixed.
- Light-only and heat controls matched for power and duration.
- Dose–response arm with at least two stimulation intensities for the target
  condition, analysed as a pre-specified secondary endpoint.

## Outcomes and analysis

### Primary

Animal-level mean downstream calcium response during the stimulation window
relative to baseline, compared between target and sham/opsin-negative arms.
Use a linear mixed-effects model with animal as a random intercept and arm,
block order, and baseline activity as fixed effects. Report the effect estimate,
95% CI, and the full model, not only a p-value.

### Secondary

- Cell-level response specificity (predicted vs matched control cells).
- Behavioural reversal/turn rate.
- Correlation between predicted and observed response patterns.
- Dose–response trend.
- Reliability across repeated trials.

### Multiplicity and access

- One primary endpoint; secondary endpoints labelled exploratory.
- Pre-register the analysis script and a small multiverse of defensible
  preprocessing choices; report the distribution, not the best result.
- Test-set animals are not reused for model selection.
- No “causal” claim from correlation between predicted and observed patterns
  alone; the randomized intervention is the causal lever.

## Sample size and power

The observed repeated-stimulation reliability in the existing Randi atlas is low
(median pairwise r ≈ 0.09). That is a warning, not a power calculation.

Run a pilot with at least 10 animals per arm to estimate:

- between-animal variance,
- within-animal trial variance,
- the intraclass correlation (ICC),
- the attenuation due to response reliability.

Then simulate power for the mixed model. As a crude planning anchor, a paired
two-sided test with alpha 0.05 and 80% power needs about 34 animals for a
standardized effect of 0.5, and about 64 animals per independent group for an
unpaired effect of 0.5. Inflate these numbers for ICC, missing cells, and
exclusions; do not use the crude anchor as the final sample size.

If the pilot shows reliability near 0.09 and no dose–response, the honest
conclusion may be that the current imaging/perturbation preparation cannot
resolve the proposed mechanism. That is a valid stopping point.

## Causal criteria

A causal claim requires all of the following:

1. **Intervention:** the target was perturbed, not merely observed.
2. **Temporal precedence:** perturbation precedes the downstream response.
3. **Specificity:** sham, light-only, opsin-negative, and off-target controls do
   not produce the same effect.
4. **Dose–response:** the effect scales with stimulation strength.
5. **Replication:** the effect reproduces across animals and, ideally, labs.
6. **Mechanism:** the effect is consistent with the proposed circuit path and
   survives alternative explanations (heat, movement, phototoxicity, state).

## What would count as model validation

- The frozen model predicts the sign and approximate magnitude of the downstream
  response in held-out animals.
- The prediction is better than the same model with shuffled connectome support
  and better than a generic low-dimensional model.
- The effect is specific to connectome-predicted targets.
- The behavioural effect is in the predicted direction.

Failure of any of these falsifies or narrows the model. A successful H1 alone is
not model validation.

## Data and provenance

- Raw acquisition files retained with SHA-256 hashes.
- BIDS-like sidecars for species, preparation, opsin, promoter, light protocol,
  imaging rate, and behavioural tracking.
- Frozen split and analysis manifests.
- Blinded code and decoding key archived before unblinding.
- Negative and failed runs retained.

## Ethical and practical notes

- Optogenetic stimulation can produce heat, phototoxicity, and behavioural
  artefacts; controls must be matched.
- Head-restrained imaging can change circuit state; freely-moving validation is
  a separate, pre-specified arm if behaviour is claimed.
- The experiment is only worth doing if the target panel and predicted outcomes
  are frozen first. Otherwise it becomes a fishing expedition.
