# Pre-registered protocol: connectome-constrained whole-brain prediction on an H100 pod

**Status:** frozen before the official pod run, 2026-11-09.
**Branch:** `research/mechanistic-h100-program`.
**Scope:** computational phases A and B; Phase C uses existing optogenetic
intervention data; Phase D is a state-estimation prototype. No wet-lab
experiment is performed.

## Question

Does a structural connectome support improve held-out-animal prediction of
whole-brain calcium dynamics in freely moving *C. elegans*, relative to a dense
VAR, a diagonal AR model, persistence, and a degree-preserving shuffled
connectome?

This is a predictive question. A positive answer would support the usefulness
of the structural constraint, not a causal mechanism. A negative answer bounds
what the current data and model class can support.

## Data and unit

- **Dataset:** Baskoylu & Flavell (2026), Dryad `doi:10.5061/dryad.w9ghx3g4v`,
  CC0-1.0, 27 freely moving animals, 1,600 confocal frames per animal at
  approximately 0.6 s.
- **Identities:** NeuroPAL cell types. Same label across animals means same
  cell type, not a registration of the same individual cell.
- **Cell inclusion:** unambiguous labels present in at least 22 of 27 animals.
  This yields 52 cell types. Labels are fixed before model fitting.
- **Observation masks:** a cell absent from an animal is excluded from that
  animal's loss and evaluation; it is zero-filled only after a training-only
  standardizer. No test-set mean or variance is used.
- **Experimental unit:** animal. Train/validation/test splits are disjoint at
  the animal level.
- **Split:** seed 17, stratified by above/below-median reversal fraction,
  17 train, 5 validation, 5 test animals. Test animals are evaluated once.

## Preprocessing

1. Fit per-cell mean and standard deviation on training animals only.
2. Standardize all animals with those statistics; clip to `[-5, 5]`.
3. Set unobserved cells to zero after standardization.
4. Build one-step pairs `(x_t, x_{t+1})` within each animal; never across animal
   boundaries.

## Models

All models are linear: `x(t+1) = A x(t) + b`, fitted by masked ridge regression.
For output cell `j`, only rows where `j` is observed contribute to the loss; only
inputs in the model's support contribute coefficients.

| Model | Support |
|---|---|
| Persistence | identity, no fitting |
| Diagonal AR | diagonal only |
| Dense VAR | all cells |
| Connectome | structural edges plus diagonal |
| Shuffled | connectome support under a fixed cell permutation, plus diagonal |
| Two-hop | connectome plus two-step paths, plus diagonal |

The connectome is the Witvliet et al. (2020) edge export, restricted to the 52
cell types. Chemical edges are directed; electrical edges are symmetrised.
Support is binary; edge weights are not copied into the model coefficients.

## Selection and primary endpoint

- Ridge grid: `0.01, 0.1, 1, 10, 100`.
- Select one penalty per model by mean validation H20 free-running skill.
- Refit the selected penalty on train+validation; do not touch test.
- **Primary endpoint:** mean H20 free-running MSE skill versus persistence on the
  five held-out animals. Skill is `1 - MSE_model / MSE_persistence`.
- Free-running rollouts start every 10 frames, use only the observed initial
  state, and never read future observations.
- **Uncertainty:** 2,000 animal bootstrap replicates; report the 95% interval.
- **Positive decision:** mean H20 skill > 0.05, animal-bootstrap lower bound > 0,
  connectome beats dense VAR with a paired bootstrap lower bound > 0, and
  connectome beats the shuffled support in point estimate.
- **Negative decision:** any gate fails. No test-set rescue, no new model family
  after seeing test, no alternative endpoint promoted to primary.

Secondary endpoints are H1 and H50 skill, one-step R2, per-animal direction, and
the shuffled-support distribution. They are descriptive and multiplicity-bearing.

## Null and controls

- Degree-preserving cell permutation of the connectome support.
- Dense VAR and diagonal AR as competitive baselines.
- Persistence as the no-model baseline.
- Support edge counts reported for every model.
- A positive connectome result is not accepted if the shuffled support performs
  equally well.

## Phase C: intervention evidence

The Randi et al. (2023) optogenetic atlas is used to test whether a simple
connectome-feature response model predicts held-out downstream responses. This
is an analysis of existing experimental interventions, not a new experiment and
not a causal identification of the fitted NeuroBranch dynamics. The frozen
Phase 8 adaptive-twin result is referenced as prior evidence; it is not rerun as
a confirmatory test.

## Phase D: digital-twin prototype

A state-estimation prototype is built on the same held-out animals: a subset of
cells is observed online, the model predicts the rest, and the observed subset
is used to correct the state. It is labelled a **prototype**. It is not a
validated digital twin, has no real-time hardware loop, and makes no causal
claim.

## Deviations

Any deviation from this protocol must be recorded in
`docs/MECHANISTIC_H100_PROGRAM.md` with the reason, the affected run, and whether
test data had been inspected. The local exploratory run used to debug code is
not the official result.
