# Mechanistic H100 program: phases A–D

**Status:** completed computational program; **negative / bounded result**.
**Branch:** `research/mechanistic-h100-program`.
**Official benchmark commit:** `5982abb`.
**Twin prototype commit:** `2a0ed4f`.
**Date:** 2026-11-09.

## Bottom line

The program did **not** produce a mechanistic whole-brain simulation, a validated
connectome model, a digital twin, or a causal validation. It produced a
pre-specified, animal-held-out test of whether the structural connectome improves
prediction of whole-brain calcium dynamics, plus a bounded intervention analysis
and a state-estimation prototype.

The primary result is negative:

- Every learned model was **worse than persistence** at H=20 free-running
  prediction. The connectome-constrained model reached H20 skill
  **−0.170** (95% animal-bootstrap CI **−0.464 to +0.083**).
- The connectome constraint **did beat a dense VAR** (paired difference
  **+0.176**, CI **+0.099 to +0.258**, 5/5 animals), but it did **not** beat a
  diagonal AR model (**−0.029**, CI **−0.071 to +0.012**) or a degree-preserving
  shuffled connectome (**−0.021**, CI **−0.059 to +0.017**, 2/5 animals).
- The apparent advantage over the dense VAR is therefore best explained as
  **regularisation / sparsity**, not as evidence that the specific wiring diagram
  carries predictive information beyond a generic low-dimensional prior.

No causal claim is made. No wet-lab intervention was performed.

## Environment and provenance

| Item | Value |
|---|---|
| Compute | `train-h100-02-0-0`, 128 CPUs, 503 GiB RAM, NVIDIA H100 NVL 95,830 MiB |
| Runtime | `/workspace/.venv`, Python 3.12, NumPy CPU closed-form ridge |
| Code | Git commit `5982abb` for phases A–B; `2a0ed4f` for phase D |
| Raw data | Baskoylu & Flavell (2026), Dryad `doi:10.5061/dryad.w9ghx3g4v`, CC0-1.0 |
| Connectome | Witvliet et al. (2020) edge export |
| Intervention data | Randi et al. (2023) optogenetic atlas |
| Protocol | [`research/mechanistic_h100_protocol.md`](../research/mechanistic_h100_protocol.md) |
| Machine-readable result | [`reports/mechanistic_h100/summary.json`](../reports/mechanistic_h100/summary.json) |

The program is intentionally isolated from the frozen Studio presentation branch.
No Studio score, slide, or manifest was modified.

## Phase A — data foundation and split audit

- 27 freely moving animals; 1,600 frames per animal; approximately 0.6 s per frame.
- 52 unambiguous NeuroPAL cell types present in at least 22/27 animals.
- Identity unit is **cell type**, not a registered individual cell across animals.
- Missing traces are masked in fitting and evaluation; they are never imputed
  with a test-set mean. A training-only per-cell standardizer is applied first.
- Animal-level split, seed 17, stratified by reversal rate:
  **17 train / 5 validation / 5 test**.
- Test animals: `2023-06-23-08`, `2023-07-14-14`, `2023-08-16-01`,
  `2023-12-11-01`, `2024-02-01-07`.
- Connectome support among the 52 cells: 256 support entries including the
  diagonal; 204 directed non-zero entries corresponding to 119 off-diagonal
  pairs; density 0.0947.
- Raw-file SHA-256 values are recorded in
  [`reports/mechanistic_h100/data_foundation.json`](../reports/mechanistic_h100/data_foundation.json).

Audit command:

```bash
PYTHONPATH=src python scripts/mechanistic_audit.py \
  --data-dir data/raw/baskoylu2026/files \
  --labels data/raw/baskoylu2026/neuropal_labels.tsv \
  --connectome references/external/aconnectome_witvliet_2020_8_utf8.csv \
  --out reports/mechanistic_h100
```

## Phase B — connectome-constrained prediction

Model class: `x(t+1) = A x(t) + b`, masked ridge regression. For output cell
`j`, only frames in which `j` was observed contribute to the loss. The support
of `A` is fixed by the model family; edge signs and weights are not copied from
the connectome, only the binary support.

| Model | H20 skill vs persistence [95% CI] | One-step R² | Support entries |
|---|---:|---:|---:|
| Persistence | 0.000 | 0.8371 | 52 |
| Dense VAR | −0.347 [−0.663, −0.030] | 0.8375 | 2,704 |
| Diagonal AR | −0.141 [−0.405, +0.078] | 0.8428 | 52 |
| **Connectome** | **−0.170 [−0.464, +0.083]** | **0.8431** | **256** |
| Shuffled connectome | −0.149 [−0.411, +0.071] | 0.8432 | 256 |
| Two-hop connectome | −0.279 [−0.571, +0.006] | 0.8410 | 1,099 |

Paired animal differences for the connectome model:

| Comparator | Difference in H20 skill [95% CI] | Animals won |
|---|---:|---:|
| Dense VAR | +0.176 [+0.099, +0.258] | 5/5 |
| Shuffled connectome | −0.021 [−0.059, +0.017] | 2/5 |
| Diagonal AR | −0.029 [−0.071, +0.012] | 2/5 |
| Two-hop | +0.109 [+0.068, +0.148] | 5/5 |

The protocol's positive gate required all of: H20 skill > 0.05, animal-bootstrap
lower bound > 0, connectome > dense VAR, and connectome > shuffled support.
The first two and the last failed. Decision: **NOT_SUPPORTED**.

One-step R² is high for every model, including persistence (0.837). This is the
autocorrelation floor: one-step prediction is easy, while free-running prediction
accumulates error. Reporting only one-step R² would have been misleading.

### What this does and does not establish

- It establishes that, in this dataset and model class, a structural support
  alone does not improve free-running prediction over persistence.
- It establishes that the dense VAR is not a useful control here; it overfits
  relative to sparse supports.
- It does **not** establish that the connectome is irrelevant to the brain. It
  bounds what a first-order linear model with binary support can extract from
  these cell-type traces.
- It does **not** establish equivalence to persistence. The confidence intervals
  are wide with five test animals; a small positive or negative effect is not
  excluded.

## Phase C — intervention evidence (existing data, not a new experiment)

The Randi et al. (2023) optogenetic atlas was re-analyzed with the existing
held-out-animal/event/target benchmark. The atlas contains 110 animals, 3,371
stimulation events, 237,639 trial rows, 259 stimulated neurons, and 305 recorded
neurons.

| Held-out unit | Model | MAE | Pearson r | Sign accuracy |
|---|---|---:|---:|---:|
| Animals | Connectome ridge | 5.842 | 0.129 | 0.546 |
| Animals | Global mean | 5.725 | 0.000 | 0.540 |
| Events | Connectome ridge | 6.111 | 0.148 | 0.542 |
| Events | Global mean | 6.111 | 0.000 | 0.538 |
| Targets | Connectome ridge | 5.745 | 0.102 | 0.548 |
| Targets | Global mean | 5.725 | 0.000 | 0.540 |

Repeated-stimulation reliability of the response profiles was low:
median pairwise **r = 0.090**, IQR **−0.126 to +0.297**, 63.2% of pairs positive
(580 groups, 925 pairs).

Interpretation: there is a small rank correlation between connectome features and
held-out responses, but the absolute error is not better than a global mean, and
the response measurements are only weakly reliable. This is an **observational
analysis of existing perturbations**, not a randomized causal experiment and not
a validation of the fitted NeuroBranch dynamics.

The frozen Phase 8 Adaptive Perturbation Twin remains prior evidence, not a
confirmatory result: pair-level Spearman gain **+0.0442** (CI +0.0080 to +0.0901),
5/5 folds, but the trajectory gate failed. It is not a validated twin.

## Phase D — state-estimation prototype

Prototype: observe 50% of the identified cells online, use them to correct the
state at each frame, and predict the unobserved remainder. Compare with an
open-loop rollout from the same initial state.

- Mean MSE improvement on hidden cells: **−0.0054**
- 95% bootstrap CI: **−0.0347 to +0.0195**
- Positive animals: **3/5**
- Status: **PROTOTYPE_ONLY_NOT_A_VALIDATED_DIGITAL_TWIN**

This is a data-assimilation sanity check, not a digital twin. It has no
perturbation input, no closed-loop hardware, no prospective intervention, and no
causal identification.

## Test-access disclosure and deviations

1. An exploratory local run on the same split was used to debug the evaluator
   before the protocol was frozen. The official pod run is therefore a
   **protocol-frozen replication**, not a pristine first-look confirmatory test.
   No model family, endpoint, or penalty was changed after seeing test. The
   negative direction is not inflated by this, but no confirmatory p-value is
   claimed.
2. Cell inclusion used label availability across all 27 animals. It does not use
   activity values, but it is not train-only. A stricter future run should fix
   the cell panel on training animals only.
3. The test set contains five animals. Animal-bootstrap intervals are wide and
   should not be read as precise effect estimates.
4. H20 per-animal metrics are retained in `metrics.csv`; raw H20 rollout
   trajectories were not retained. One-step held-out predictions are retained in
   `test_predictions.npz` and can be used to recompute one-step R².

## Why this is not the "strong version"

A mechanistically validated digital twin would require at least:

1. **Individual-cell identity and registration**, not cell-type labels.
2. **A biophysical model** with neurotransmitter sign, gap-junction coupling,
   nonlinear dynamics, adaptation, and neuromodulation — not a first-order linear
   map with binary support.
3. **Intervention data with randomized, blinded controls**, including sham,
   light-only, opsin-negative, and off-target conditions.
4. **Prospective, pre-registered prediction** of the effect of a new perturbation,
   followed by experimental test.
5. **Replication** across animals, labs, and imaging preparations.
6. **Behavioral readouts** and a causal account linking circuit perturbation to
   behavior.

The current program has none of items 1–4 in validated form. It is a rigorous
negative/bounded step, not a simulation of the brain.

## Verification performed

- `tests/test_mechanistic.py`: **4/4 passed** on the pod with the real data.
- Reported H20 means were recomputed from `metrics.csv`; the maximum absolute
  discrepancy against `summary.json` was `5.6e-17`.
- One-step R² values were recomputed from `test_predictions.npz`; they match the
  reported values exactly within floating point.
- The full repository suite on the pod was **424 passed, 51 skipped, 57 failed**.
  The failures are missing historical report/data artifacts and Studio fixture
  paths in the remote snapshot; the four new mechanistic tests pass. The full
  suite is not claimed green on that snapshot.
- `scripts/mechanistic_export_models.py` refits the selected supports/penalties
  and writes `models.npz` for independent coefficient inspection. It does not
  re-evaluate or alter the test result.

## Reproduction

```bash
# Phase A
PYTHONPATH=src python scripts/mechanistic_audit.py \
  --data-dir data/raw/baskoylu2026/files \
  --labels data/raw/baskoylu2026/neuropal_labels.tsv \
  --connectome references/external/aconnectome_witvliet_2020_8_utf8.csv \
  --out reports/mechanistic_h100

# Phase B
PYTHONPATH=src python scripts/mechanistic_benchmark.py \
  --data-dir data/raw/baskoylu2026/files \
  --labels data/raw/baskoylu2026/neuropal_labels.tsv \
  --connectome references/external/aconnectome_witvliet_2020_8_utf8.csv \
  --out reports/mechanistic_h100 --n-boot 2000 --source-head 5982abb

# Phase D
PYTHONPATH=src python scripts/mechanistic_twin_prototype.py \
  --data-dir data/raw/baskoylu2026/files \
  --labels data/raw/baskoylu2026/neuropal_labels.tsv \
  --connectome references/external/aconnectome_witvliet_2020_8_utf8.csv \
  --out reports/mechanistic_h100

# Fitted coefficients (does not change the primary result)
PYTHONPATH=src python scripts/mechanistic_export_models.py \
  --data-dir data/raw/baskoylu2026/files \
  --labels data/raw/baskoylu2026/neuropal_labels.tsv \
  --connectome references/external/aconnectome_witvliet_2020_8_utf8.csv \
  --summary reports/mechanistic_h100/summary.json \
  --out reports/mechanistic_h100/models.npz
```

Expected headline output: `verdict.decision = "NOT_SUPPORTED"` and
`twin_prototype.summary.ci_low < 0`.

## Recommended next experiment

Do not add more linear models to this dataset and call the result mechanistic.
The highest-value next step is a **pre-registered perturbation experiment** with
individual-cell registration and randomized controls, analysed at the animal
level. A concrete design is in
[`docs/CAUSAL_VALIDATION_PROTOCOL.md`](CAUSAL_VALIDATION_PROTOCOL.md).

If a computational next step is required before wet-lab work, the useful one is
a **held-out animal/event benchmark of a nonlinear state-space model with
explicit observation noise and missing-data likelihood**, compared against the
same persistence, diagonal, dense, connectome, and shuffled supports. The current
result says that adding wiring alone is not enough.
