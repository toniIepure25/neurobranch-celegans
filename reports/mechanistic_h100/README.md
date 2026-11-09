# Mechanistic H100 report

**Verdict: `NOT_SUPPORTED`.** The structural connectome did not improve
free-running whole-brain prediction relative to persistence, and did not beat a
degree-preserving shuffled connectome. This is a predictive negative result, not
a causal or digital-twin result.

![Held-out H20 skill](figures/primary_h20.png)

## Key numbers

| Model | H20 skill vs persistence [95% CI] |
|---|---:|
| Persistence | 0.000 |
| Dense VAR | −0.347 [−0.663, −0.030] |
| Diagonal AR | −0.141 [−0.405, +0.078] |
| **Connectome** | **−0.170 [−0.464, +0.083]** |
| Shuffled connectome | −0.149 [−0.411, +0.071] |
| Two-hop | −0.279 [−0.571, +0.006] |

Connectome − dense VAR: **+0.176** [**+0.099, +0.258**], 5/5 animals.
Connectome − shuffled: **−0.021** [**−0.059, +0.017**], 2/5 animals.

The gain over the dense VAR is consistent with sparsity/regularisation, not with
specific wiring information.

## Files

- [`summary.json`](summary.json) — full result, split, protocol, verdict.
- [`data_foundation.json`](data_foundation.json) — Phase A audit and raw hashes.
- [`metrics.csv`](metrics.csv) — per-animal metrics for every model.
- [`models.npz`](models.npz) — fitted coefficients for independent inspection.
- [`test_predictions.npz`](test_predictions.npz) — one-step held-out predictions.
- [`twin_prototype.json`](twin_prototype.json) — Phase D prototype.
- [`phase_c/`](phase_c/) — existing optogenetic intervention analysis.
- [`manifest.json`](manifest.json) — machine-readable provenance.

## Caveats

- Five test animals; intervals are wide.
- NeuroPAL labels are cell types, not registered individual cells.
- The test set was inspected in an exploratory local debug run before protocol
  freeze; the pod run is a protocol-frozen replication, not a pristine first-look
  confirmatory test. No model or endpoint was changed after test.
- Cell inclusion used label availability across all animals, not training animals
  only. It does not use activity values.
- No wet-lab perturbation was performed. Phase C analyzes existing data; Phase D
  is state estimation only.

## Reproduce

See [`docs/MECHANISTIC_H100_PROGRAM.md`](../../docs/MECHANISTIC_H100_PROGRAM.md).
The expected headline is `verdict.decision = "NOT_SUPPORTED"` and
`twin_prototype.summary.ci_low < 0`.
