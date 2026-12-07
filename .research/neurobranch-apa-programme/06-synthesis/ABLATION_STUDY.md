# Ablations and matched comparisons

| Question | Existing comparison | Outcome |
|---|---|---|
| Context length and lag representation | Raw C12/C24/C48/C96/C192, compact multiscale C192 | C96 validation improves over C48. Multiscale C192 has the lowest validation loss of the tested variants. |
| Other-channel source | Aligned neighbors, aligned global, random neighbors, delayed global | Neither aligned augmentation passed the frozen threshold. |
| Gate | Always off, static validation choice, fixed mixture, random, learned, hindsight | Learned gain slight and below fixed mixture. Synthetic calibration rules retain local when required. |
| Covariance | Diagonal, horizon-block, full shrinkage, local scale, global scale | Full shrinkage improves over diagonal and horizon blocks. Own-activity scaling is the strongest tested H5 variation. |
| Mean vs covariance | Fixed shared covariance attribution plus mean-specific calibration sensitivity | Population variance still misses materiality. |
| Missingness and information cost | Explicit synthetic charge and aligned-dataset channel counts | Missingness, capacity sweeps and biological acquisition-resource estimates are pending. |

[Point results](../02-diagnostics/raw/copper_results.json) · [Refit covariance](../04-probabilistic/refit/copper_laws.json) · [Synthetic results](../03-synthetic/raw/synthetic_results.json)
