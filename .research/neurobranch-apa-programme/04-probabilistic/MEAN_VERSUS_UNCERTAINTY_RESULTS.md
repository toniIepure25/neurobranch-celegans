# Copper Boundary H5 factorial

Each arm uses the first five steps of the H16 diagnostic on the same 408 origins and 23 classes. Full Gaussian laws share a base 115-dimensional covariance fitted from five validation animals. State-conditioned variants modify coordinate scales through `D Sigma D`. The two mean conditions preserve their fitted point forecasts. All Energy estimates use the same underlying 64 Gaussian innovations per window.

| Mean | Covariance | Fair Energy | Joint NLL | Marginal CRPS | Joint 90% coverage |
|---|---|---:|---:|---:|---:|
| Local | Fixed | 5.47043 | 90.5069 | 0.37475 | 0.70588 |
| Neighbor | Fixed | 5.46937 | 90.9030 | 0.37455 | 0.70343 |
| Local | Population activity | 5.46719 | 90.3219 | 0.37462 | 0.73284 |
| Neighbor | Population activity | 5.46679 | 90.7442 | 0.37449 | 0.72794 |
| Local | Own activity | **5.45697** | **81.8188** | **0.36727** | **0.75735** |

Adding population-conditioned scales with the mean fixed improved Energy by 0.059% and joint NLL by 0.1850. Own activity beat the population feature on both outcomes and improved temporal variogram from 0.11848 to 0.10717. The local population-state arm's simultaneous Šidák rectangle coverage fell from 0.4902 to 0.4657 while ellipsoid coverage rose. The population arm failed the frozen 1% Energy criterion and the own-activity control comparison. The own-activity law merits independent evaluation. All coverage values are descriptive, and a complete joint law alone does not establish adequate calibration.

The mean-specific covariance refit yields neighbor-mean Energy 5.47055 (fixed) and 5.46795 (population conditioned). The corresponding joint NLLs are 90.68473 and 90.47366. The local results reproduce the first fit. Diagonal Energy/NLL are 5.48667/120.06279 and horizon-block are 5.48576/116.99839 at the local mean. These comparisons support an unrestricted cross-horizon shrinkage covariance over the matched simpler laws in this protocol. The population state still misses the advancement criteria. [Mean-specific covariance refit](refit/copper_laws.json)

[Raw factorial results](raw/copper_laws.json) · [Frozen protocol](../EXPERIMENT_PROTOCOLS/APA_COPPER_LAWS_01.md)
