# Bounded non-Gaussian synthetic experiment

**Completed on the authorized CPU pod.** Six controlled systems use four coordinates on a two-horizon by two-unit grid. Models fit nested prefixes of 32, 128 and 512 rows per observed binary-state cell on development seed 71201. Confirmation seed 71202 supplies 192 recordings of 12 origins, shared across models and budgets. The local analogue fits a pooled diagonal Gaussian mixture with two components. The conditional mixture fits two components in each state. A Gaussian copula uses fitted two-Gaussian univariate marginals and a shrinkage correlation in latent normal ranks. Student t uses five degrees of freedom and the same fitted means and covariance as the conditional Gaussian. True local and conditional references use their exact mixture laws. [Frozen experiment protocol](../EXPERIMENT_PROTOCOLS/APA_BENCHMARK_UNLOCK_01.md) · [Pod checksums and environment](raw/non_gaussian/pod_hashes.json)

## Joint NLL at 512 rows per state

| System | Gaussian | Student t | Pooled mixture | Conditional mixture | Conditional Gaussian copula | Exact local | Exact conditional |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean | 5.76831 | 5.90722 | 6.27627 | 5.77574 | 5.79917 | 6.27113 | 5.75188 |
| Variance | 5.39068 | 5.52958 | 5.88816 | 5.39811 | 5.42153 | 5.88277 | 5.37425 |
| Spatial correlation | 4.83080 | 4.96970 | 5.73259 | 5.51877 | 4.88780 | 5.28614 | 4.81437 |
| Temporal correlation | 5.31409 | 5.45300 | 5.74688 | 5.60416 | 5.36194 | 5.58769 | 5.29766 |
| Co-extremes | 5.85129 | 5.54814 | 5.37898 | **4.68626** | 5.43593 | 5.00544 | 4.66640 |
| Null | 5.76831 | 5.90722 | 5.75825 | 5.77574 | 5.79917 | 5.75188 | 5.75188 |

Units are nats per four-coordinate trajectory, averaged across origins within recordings and then across recordings. At 512 rows per state the conditional mixture closes about 98.3% of the Gaussian's co-extreme oracle gap, with a residual gap of 0.01986 nats and paired 95% recording-bootstrap interval [0.01266, 0.02723]. It is a family that contains the generating law. Under this fresh seed, the exact local-to-conditional gain is 0.33904 nats. The original 0.32163-nat result is separately replayed on the original seed. [Raw metrics and fits](raw/non_gaussian/non_gaussian.json) · [Original-seed check](raw/unlock_verification.json)

## Sample efficiency and calibration

In co-extremes, conditional mixture NLL at 32, 128 and 512 rows per state was 6.14489, 4.72430 and 4.68626. This model was worse than Student t and the pooled mixture at the smallest budget. Its remaining gaps to the exact conditional law were 1.47849, 0.05790 and 0.01986 nats. Gaussian had the lowest fitted NLL in the four Gaussian mean, variance and correlation controls at 512. The conditional mixture offers no improvement on the null, where the exact local and conditional laws coincide. The Student t and Gaussian copula improved over Gaussian in the co-extreme system at 512 but left 0.88174 and 0.76953 nats to the exact conditional oracle.

| Co-extremes, 512 rows/state | Fair Energy | Temporal VS | Spatial VS | Spatiotemporal VS | Marginal 90% coverage | Max-absolute rank KS |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian | 1.32647 | 0.26346 | 0.21302 | 0.21637 | 0.87782 | 0.21045 |
| Conditional mixture | 1.31183 | 0.25032 | 0.20902 | 0.21082 | 0.89431 | 0.02699 |
| Exact local mixture | 1.31332 | 0.25034 | 0.21294 | 0.21427 | 0.89464 | 0.03833 |
| Exact conditional mixture | 1.31043 | 0.24974 | 0.20858 | 0.21021 | 0.89464 | 0.03322 |

Fair Energy uses 48 coherent draws with an off-diagonal U-statistic. Variograms average the corresponding v14 pair sets and use independent ensembles for the product correction. Maximum absolute coordinate calibration uses a randomized sample rank and a descriptive KS statistic. At this draw count the finite-sample ranking noise can be larger than small differences between methods. The archive retains all budgets, ancillary metrics, fits and paired recording averages. Independent SciPy reference densities agree with the five fitted families, including the copula correction, across all cases and budgets. The diagnostic supports a compact standard mixture when its structure matches the data. A biological population model would require separate evidence and remains outside this phase. [Paired arrays](raw/non_gaussian/non_gaussian_arrays.npz) · [Verification](raw/unlock_verification.json)
