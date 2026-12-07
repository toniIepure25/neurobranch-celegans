# Synthetic distributional-value experiments

Eight tests used 32 development and 48 independently seeded confirmation recordings of 12 forecast origins each. The table shows oracle gains over the exact local mixture and separately the appropriate fitted component's gain relative to the frozen Gaussian M0V0D0 law. Joint log-score gains are in nats per four-coordinate trajectory. The exact mean gain is the summed squared-risk value on the confirmation contexts.

| Case | Exact mean gain | Oracle joint log gain | Oracle summed marginal log gain | Single fitted component gain |
|---|---:|---:|---:|---:|
| Mean only | 2.2875 | 0.5459 | 0.8326 | M +1.3357 |
| Scale only | 0 | 0.5333 | 0.8219 | V +1.1335 |
| Contemporaneous sign correlation | 0 | 0.4587 | 0 | D +0.7931 |
| Cross-horizon sign correlation | 0 | 0.2862 | 0 | D +0.3939 |
| Co-extremes with zero covariance | 0 | 0.3216 | 0 | D −0.0238 |
| Null | 0 | 0 | 0 | All factors −0.0400 |
| Regime-specific mean | 1.1874 | 0.2702 | 0.4265 | M +0.6651 |
| Reversal after fitting | 2.2875 | 0.5431 | 0.8431 | M −3.9385 |

The first two cases realize **negative dependence contrasts**, respectively −0.2867 and −0.2886 nats, because the local mixture shares a hidden bit. Spatial and cross-horizon D show positive dependence-only values. Marginal CRPS and MSE are invariant for the oracle in the pure dependence cases, while the fair Energy gains are 0.01711 and 0.01034. The pure co-extreme case has a smaller Energy gain of 0.00244. The Gaussian D head does not recover its signal. Reference gains are Monte Carlo integrations of the true log-score difference, and paired recording intervals, pair-set variograms, all factorial scores and product-marginal controls are archived.

In the reversal setting the full oracle knows the changed law and can exploit it. The field (F) contains useful information even where transporting the fitted model is harmful. The immutable original run came from CPU pod `train-01-0-0`, with SHA-256 verified after download. [Raw scores](raw/distribution/distribution_results.json) · [Pod evidence](raw/pod_hashes.json)
