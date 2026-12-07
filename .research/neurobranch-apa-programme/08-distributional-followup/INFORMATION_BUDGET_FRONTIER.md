# Observed, requested, read and encoded information

Synthetic confirmation uses 384 recordings per availability scenario. The prior four-horizon acquisition study included zero cost and two positive prices. This follow-up compares fixed, random, training-ranked and conditional request ordering with the informative channels interleaved and an explicit forecast-time mask.

| Availability at nominal budget 4 | Fixed MSE | Random MSE | Static-ranked MSE | Conditional MSE | Static / conditional mean requests |
|---|---:|---:|---:|---:|---:|
| Complete | 0.4633 | 0.3960 | 0.3379 | 0.3379 | 4 / 1.995 |
| MCAR at 45% | 0.5897 | 0.5169 | 0.4336 | 0.4336 | 4 / 0.901 |
| 80% low state, 25% high state | 0.6151 | 0.5756 | 0.5006 | 0.5006 | 4 / 0.505 |

The conditional rule queries mask metadata and then decides which channels to request, reading only selected measurements for prediction. It examines 16 availability bits in addition to the local regime. With a linear-Gaussian posterior, expected squared-risk reduction depends on current precision and remaining availability, which is why the selection does not need realized reading magnitudes. Conditional acquisition preserves the rank order of estimated signal strength among available candidates and declines measurement in the low state that has zero signal by design. It does not adapt to surprise values in this model. The confirmatory score uses a simple oracle-effect amplitude for both learned and static decoders. This is a channel-budget demonstration with shared model assumptions, not an end-to-end learned biological result.

The raw frontier separates requests, reads and nonzero encoded features. Per-origin output representation is a scalar posterior mean. Communication cost and physical measurement savings are unresolved. The Copper diagnostic simulates availability on a fully recorded assay and measures counterfactual access budgets, with no established joint-score improvement for 4, 8 or 15 auxiliary channels. [Synthetic curves and intervals](raw/frontier/frontier.json) · [Prior cost study](../03-synthetic/SYNTHETIC_ACQUISITION_RESULTS.md)
