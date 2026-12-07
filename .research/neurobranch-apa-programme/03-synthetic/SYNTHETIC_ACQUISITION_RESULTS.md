# Partial observation and acquisition cost

The second frozen experiment uses 16 candidate channels, four of which carry noisy measurements of a latent Gaussian. The other 12 are distractors. A known switching state changes the horizon loadings. In the complete and missing scenarios, availability masks are known before acquiring channel measurements and a per-channel acquisition charge counts each requested slot, including missing slots. A calibration rule estimates benefit by state and number of available informative channels. The conditional expectation under the actual synthetic law supplies the oracle policy.

| Availability | Channel price | Validation-selected static risk | Learned cost-adjusted risk | Oracle realized cost-adjusted risk | Learned channels per origin |
|---|---:|---:|---:|---:|---:|
| Complete | 0.00 | 0.33776 | 0.33740 | 0.33744 | 1.962 |
| Complete | 0.05 | 0.50857 | 0.43549 | 0.43552 | 1.962 |
| Complete | 0.20 | 0.65857 | 0.55654 | 0.55653 | 0.490 |
| 45% available | 0.00 | 0.45030 | 0.44767 | 0.43271 | 2.421 |
| 45% available | 0.05 | 0.62146 | 0.52854 | 0.51730 | 1.337 |
| 45% available | 0.20 | 0.66237 | 0.61585 | 0.61569 | 0.223 |

With complete measurements the learned policy selected the oracle's acquisition quantities at all three prices. Similar realized prediction errors can make the fitted expert slightly outperform the conditional Bayes predictor on this finite sample. At 45% availability the learned rule remained better than validation-selected static, but the largest realized gap to the oracle was 0.0150 risk units. The fitted ridge is pooled across observation patterns and therefore can miss the known count-specific shrinkage structure. The oracle uses the analytic posterior variance `1/(1+k)` when `k` informative observations are available. These synthetic outcomes depend on the assumed available mask and additivity of known acquisition prices.

[Raw outcomes](acquisition/acquisition_results.json) · [Frozen protocol](../EXPERIMENT_PROTOCOLS/APA_SYNTHETIC_ACQUISITION_01.json)
