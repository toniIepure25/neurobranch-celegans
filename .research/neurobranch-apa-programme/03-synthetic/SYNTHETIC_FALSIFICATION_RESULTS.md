# Controlled synthetic tests

The pod ran the frozen CPU-only suite for seven conditional distribution designs, with distinct development, calibration and evaluation seeds. Each synthetic evaluation setting has 1,024 independent recordings and 16 origins per recording. A binary Markov regime supplies pre-origin context. The experiment generates conditional forecast blocks and does not model continuous trajectories between origins.

| Setting | Certified point policy | Cost-adjusted clipped excess risk vs local | Oracle joint log-score gain |
|---|---|---:|---:|
| S0 local only | Local | 0 | 0 |
| S1 static population value | Always acquire | −3.4224 | 0.6931 |
| S3 regime-specific | Acquire in high state | −1.6919 | 0.3428 |
| S4 late-horizon value | Always acquire within the tested policy family | −1.7045 | 0.6931 |
| S5 variance only | Local | 0 | 0.6864 |
| S6 joint dependence only | Local | 0 | 0.6529 |
| S13 reversed mean coupling | Retains the S3 gate | **+0.1372** | 0.3428 under the shifted oracle |

S4's exact squared-risk gain by horizon is [0, 0, 5.76, 5.76]. The current gate incurs the acquisition once per forecast, and did not implement a per-horizon acquisition policy. In S5 and S6 the exact mean gain is zero. In S6 the individual marginal log-score gain is also exactly zero. The oracle log-score contrasts compare the correct conditional Gaussian to the equally weighted local mixture produced by hiding the bit. S13 exposes the certificate's failure under a changed calibration distribution. The bounded-risk and proper-score findings concern separate objectives.

A separate [acquisition experiment](SYNTHETIC_ACQUISITION_RESULTS.md) adds switching loadings, partial observation, missing channels and distractors. Unexecuted systems include delayed observations under realistic partial observability, coupled nonlinear oscillators, Lorenz-type systems and prolonged autonomous dynamics. S0 has no pre-origin gain, and S1 provides a case where a static expert is optimal. A fully independent synthetic confirmation suite would require multiple generator families and repeated disjoint evaluation seeds.

[Results and policy bounds](raw/synthetic_results.json) · [Frozen settings](../EXPERIMENT_PROTOCOLS/APA_SYNTHETIC_01.json)
