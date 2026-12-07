# Published protocol alignment

| Reference | Comparison level | Verified outcome and reason |
|---|---|---|
| POCO Table 2, Flavell | D | Atanas NeuroPAL subset, 40 sessions, within-session chronological splits. Multi-session MLP 0.274 ± 0.004 and POCO 0.213 ± 0.030 Prediction Score, with four-seed 95% CIs. |
| POCO Table 2, Zimmer | D | Five animals, independent data source, multi-session POCO 0.364 ± 0.005 Prediction Score. |
| CAPT v3 Appendix E Table 14, Copper | C | Same source deposit, Pearson mean ± session SD. CAPT 0.2823 ± 0.1298, POCO 0.2161 ± 0.1070 and CalM 0.2075 ± 0.1142. CAPT uses transfer with target-session embedding adaptation and the original neuronal panel. |
| CalM author-preprint Table 2, Atanas | D | On held-in sessions POCO 0.1935 and CalM 0.1841. On held-out sessions POCO 0.1969 and CalM 0.1601. These are the paper's Pearson protocol and different biological data. |

[POCO v2](https://arxiv.org/html/2506.14957v2) · [CAPT v3](https://arxiv.org/html/2607.23258v3) · [CalM accepted author version](https://arxiv.org/html/2604.04958v3) · [CalM proceedings](https://proceedings.mlr.press/v306/xu26ci.html)

CAPT's Copper analysis uses all 27 recordings with 3,984 neurons, 20 nonoverlapping 80-frame pseudo-trials per recording and a nominal trial split of 70/15/15. Appendix A specifies causal EMA with split resets, training-only z-scoring and an equal-session Pearson reduction. Appendix B explicitly specifies C40/H24 for the POCO baseline. The applicable CAPT and CalM Copper-specific input/output spans, exact trial indices and undefined-correlation conventions have yet to be verified. The V14/V15 protocol uses a 23-class panel, recording-disjoint 16/5/6 allocation, and C48/H16 or other explicit context lengths. The matched APA transfer diagnostic keeps the panel and origin grid but freezes the normalization from group training only. [Copper Boundary deposit](https://datadryad.org/dataset/doi:10.5061/dryad.w9ghx3g4v)

Level A requires matching dataset, split, targets, information, metric and aggregation. Level B covers a matched independent protocol implementation with documented differences. Levels C/D describe incomparable published evidence as shown above. Level E covers unverified numbers or unsupported comparisons. The matrix contains no A/B external ranking.
