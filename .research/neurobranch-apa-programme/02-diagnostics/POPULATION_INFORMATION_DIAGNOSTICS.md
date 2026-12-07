# Aligned population forecasts and routing

The neighbor and global summaries augment a fixed local future trajectory with a cross-fitted ridge correction, excluding the target class from the population mean features. Correlated neighbors use only 16 training recordings. The random-group and causal 12-frame delay controls match the number of derived features. The six evaluation animals were already used in development of the programme.

| Forecast | MSE | Improvement versus local |
|---|---:|---:|
| Protected local | 0.950399 | — |
| Aligned neighbors | 0.952921 | −0.265% |
| Aligned global | 0.955184 | −0.503% |
| Random neighbors | 0.954350 | −0.416% |
| Delayed global | 0.957276 | −0.724% |
| Fixed mixture | 0.947775 | +0.276% |
| Random gate | 0.951512 | −0.117% |
| Learned gate | 0.947882 | +0.265% |
| Realized-loss oracle | 0.886550 | +6.718% |

Validation chose local as the best static expert and aligned neighbors as the augmentation. The learned gate used the augmented expert for 6.60% of origin/class pairs and trailed the fixed mixture. The descriptive paired-bootstrap interval for the learned gain is [0.098%, 0.417%] across the six reused recordings. These rows have correlated endpoints and no multiplicity adjustment. The hindsight rule saw future target errors. Its extra apparent gain does not imply a learnable context signal. Neither static augmentation met the 2% materiality threshold or both control comparisons.

[Per-recording results](raw/copper_results.json) · [Atlas and paired sensitivity](raw/ATLAS_RAW_RESULTS.json)
