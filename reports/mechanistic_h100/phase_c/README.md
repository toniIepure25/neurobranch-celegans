# Phase C — existing optogenetic intervention analysis

This is a re-analysis of the Randi et al. (2023) optogenetic atlas, not a new
experiment. It does not establish causality for the NeuroBranch model.

## Inputs

- Randi atlas archive: `data/raw/randi2023/exported_data.tar.gz`
- SHA-256: `d6e7b3d93175b40b7ae17bde2182835e9c2144388142c522ee9be3832f6ce836`
- Coverage: 110 animals, 3,371 events, 237,639 rows, 259 stimulated neurons,
  305 recorded neurons.

## Command

```bash
PYTHONPATH=src python scripts/phase2a_optogenetic_benchmark.py --rebuild-table
```

## Headline

| Held-out unit | Model | MAE | Pearson r | Sign accuracy |
|---|---|---:|---:|---:|
| Animals | Connectome ridge | 5.842 | 0.129 | 0.546 |
| Animals | Global mean | 5.725 | 0.000 | 0.540 |
| Events | Connectome ridge | 6.111 | 0.148 | 0.542 |
| Events | Global mean | 6.111 | 0.000 | 0.538 |
| Targets | Connectome ridge | 5.745 | 0.102 | 0.548 |
| Targets | Global mean | 5.725 | 0.000 | 0.540 |

Repeated-stimulation reliability: median pairwise **r = 0.090**, IQR
**−0.126 to +0.297**, 63.2% positive (580 groups, 925 pairs).

There is a small rank correlation, but absolute error is not better than a global
mean and response reliability is low. This is not a causal validation.
