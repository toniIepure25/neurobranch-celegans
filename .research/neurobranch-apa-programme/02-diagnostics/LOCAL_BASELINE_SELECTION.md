# Local forecasting and temporal memory

The phenotype is class-averaged fluorescence at common H16 origins across all context lengths. Frozen E1's common-origin MSE is 0.950399. A C48 refit using just the common training windows scores 0.950403, a check that truncating the training origin grid has little impact in this specification.

| Model | Validation MSE | Exploratory evaluation MSE |
|---|---:|---:|
| Persistence | 1.199833 | 1.205896 |
| Raw C12 | 1.069590 | 1.024964 |
| Raw C24 | 1.029064 | 0.975556 |
| Raw C48 refit | 1.003970 | 0.950403 |
| Raw C96 | 0.991282 | 0.932904 |
| Raw C192 | 0.993936 | 0.929168 |
| Multiscale C192 | 0.973996 | 0.918376 |

Raw-memory comparison holds the ridge family and training sample count fixed. Moving from C12 to C96 yields a monotone within-study validation and evaluation improvement. C192 raw reverses the validation trend slightly. The multiscale bank outperforms raw C192 on both sets. It compresses the lag basis and uses a different ridge strength, so that comparison does not isolate a mechanism. The frozen V14 model remains the protected expert for the prespecified population experiment. The C192 family is the next independent validation candidate. V15 had already observed a related benefit on the same recordings.

[Raw point results](raw/copper_results.json) · [Frozen protocol](../EXPERIMENT_PROTOCOLS/APA_COPPER_01.md)
