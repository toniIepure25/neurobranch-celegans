# Matched C192 memory diagnostics

The archived strict-transfer MSE is **0.21269885** for multiscale C192 and **0.22237197** for raw C48, a 4.35% relative reduction. Training-only normalization was reconstructed and checked against the archive. Target, forecast origin, animal ID and mask were matched exactly. All new fits used the same 1,088 training windows and 25,024 window/class rows. All had 19 nonconstant input features plus an intercept, shared across 23 classes, for 320 forecast coefficients across H16.

| Bank | Ridge 1 evaluation MSE | Ridge 10 evaluation MSE |
|---|---:|---:|
| Last 19 consecutive lag deviations | 0.234167 | 0.234166 |
| C48 multiscale plus five short averages | 0.225492 | 0.225481 |
| C192 multiscale | 0.212700 | 0.212699 |
| C192 evenly spaced lags 10–190 | 0.212243 | 0.212241 |

C192 lowers MSE by **5.67%** relative to the feature- and penalty-matched C48 bank at ridge 10. The six-animal paired bootstrap interval is **4.17–6.73%**, with leave-one-animal-out results **5.30–6.28%**. The C192 benefit survives equal input count, equal coefficients and either penalty. The evenly spaced C192 bank also scored slightly lower on validation (0.25918 versus 0.26036) and is retained as a secondary long-support control. The original freeze specified a complementary long-support control and did not list its exact ten-frame spacing. The primary matched comparison was fully specified. Preserve the archived C192 multiscale expert for the prespecified biological runs and compare both long-memory candidates if independent material becomes available.

All compared new means are direct H16. Archived strict raw C48 has 48 columns including the zero last-reference column and 784 nominal coefficients including intercepts. The archived V15 recursive AR24 fit has 575 coefficients in 23 class-specific one-step regressions and a larger eligible transition budget (20,096 across 16 training recordings). That benchmark also differs in normalization. A direct-versus-recursive effect remains unresolved. Previous V14 Prediction Score refers to different arrays and scaling. [Raw metrics and per-animal scores](raw/memory/memory_results.json) · [Initial APA handoff lineage](../00-recovery/CURRENT_STATE_AND_HISTORY.md)
