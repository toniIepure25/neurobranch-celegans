# Data and forecast contracts

Copper records are sourced from the fixed CC0 deposit, with one observed animal per recording and a NeuroPAL-informed 23-class assay. The code uses raw calcium traces and within-class averages. Use the ordered training, validation and evaluation recording lists in the current performance matrix. All evaluated target elements are finite; raw archives save the Boolean target masks. The common-origin formula in zero-based frames is `320 + origin + horizon_offset`, with origins 192 through 1264 by 16. H5 factorials use the first five H16 target frames.

Prefix analysis estimates per-recording scale from observations before the forecasting segment. Strict analysis estimates center and scale on the 16 training recordings only. Those target units are different and MSE needs its matching units and reference. The synthetic designs use independent generated recordings, fixed split seeds, known conditional distributions and full observation masks. The `oracle`, `scale` and `rho` arrays are ground truth for generating the joint synthetic law, unavailable to the fitted point gate at prediction time.

The data-source manifest and reproducibility registry contain hashes and source IDs. Derived records remain in the local archive. [Copper Boundary publication and data](https://doi.org/10.5061/dryad.w9ghx3g4v)
