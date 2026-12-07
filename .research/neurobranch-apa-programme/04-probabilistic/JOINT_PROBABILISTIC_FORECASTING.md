# Joint conditional trajectory laws

The H5 law covers one flattened 5×23 target array. Each origin's predictive law is determined by the saved mean, common covariance or mean-specific covariance, state and scale array. Cholesky draws preserve all temporal and population covariance supported by the model. The same 64 independent base Gaussian innovations are shared across arms for variance reduction in pairwise comparisons. Independent formula checks recalculate fair Energy by summing distinct pairs and joint NLL by a direct covariance solve.

Energy, CRPS, NLL, calibrated-width diagnostics, PIT and all pair-set variograms are reported in [the factorial results](raw/copper_laws.json). Diagonal and horizon-block comparisons are included in [the follow-on covariance fits](refit/copper_laws.json). Length-five conditioned trajectories do not supply a coherent long autonomous sequence. Missing coordinates and variable masks require a separately defined projected-law scoring protocol.
