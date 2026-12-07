# Exact counterexamples and scope

| Construction | Mean information | Marginal information | Joint information |
|---|---|---|---|
| \(Y_j = b_j Z + \epsilon_j\) with shared fair sign \(Z\) and independent Gaussian noises | \(\lVert b\rVert^2\) | Positive if a coordinate loading is nonzero | Positive, with a negative dependence contrast for at least two nonzero loadings. Given \(Z\) the coordinates are independent. Hiding \(Z\) induces dependence through their means. |
| \(Y_j\mid Z \sim N(0, \sigma_Z^2)\) with unequal scales | Zero | Positive | Positive. |
| Conditional bivariate normal with diagonal one and off-diagonal \(Z\rho\), \(0<\rho<1\) | Zero | Zero | Strictly positive. The local law is the equally weighted mixture of opposite-correlation Gaussians. Its covariance is identity and \(E[Y_1^2Y_2^2]=1+2\rho^2\). |
| Time-major covariance with diagonal blocks \(I\) and cross-blocks \(ZB,ZB^\top\), \(\lVert B\rVert_2<1\) | Zero | Zero, even for either full horizon's vector | Positive dependence gain across time. |

For the co-extreme case, choose between two Gaussian scale pairs at equal probability. With \(Z=0\), two units share the small or large scale. With \(Z=1\), one has small scale and the other large. Conditional means and covariances coincide, and each unit has the same two-component marginal mixture in both cases. If \(q_s,q_\ell\) are the small/large probabilities of \(|Y|>u\), then the difference in joint exceedance probabilities is \((q_s-q_\ell)^2/2>0\). This establishes a finite-threshold co-extreme difference. The fitted Gaussian D component cannot capture the difference in the population limit.

These are consequences of standard projection and information identities. Their use in the programme is to separate estimands, build negative controls, and identify the predictive laws and metrics that must differ for each hypothesis.
