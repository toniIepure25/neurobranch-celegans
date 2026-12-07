# Predictive risk and information

Let `Y` be the future trajectory, `S` complete information, `F` observed population history, and `L` local target history plus permitted shared conditioning. Use sigma fields `L ⊆ F ⊆ S`. A modular history `M` may augment `L`. An abstraction `Z` is measurable with respect to `F` and need not contain `L`. Define `R*(A) = inf_f E[loss(Y,f(A))]`.

Under squared loss and a finite second moment, the infimum is achieved by the conditional mean. The tower property and orthogonality of `Y - E[Y|F]` to any square-integrable F-measurable vector imply

\[
R^*(L)-R^*(F)=\mathbb E\|\mathbb E[Y\mid F]-\mathbb E[Y\mid L]\|^2.
\]

Thus `R*(S) ≤ R*(F) ≤ R*(L)`. The observability loss is `R*(F)−R*(S)`, the locality loss is `R*(L)−R*(F)`, and abstraction loss is `R*(Z)−R*(F)`. Each is nonnegative under the stated inclusions. Estimation or approximation loss at `Z` is `R(f_Z)−R*(Z)`, also nonnegative for a fitted predictor viewed conditionally on independent training data. Adding and subtracting these risks gives

\[
R(f_Z)-R(f_L)=-L_{\mathrm{local}}+L_{\mathrm{abs}}+L_{\mathrm{est},Z}-L_{\mathrm{est},L}.
\]

The fit-dependent risk difference can be estimated on matched independent units from a specified population. Its latent Bayes terms require a known generative law, strong assumptions, or suitable controlled reference experiments.

Under log loss for regular conditional laws with common dominating measure and finite log risks, the optimal law at information `A` is `p(Y|A)` by nonnegativity of KL divergence. For nested fields the expected log likelihood ratio of the two optimal laws is `I(Y;F|L)`. Equality of conditional means can coexist with differing conditional variances, or with identical marginals and different joint dependence. A fair population bit can select two zero-mean Gaussians of unequal variance (S5), or select correlations +0.85 and −0.85 between otherwise identical Gaussian marginals (S6). Both preserve the conditional mean while changing the joint law.

An acquisition frontier minimizes `R*(A)+lambda C(A)` over admissible information sets. In the current synthetic study `C(A)` counts whether a population bit is accessed at an origin. This charges acquisition once even when the bit enters through a half mixture. Biological group size is an assay access proxy. Wall time, parameter count and statistical estimation error are separate quantities. A sufficient abstraction preserves the relevant conditional mean for squared loss or the full conditional law for log loss.
