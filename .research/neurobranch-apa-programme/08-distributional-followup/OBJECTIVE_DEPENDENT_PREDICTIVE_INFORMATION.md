# Objective-dependent predictive information

Let \(L \subseteq F\) be sigma fields for the information available before predicting the time-major target vector \(Y\). The extra information can be a measurement value, an availability pattern, or a context variable, according to the stated information contract.

For square-integrable \(Y\), write \(m_A=E[Y\mid A]\). Conditional expectation is the orthogonal projection in \(L^2\), so

\[
E\|Y-m_L\|^2 - E\|Y-m_F\|^2
=E\|m_F-m_L\|^2.
\]

The cross term vanishes because \(Y-m_F\) is orthogonal to the \(F\)-measurable difference of conditional means. This gain is nonnegative. It can be zero when the entire conditional law changes.

For log loss assume regular conditional laws with densities under common dominating measures and finite relevant log-score differences. Strict propriety gives the optimum \(p_A=p(Y\mid A)\). Its gain is

\[
E\log\frac{p(Y\mid F)}{p(Y\mid L)}= I(Y;F\mid L).
\]

Applying the same result to each coordinate gives a separate gain \(I(Y_j;F\mid L)\). Marginal CRPS and coordinate-wise log scores depend only on coordinate laws. A proper joint score such as Energy can detect changes of the full joint law, although the effect size and finite ensemble precision depend on the alternative. Pair-set variograms measure selected moments of pairwise differences. They can miss differences outside those moments. [Proper scoring rules](https://doi.org/10.1198/016214506000001437) · [Variogram scoring](https://doi.org/10.1175/MWR-D-14-00269.1)

For a partition \(\mathcal B\) of coordinates, define conditional block total correlation as \(TC_{\mathcal B}(Y\mid A)=E\log[p_A(Y)/\prod_{B\in\mathcal B}p_A(Y_B)]\). Under finite terms,

\[
I(Y;F\mid L)=\sum_{B\in\mathcal B} I(Y_B;F\mid L)
+ TC_{\mathcal B}(Y\mid F)-TC_{\mathcal B}(Y\mid L).
\]

The identity follows by inserting the products of block densities into the ratio and taking expectations. The singleton version separates marginal log-score gain from a dependence contrast. Partitioning by horizon leaves a cross-horizon contrast after marginalizing complete instantaneous populations. Partitioning by unit leaves a cross-unit contrast after preserving each unit's temporal law. The two contrasts use different blocks and cannot generally be added without overlap.

Each \(TC\) is an expected conditional KL to a product of the corresponding block marginals. The difference of two nonnegative terms can have either sign. For continuous conditional laws, it can also be expressed as a difference of expected log conditional copula densities at **different** probability-integral transforms under \(F\) and \(L\). The fixed-rank copula KL is a different estimand.
