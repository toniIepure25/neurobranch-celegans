# Finite gate policy family and bounded paired risk

Condition on independent development data and a fixed realized family of `m` policies. For recording `i` and gate `g`, average the clipped squared forecast loss plus acquisition cost over the recording. Compare it to the same recording's local loss average and call the difference `D_i(g)`. Squared loss is clipped at `B`; additionally charge at most `c` over the policy average. Thus `D_i(g) ∈ [−B, B+c]`.

On `n` IID calibration recordings, Hoeffding's inequality gives a one-sided upper bound for every fixed candidate. A union bound at level `alpha/m` yields, simultaneously with probability at least `1 − alpha`,

\[
\mathbb E[D(g)] \le \overline{D}_n(g) + (2B+c)\sqrt{\frac{\log(m/\alpha)}{2n}} .
\]

Select a candidate whose bound is at most a prespecified tolerance. If none qualify, choose the exactly identical local policy with difference zero. Because the bound is simultaneous it holds for the selected policy, including when two candidate gates coincide. The implementation uses five candidates, clipping at 4, a 0.015 acquisition charge, a 0.05 family error rate, 256 calibration recordings and tolerance zero. Window dependence within a recording is permitted by taking its average first, and the guarantee concerns a future recording drawn from the calibration distribution. [Learn then Test](https://arxiv.org/abs/2110.01052)

This is a standard finite-family risk-control argument. It does not bound conditional risk in every state, risk on a specific animal, unbounded squared loss, or risk after calibration shift. The shift test keeps the same gate and reverses the conditional mean contribution at evaluation. Report that failure as an assumption check.
