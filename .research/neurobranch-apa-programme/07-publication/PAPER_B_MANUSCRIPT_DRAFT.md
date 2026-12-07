# Risk-controlled adaptive predictive abstraction under partial observability

## Research question

When can a predictive system use a costly population observation to improve expected loss while protecting a strong local forecast?

## Related work and candidate contribution

CLOC already provides a protected channel-independent route with an exact zero-communication endpoint. LIFT and CCM establish adaptive use of other channels. Learn then Test supplies generic finite-family risk-control machinery. A contribution would require new evidence of reliable acquisition gains or an improved guarantee under explicit group dependence. [Nearest methods audit](../01-literature/NOVELTY_AND_NEAREST_METHODS.md)

## Methods and verified results

Formalize information fields and Bayes loss. In seven controlled synthetic designs compare the realized-loss oracle, correct distribution when population measurements are available, independently calibrated policies and local fallback. Distribution-only information can change the joint law while preserving means and even marginal distributions. The initial paired Hoeffding certificate succeeded under the given synthetic conditions and failed after the conditional mean sign reversed. Real calcium recordings supplied an exploratory negative test for adaptive mean and population variance.

## Pending results and reproducibility

Independent generator families, broader case acquisition/missingness, efficient comparisons against shared static and online baselines, and a matched biological benchmark remain pending. The [synthetic protocol](../EXPERIMENT_PROTOCOLS/APA_SYNTHETIC_01.json), [complete results](../03-synthetic/raw/synthetic_results.json) and verified arrays support independent computational replay. Manuscript submission would require a substantive distinction from nearest methods and a stronger generalization result.
