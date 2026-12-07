# Risk-control implementation contract

Estimate population-value coefficients only on development recordings. Gate candidates are constant always, high regime, low regime, a half mixture, and a fitted state gate. Calibration computes paired recording-level mean differences versus protected local using clipped squared errors plus acquisition cost. Certify the smallest upper bound below the zero tolerance, with exact local fallback if none pass.

The raw archive includes coefficients, candidate calibration risk vectors, selected actions, predictions and analytic reference-law inputs. The certificate is conditional on the assumptions in [Theoretical results](THEORETICAL_RESULTS.md). The Copper routing experiment lacks the sample and separation required by this method and carries no certificate.
