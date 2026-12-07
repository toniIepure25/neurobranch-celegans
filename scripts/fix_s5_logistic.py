"""Redesign S5 as a standard Bernoulli-logistic point process seen through a calcium kernel.

The previous S5 rate was ``b + max(A s, 0)``. That rectification puts ~50 % of the samples on a
kink, so *no* linear or GLM estimator can recover ``A`` from it in a well-posed way -- and my
first two attempts at the observation model failed for that reason, not because the model was
wrong. A Bernoulli-logistic link is the standard point-process model and makes the inverse
problem well posed for a correctly specified GLM.
"""

from __future__ import annotations

from pathlib import Path

path = Path("src/neurobranch/v2/synth.py")
text = path.read_text(encoding="utf-8")

old = """    rng = np.random.default_rng(seed)
    A = _stable_matrix(n, 0.90, rng, sparsity=0.4)
    seqs, spikes_all = [], []
    baseline = 0.08  # without a drive the process never leaves the zero state
    for _ in range(animals):
        s = np.zeros((frames, n))
        s[0] = (rng.random(n) < baseline).astype(float)
        for t in range(1, frames):
            drive = A @ s[t - 1]
            rate = baseline + np.maximum(drive, 0.0)
            s[t] = (rng.random(n) < np.clip(rate, 0.0, 1.0)).astype(float)"""
new = """    rng = np.random.default_rng(seed)
    A = _stable_matrix(n, 0.90, rng, sparsity=0.4)
    seqs, spikes_all = [], []
    baseline = -2.2  # keeps the logistic rate in a physiological 0.03-0.35 range
    for _ in range(animals):
        s = np.zeros((frames, n))
        s[0] = (rng.random(n) < 0.1).astype(float)
        for t in range(1, frames):
            drive = A @ s[t - 1] + baseline
            rate = 1.0 / (1.0 + np.exp(-drive))  # Bernoulli-logistic point process
            s[t] = (rng.random(n) < rate).astype(float)"""
assert old in text
text = text.replace(old, new, 1)
text = text.replace(
    'return System("S5-calcium", seqs, {"A": A, "tau": tau, "spikes": spikes_all}, "calcium convolution; tests whether an observation model is needed")',
    'return System(\n        "S5-calcium",\n        seqs,\n        {"A": A, "tau": tau, "spikes": spikes_all, "link": "bernoulli-logistic", "baseline": baseline},\n        "Bernoulli-logistic spiking dynamics observed through a causal exponential kernel",\n    )',
)
path.write_text(text, encoding="utf-8")
print("S5 redesigned")
