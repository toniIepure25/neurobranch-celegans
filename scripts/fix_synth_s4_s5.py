"""Repair two degenerate synthetic systems found by self-audit.

* S5 (calcium) never produced a single spike: the rate was ``clip(A @ s[t-1], 0, 1)`` with
  ``s[0] = 0``, so the drive stayed zero forever and the "system" was i.i.d. noise
  (lag-1 R^2 = 0.004). Every S5 conclusion in round 1 is therefore void.
* S4 (low-rank + sparse) was rescaled to spectral radius 0.9 but stayed extremely non-normal,
  so its transient growth gave sequences with std ~1e5 -- the study was numerically meaningless
  and "operator recovery 0.000" was an artefact of a deterministic blow-up.

Both are fixed here: S5 gets a baseline drive and a random initial state; S4 additionally caps
the 2-norm so the transient cannot explode.
"""

from __future__ import annotations

from pathlib import Path

path = Path("src/neurobranch/v2/synth.py")
text = path.read_text(encoding="utf-8")

old_s4 = """    A = 0.5 * (U @ V) + 0.4 * S
    A = A * (0.9 / max(np.max(np.abs(np.linalg.eigvals(A))), 1e-9))"""
new_s4 = """    A = 0.5 * (U @ V) + 0.4 * S
    A = A * (0.9 / max(np.max(np.abs(np.linalg.eigvals(A))), 1e-9))
    # a highly non-normal operator can still have huge transient growth; cap the 2-norm so the
    # generated series stay numerically sane while the low-rank + sparse structure is preserved
    norm2 = float(np.linalg.norm(A, 2))
    if norm2 > 1.5:
        A = A * (1.5 / norm2)"""
assert old_s4 in text
text = text.replace(old_s4, new_s4, 1)

old_s5 = """    rng = np.random.default_rng(seed)
    A = _stable_matrix(n, 0.85, rng, sparsity=0.4)
    seqs, spikes_all = [], []
    for _ in range(animals):
        s = np.zeros((frames, n))
        for t in range(1, frames):
            drive = A @ s[t - 1]
            rate = np.maximum(drive, 0.0)
            s[t] = (rng.random(n) < np.clip(rate, 0, 1)).astype(float)"""
new_s5 = """    rng = np.random.default_rng(seed)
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
assert old_s5 in text
text = text.replace(old_s5, new_s5, 1)

path.write_text(text, encoding="utf-8")
print("synth systems repaired")
