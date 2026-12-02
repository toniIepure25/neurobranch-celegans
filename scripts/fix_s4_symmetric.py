"""Second S4 repair: keep the spectral radius and the structure, tame the non-normality properly.

The 2-norm cap rescaled the operator to ~1e-9 (the sparse component was extremely non-normal),
which made S4 almost memoryless -- as wrong as the original blow-up. The fix is to make the sparse
component symmetric, so the operator is mildly non-normal by construction and the radius-0.9
rescaling is meaningful.
"""

from __future__ import annotations

from pathlib import Path

path = Path("src/neurobranch/v2/synth.py")
text = path.read_text(encoding="utf-8")

old = """    S = _stable_matrix(n, 0.5, rng, sparsity=0.1)
    A = 0.5 * (U @ V) + 0.4 * S
    A = A * (0.9 / max(np.max(np.abs(np.linalg.eigvals(A))), 1e-9))
    # a highly non-normal operator can still have huge transient growth; cap the 2-norm so the
    # generated series stay numerically sane while the low-rank + sparse structure is preserved
    norm2 = float(np.linalg.norm(A, 2))
    if norm2 > 1.5:
        A = A * (1.5 / norm2)"""
new = """    S = _stable_matrix(n, 0.5, rng, sparsity=0.1)
    S = 0.5 * (S + S.T)  # symmetric sparse part: keeps the structure, avoids transient blow-up
    A = 0.5 * (U @ V) + 0.4 * S
    A = A * (0.9 / max(np.max(np.abs(np.linalg.eigvals(A))), 1e-9))"""
assert old in text
text = text.replace(old, new, 1)
path.write_text(text, encoding="utf-8")
print("S4 repaired (symmetric sparse part)")
