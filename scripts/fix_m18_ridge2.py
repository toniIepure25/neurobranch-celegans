"""Correct the M18 internal ridge selection (use a real validation target)."""

from __future__ import annotations

from pathlib import Path

path = Path("src/neurobranch/v2/models_extra.py")
text = path.read_text(encoding="utf-8")

start = text.index("        base = np.exp(-gamma * d2)")
end = text.index("        kernel = base + self.ridge * np.eye(n_rows)")
new = """        base = np.exp(-gamma * d2)
        # internal validation split for the ridge penalty (the held-out animal is never used)
        n_rows = xs.shape[0]
        cut = max(int(0.8 * n_rows), 1)
        tr, va = np.arange(cut), np.arange(cut, n_rows)
        _, y_val = self._design(sequences, 1, stride)
        y_val = y_val[:n_rows][va]
        best_ridge, best_err = float(self.ridge), np.inf
        for candidate in (0.01, 0.1, 1.0, 10.0):
            try:
                alpha = np.linalg.solve(base[np.ix_(tr, tr)] + candidate * np.eye(tr.size), base[np.ix_(tr, va)])
            except np.linalg.LinAlgError:
                continue
            pred = base[np.ix_(va, tr)] @ alpha
            err = float(np.mean((pred - y_val) ** 2))
            if err < best_err:
                best_ridge, best_err = candidate, err
        self.ridge = best_ridge
"""
text = text[:start] + new + text[end:]
path.write_text(text, encoding="utf-8")
print("M18 selection corrected")
