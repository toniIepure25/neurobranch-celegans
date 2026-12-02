"""Second correction to the M18 ridge selection: solve on the real 1-step targets."""

from __future__ import annotations

from pathlib import Path

path = Path("src/neurobranch/v2/models_extra.py")
text = path.read_text(encoding="utf-8")

old = """        _, y_val = self._design(sequences, 1, stride)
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
        self.ridge = best_ridge"""

new = """        _, y_all = self._design(sequences, 1, stride)
        y_all = y_all[:n_rows]
        best_ridge, best_err = float(self.ridge), np.inf
        for candidate in (0.01, 0.1, 1.0, 10.0):
            try:
                w = np.linalg.solve(base[np.ix_(tr, tr)] + candidate * np.eye(tr.size), y_all[tr])
            except np.linalg.LinAlgError:
                continue
            pred = base[np.ix_(va, tr)] @ w
            err = float(np.mean((pred - y_all[va]) ** 2))
            if err < best_err:
                best_ridge, best_err = candidate, err
        self.ridge = best_ridge"""

assert old in text
path.write_text(text.replace(old, new, 1), encoding="utf-8")
print("ok")
