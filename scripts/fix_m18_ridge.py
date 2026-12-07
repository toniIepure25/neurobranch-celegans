"""Select the M18 ridge penalty by an internal validation split instead of a fixed value."""

from __future__ import annotations

from pathlib import Path

path = Path("src/neurobranch/v2/models_extra.py")
text = path.read_text(encoding="utf-8")

old = """        kernel = np.exp(-gamma * d2) + self.ridge * np.eye(xs.shape[0])
        self._alpha, self._sigma = {}, {}
        for h in horizons:
            _, y = self._design(sequences, h, stride)
            if y.shape[0] != xs.shape[0]:
                y = y[: xs.shape[0]]
            self._alpha[h] = np.linalg.solve(kernel, y)
            resid = y - np.exp(-gamma * d2) @ self._alpha[h]
            self._sigma[h] = float(np.sqrt(np.mean(resid**2)) + 1e-6)
        return self"""

new = """        base = np.exp(-gamma * d2)
        # internal validation split for the ridge penalty (the benchmark never sees the test fold)
        n_rows = xs.shape[0]
        cut = max(int(0.8 * n_rows), 1)
        tr, va = np.arange(cut), np.arange(cut, n_rows)
        best_ridge, best_err = float(self.ridge), np.inf
        for candidate in (0.01, 0.1, 1.0, 10.0):
            try:
                alpha = np.linalg.solve(base[np.ix_(tr, tr)] + candidate * np.eye(tr.size), base[np.ix_(tr, va)].T)
            except np.linalg.LinAlgError:
                continue
            pred = base[np.ix_(va, tr)] @ alpha
            err = float(np.mean((pred - base[np.ix_(va, va)]) ** 2))
            if err < best_err:
                best_ridge, best_err = candidate, err
        self.ridge = best_ridge
        kernel = base + self.ridge * np.eye(n_rows)
        self._alpha, self._sigma = {}, {}
        for h in horizons:
            _, y = self._design(sequences, h, stride)
            if y.shape[0] != n_rows:
                y = y[:n_rows]
            self._alpha[h] = np.linalg.solve(kernel, y)
            resid = y - base @ self._alpha[h]
            self._sigma[h] = float(np.sqrt(np.mean(resid**2)) + 1e-6)
        return self"""

assert old in text
path.write_text(text.replace(old, new, 1), encoding="utf-8")
print("M18 ridge selection added")
