"""Select the M18 ridge penalty and its noise scale by internal validation CRPS.

Training-residual sigma is optimistic (the model interpolates its own training rows), which
made M18 overconfident and worse than persistence. Both the penalty and the per-horizon sigma
are now taken from a held-out 20 % block of the training windows.
"""

from __future__ import annotations

from pathlib import Path

path = Path("src/neurobranch/v2/models_extra.py")
text = path.read_text(encoding="utf-8")

start = text.index("        base = np.exp(-gamma * d2)")
end = text.index("        return self\n\n    def predict(self, past, horizon):\n        L = int(self.lookback)")
new = """        base = np.exp(-gamma * d2)
        # internal validation block for the penalty and the noise scale
        n_rows = xs.shape[0]
        cut = max(int(0.8 * n_rows), 1)
        tr, va = np.arange(cut), np.arange(cut, n_rows)
        targets = {}
        for h in horizons:
            _, y = self._design(sequences, h, stride)
            targets[h] = y[:n_rows]

        def _holdout(candidate: float) -> tuple[float, dict]:
            k_tt = base[np.ix_(tr, tr)] + candidate * np.eye(tr.size)
            k_vt = base[np.ix_(va, tr)]
            total, sigmas = 0.0, {}
            for h in horizons:
                w = np.linalg.solve(k_tt, targets[h][tr])
                pred = k_vt @ w
                resid = targets[h][va] - pred
                sigma = float(np.sqrt(np.mean(resid**2)) + 1e-6)
                sigmas[h] = sigma
                z = resid / sigma
                # Gaussian CRPS up to a constant: sigma * (z*(2Phi(z)-1) + 2phi(z) - 1/sqrt(pi))
                from math import erf, exp, pi, sqrt

                phi = np.exp(-0.5 * z**2) / sqrt(2 * pi)
                Phi = 0.5 * (1.0 + np.vectorize(erf)(z / sqrt(2)))
                total += float(np.mean(sigma * (z * (2 * Phi - 1) + 2 * phi - 1 / sqrt(pi))))
            return total, sigmas

        best = (float("inf"), float(self.ridge), {})
        for candidate in (0.01, 0.1, 1.0, 10.0):
            try:
                score, sigmas = _holdout(candidate)
            except np.linalg.LinAlgError:
                continue
            if score < best[0]:
                best = (score, candidate, sigmas)
        self.ridge = best[1]
        self._sigma = dict(best[2])
        kernel = base + self.ridge * np.eye(n_rows)
        self._alpha = {}
        for h in horizons:
            self._alpha[h] = np.linalg.solve(kernel, targets[h])
"""
text = text[:start] + new + text[end:]
path.write_text(text, encoding="utf-8")
print("M18 rewritten")
