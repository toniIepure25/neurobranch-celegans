"""Refit M18 on persistence residuals so shrinkage degrades to persistence, not to the mean.

A kernel ridge on absolute values shrinks towards the training mean (which is ~0 for z-scored
traces) and is therefore much worse than persistence. Regressing the *change* over the horizon
makes the null hypothesis (zero correction) equal to persistence, so the nonlinear model can
only help.
"""

from __future__ import annotations

from pathlib import Path

path = Path("src/neurobranch/v2/models_extra.py")
text = path.read_text(encoding="utf-8")

# 1. design: return deltas instead of absolute targets
old_design = """    def _design(self, seqs, horizon: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        L = int(self.lookback)
        for arr in seqs:
            arr = np.asarray(arr, dtype=np.float64)
            for t in range(L, arr.shape[0] - int(horizon) + 1, stride):
                xs.append(arr[t - L : t].reshape(-1))
                ys.append(arr[t - 1 + int(horizon)])
        return np.stack(xs), np.stack(ys)"""
new_design = """    def _design(self, seqs, horizon: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
        \"\"\"Window features and the *change* from the last observation to t-1+horizon.\"\"\"
        xs, ys = [], []
        L = int(self.lookback)
        for arr in seqs:
            arr = np.asarray(arr, dtype=np.float64)
            for t in range(L, arr.shape[0] - int(horizon) + 1, stride):
                xs.append(arr[t - L : t].reshape(-1))
                ys.append(arr[t - 1 + int(horizon)] - arr[t - 1])
        return np.stack(xs), np.stack(ys)"""
assert old_design in text
text = text.replace(old_design, new_design, 1)

# 2. predict: add the change back to the last observation
old_pred = """        d2 = np.maximum(sq1[:, None] + sq2[None, :] - 2 * xs @ self._x.T, 0.0)
        mean = np.exp(-self._gamma * d2) @ self._alpha[horizon]
        return mean.astype(np.float32), np.full_like(mean, self._sigma[horizon], dtype=np.float32)"""
new_pred = """        d2 = np.maximum(sq1[:, None] + sq2[None, :] - 2 * xs @ self._x.T, 0.0)
        delta = np.exp(-self._gamma * d2) @ self._alpha[horizon]
        mean = past[:, -1, :] + delta
        return mean.astype(np.float32), np.full_like(mean, self._sigma[horizon], dtype=np.float32)"""
assert old_pred in text
text = text.replace(old_pred, new_pred, 1)
path.write_text(text, encoding="utf-8")
print("M18 now models persistence residuals")
