"""Make M18 tolerant of a past window that differs from its training lookback."""

from __future__ import annotations

from pathlib import Path

path = Path("src/neurobranch/v2/models_extra.py")
text = path.read_text(encoding="utf-8")

old = """    def predict(self, past, horizon):
        L = int(self.lookback)
        x = np.asarray(past[:, -L:, :], dtype=np.float64).reshape(past.shape[0], -1)"""
new = """    def predict(self, past, horizon):
        L = int(self.lookback)
        past = np.asarray(past, dtype=np.float64)
        if past.shape[1] < L:  # pad on the left with the first available frame
            pad = np.repeat(past[:, :1, :], L - past.shape[1], axis=1)
            past = np.concatenate([pad, past], axis=1)
        x = past[:, -L:, :].reshape(past.shape[0], -1)"""
assert old in text
path.write_text(text.replace(old, new, 1), encoding="utf-8")
print("M18 patched")
