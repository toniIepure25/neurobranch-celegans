"""Fix the M16 rollout broadcasting bug."""

from __future__ import annotations

from pathlib import Path

path = Path("src/neurobranch/v2/models_extra.py")
text = path.read_text(encoding="utf-8")

text = text.replace(
    "                    pred = self._rollout(arr[t - 2 : t], int(h))[:, -1]",
    "                    pred = self._rollout(arr[t - 2 : t][None, ...], int(h))[:, -1]",
)
text = text.replace(
    """        x1 = np.array(last2[:, 1], dtype=np.float64)
        x2 = np.array(last2[:, 0], dtype=np.float64)""",
    """        x1 = np.array(last2[:, 1, :], dtype=np.float64)
        x2 = np.array(last2[:, 0, :], dtype=np.float64)""",
)
path.write_text(text, encoding="utf-8")
print("fixed")
