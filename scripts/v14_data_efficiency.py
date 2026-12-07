"""Limited training-data fraction comparison for E1 and E2 at C=48 H=16."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from neurobranch.evaluation_final import mse, prediction_score
from neurobranch.v14 import Persistence, RidgeNLinear, TorchMLP, load_split, windows

OUT = Path(r"D:\ComputaCenter\NeuroBranch\.research\neurobranch-v14\raw")


def subset(w, n):
    idx = np.linspace(0, len(w.x) - 1, n).round().astype(int)
    from neurobranch.v14.data import Windows
    return Windows(w.x[idx], w.y[idx], w.origins[idx], w.recordings[idx])


def main():
    s = load_split(2027); tr = windows(s, s.train, 48, 16, stride=16); te = windows(s, s.test, 48, 16, stride=16)
    ref = Persistence().predict(te); out = {"fractions": {}, "notes": ["Subsampling is over training windows, not recordings.",
                                                                         "E2 training is stochastic; one seed, descriptive."]}
    for frac in (0.25, 0.5, 1.0):
        sub = subset(tr, max(64, int(len(tr.x) * frac)))
        row = {"n_train_windows": len(sub.x)}
        for name, model in (("E1_nlinear", RidgeNLinear()), ("E2_mlp", TorchMLP(hidden=64, epochs=50, seed=20261206))):
            t = time.time(); model.fit(sub); p = model.predict(te)
            row[name] = {"mse": mse(p, te.y), "prediction_score": prediction_score(p, te.y, ref),
                         "params": int(model.params), "seconds": time.time() - t}
        out["fractions"][str(frac)] = row
    (OUT / "data_efficiency.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
