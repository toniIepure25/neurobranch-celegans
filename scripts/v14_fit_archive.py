"""Fit and archive V14 deterministic model parameters for exact replay."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from neurobranch.v14 import AR3, RidgeNLinear, TorchMLP, VAR1, load_split, windows

OUT = Path(r"D:\ComputaCenter\NeuroBranch\.research\neurobranch-v14\raw")
OUT.mkdir(parents=True, exist_ok=True)


def main():
    t0 = time.time(); s = load_split(2027); tr = windows(s, s.train, 48, 16, stride=16)
    e1 = RidgeNLinear().fit(tr)
    e2 = TorchMLP(hidden=64, epochs=50, seed=20261206).fit(tr)
    ar = AR3().fit(tr, s)
    var = VAR1().fit(tr, s)
    coef = np.array([m[0] for m in ar.models]); mu = np.array([m[1] for m in ar.models])
    sd = np.array([m[2] for m in ar.models]); bias = np.array([m[3] for m in ar.models])
    np.savez_compressed(OUT / "fitted_models.npz",
                        e1_W=e1.W, e1_xm=e1.xm, e1_xs=e1.xs, e1_ym=e1.ym,
                        ar_coef=coef, ar_mu=mu, ar_sd=sd, ar_bias=bias,
                        var_W=var.W, var_xm=var.xm, var_xs=var.xs, var_ym=var.ym)
    torch.save(e2.net.state_dict(), OUT / "e2_mlp_state.pt")
    (OUT / "training_config.json").write_text(json.dumps({
        "split_seed": 2027, "context": 48, "horizon": 16, "stride": 16,
        "train_recordings": s.train, "val_recordings": s.val, "test_recordings": s.test,
        "E1": {"alpha": 1.0, "params": e1.params, "features": "context minus last", "target": "future minus last"},
        "E2": {"hidden": 64, "epochs": 50, "seed": 20261206, "lr": 0.001, "optimizer": "Adam",
                "activation": "ReLU", "target": "future minus last", "params": e2.params},
        "N1": {"alpha": 100.0, "params": ar.params, "recursive": True},
        "N3": {"alpha": 1000.0, "params": var.params, "stabilized_spectral_radius": "<0.99"},
        "runtime_seconds": time.time() - t0,
    }, indent=2), encoding="utf-8")
    print("saved", time.time() - t0)


if __name__ == "__main__":
    main()
