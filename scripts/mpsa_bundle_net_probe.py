"""Labelled equivalent adaptation of the BunDLe-Net objective on synthetic data.

Official objective (BunDLe-Net v5):
    gamma * E ||tau(X_{t+1}) - Yhat_{t+1}||^2 + (1 - gamma) * E l_B(B_{t+1}, q(tau(X_{t+1})))

This script implements the same structure with two documented deviations:
behaviour B is the continuous latent coordinate x[:, 0] (squared error instead
of cross-entropy), and tau is applied to a fixed observation window ending at
t+1 rather than to a learned per-step embedding without stop-gradient.

Compared models on identical windows (window = last 8 observation vectors):
  pca_ridge    PCA-16 + ridge (linear baseline; latent recovery from PCA scores)
  mlp_pred     MLP encoder trained only to predict tau(X_{t+1}) (dynamics only)
  sup_mlp      MLP encoder trained only on behaviour supervision
  bundle_g0.9  full objective, gamma = 0.9
  bundle_g0.5  full objective, gamma = 0.5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from neurobranch.mpsa.features import PCATransform
from neurobranch.mpsa.models import Ridge
from neurobranch.mpsa.synthetic import cohort

WINDOW = 8


class Encoder(nn.Module):
    def __init__(self, d_in, d_z=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 64), nn.Tanh(), nn.Linear(64, d_z))

    def forward(self, x):
        return self.net(x)


def windows(systems):
    """Return window_t, window_{t+1}, true latent at t+1, behaviour at t+1."""
    wt, wn, zt, bt = [], [], [], []
    for s in systems:
        y = s["y"]
        for i in range(WINDOW - 1, len(y) - 1):
            wt.append(y[i - WINDOW + 1 : i + 1].ravel())
            wn.append(y[i - WINDOW + 2 : i + 2].ravel())
            zt.append(s["x"][i + 1])
            bt.append(s["x"][i + 1, 0])
    return (np.asarray(wt, dtype=np.float32), np.asarray(wn, dtype=np.float32),
            np.asarray(zt, dtype=np.float32), np.asarray(bt, dtype=np.float32))


def train_mlp(wt, wn, bt, mode, gamma, epochs=250, seed=0, d_z=16):
    torch.manual_seed(seed)
    enc = Encoder(wt.shape[1], d_z)
    dyn = nn.Linear(d_z, d_z)
    beh = nn.Linear(d_z, 1)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dyn.parameters()) + list(beh.parameters()), lr=1e-3)
    x = torch.tensor(wt)
    xn = torch.tensor(wn)
    b = torch.tensor(bt).unsqueeze(1)
    for _ in range(epochs):
        opt.zero_grad()
        z = enc(x)
        loss = torch.zeros(())
        if mode in ("dyn", "bundle"):
            loss = loss + gamma * ((dyn(z) - enc(xn)) ** 2).mean()
        if mode in ("beh", "bundle"):
            loss = loss + (1 - gamma) * ((beh(z) - b) ** 2).mean()
        loss.backward()
        opt.step()
    return enc, dyn, beh


def latent_r2(z, z_true):
    a = np.concatenate([z, np.ones((len(z), 1))], axis=1)
    coef, *_ = np.linalg.lstsq(a, z_true, rcond=None)
    pred = a @ coef
    return float(1 - ((z_true - pred) ** 2).sum() / ((z_true - z_true.mean(0)) ** 2).sum())


def beh_r2(pred, true):
    return float(1 - ((true - pred) ** 2).sum() / ((true - true.mean()) ** 2).sum())


def run(kind, seed):
    p = 3 if kind == "markov" else 12
    systems = cohort(kind, n_subjects=6, n_steps=1200, seed=seed, d=3, p=p)
    wt, wn, zt, bt = windows(systems[:4])
    we, wne, ze, be = windows(systems[4:])
    out = {}
    pca = PCATransform(16).fit(wt)
    out["pca_ridge"] = {"latent_r2": latent_r2(pca.transform(we), ze)}
    for name, mode, gamma in (("mlp_pred", "dyn", 1.0), ("sup_mlp", "beh", 0.0), ("bundle_g0.9", "bundle", 0.9), ("bundle_g0.5", "bundle", 0.5)):
        enc, dyn, beh = train_mlp(wt, wn, bt, mode, gamma, seed=seed)
        with torch.no_grad():
            z = enc(torch.tensor(we)).numpy()
            pred_b = beh(torch.tensor(z)).squeeze(1).numpy()
        out[name] = {"latent_r2": latent_r2(z, ze), "behaviour_r2": beh_r2(pred_b, be)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    record = {}
    for kind in ("linear", "markov"):
        record[kind] = {}
        for seed in (20261207, 7, 99):
            record[kind][str(seed)] = run(kind, seed)
            print(kind, seed, {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in record[kind][str(seed)].items()})
    Path(args.out).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
