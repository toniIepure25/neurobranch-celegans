"""Plot class and activity-regime contrasts on a shared signed scale."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


def plot(atlas, path):
    keys = ("neighbor", "global", "random_group", "delayed_global")
    labels = ("Aligned neighbors", "Aligned global", "Random neighbors", "Delayed global")
    class_maps = [np.asarray(atlas["gain"][k]["class_by_horizon"]) for k in keys]
    vmax = max(np.abs(a).max() for a in class_maps)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    fig, grid = plt.subplots(2, 4, figsize=(13.5, 6.7), sharex=True, layout="constrained",
                             height_ratios=(6, 1))
    for i, (name, label) in enumerate(zip(keys, labels)):
        upper, lower = grid[:, i]
        heat = upper.imshow(class_maps[i], cmap="RdBu", norm=norm, aspect="auto")
        upper.set_title(label)
        upper.set_yticks(range(len(atlas["class_labels"])), atlas["class_labels"] if i == 0 else [])
        upper.tick_params(axis="y", labelsize=8, length=0)
        lower.imshow(atlas["gain"][name]["regime_by_horizon"], cmap="RdBu", norm=norm, aspect="auto")
        lower.set_yticks([0, 1], ["Low activity", "High activity"] if i == 0 else [])
        lower.tick_params(axis="y", labelsize=8, length=0)
        lower.set_xticks([0, 3, 7, 11, 15], [1, 4, 8, 12, 16])
        lower.set_xlabel("Forecast step")
    fig.colorbar(heat, ax=grid, shrink=.82, label="Local MSE minus comparator MSE")
    fig.suptitle("Copper Boundary | Population information diagnostics on six previously used recordings",
                 fontsize=14, fontweight="bold")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    plot(json.loads(args.atlas.read_text(encoding="utf-8")), args.out)


if __name__ == "__main__":
    main()
