"""Render prespecified distributional score contrasts from the raw Copper atlas."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render(source, dest):
    doc = json.loads(source.read_text(encoding="utf-8"))
    atlas = doc["atlas"]
    fig, grid = plt.subplots(2, 3, figsize=(13.6, 8), layout="constrained")
    for ax, values, title in (
        (grid[0, 0], atlas["M1V0D0"]["mse_horizon_by_class"], "Population mean: MSE gain"),
        (grid[0, 1], atlas["M0V1D0"]["crps_horizon_by_class"], "Population scale: CRPS gain"),
    ):
        a = np.asarray(values).T
        scale = np.abs(a).max()
        im = ax.imshow(a, cmap="RdBu", vmin=-scale, vmax=scale, aspect="auto")
        ax.set(yticks=np.arange(8), yticklabels=doc["targets"], xticks=np.arange(4), xticklabels=range(1, 5),
               xlabel="Horizon (frames)", title=title)
        fig.colorbar(im, ax=ax, shrink=.7)
    colors = ("#2d6e8f", "#9d7773", "#5a8b71")
    for name, display, color in zip(("M0V0D1", "own_activity_D", "irrelevant_D"),
                                    ("Auxiliary state", "Own state", "Irrelevant state"), colors):
        grid[0, 2].plot(range(1, 5), atlas[name]["projected_horizon_nll_gain"], "-o", label=display, color=color)
    grid[0, 2].set(xlabel="Horizon (frames)", ylabel="Projected NLL gain (nats)", title="Dependence by horizon",
                   xticks=range(1, 5))
    grid[0, 2].legend(fontsize=8, loc="best")
    for name, display, color in zip(("ranked", "random", "ranked_mcar"), ("Ranked", "Random", "Ranked, MCAR"), colors):
        gain = [0] + [atlas[f"budget_{name}_{k}"]["joint_nll_gain"] for k in (4, 8, 15)]
        grid[1, 0].plot((0, 4, 8, 15), gain, "-o", label=display, color=color)
    grid[1, 0].set(xlabel="Auxiliary channels requested", ylabel="Joint NLL gain (nats)", title="Budget and missingness",
                   xticks=(0, 4, 8, 15))
    grid[1, 0].legend(fontsize=8, loc="best")
    regimes = atlas["M0V0D1"]["by_regime"]
    grid[1, 1].bar(["Lower activity", "Higher activity"], [regimes[k]["nll_gain"] for k in ("False", "True")],
                   color=["#b5776f", "#9d7773"])
    grid[1, 1].set(ylabel="Joint NLL gain (nats)", title="Dependence by inferred regime")
    candidates = ("M0V0D1", "own_activity_D", "irrelevant_D", "misaligned_D")
    vals = [atlas[name]["negative_transfer_recording_fraction"] for name in candidates]
    grid[1, 2].bar(["Auxiliary", "Own", "Irrelevant", "Delayed"], vals, color="#9d7773")
    grid[1, 2].set(ylim=(0, 1), ylabel="Fraction of evaluation animals", title="Dependence negative transfer")
    for panel in (grid[0, 2], grid[1, 0], grid[1, 1]):
        panel.axhline(0, color="#777777", linewidth=.7)
    fig.suptitle("Distributional Predictability Atlas | Copper Boundary, six previously used animals",
                 fontsize=15, fontweight="bold")
    fig.savefig(dest, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    render(args.source, args.out)


if __name__ == "__main__":
    main()
