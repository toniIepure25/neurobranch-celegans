"""Decompose the nonstationarity diagnostic into within- and between-recording parts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from neurobranch.metric_audit.reconstruct import load_split

ROOT = Path(r"D:\ComputaCenter\NeuroBranch")
OUT = ROOT / ".research" / "neurobranch-v13-audit" / "raw"


def main():
    by, split, _ = load_split()
    train, test = split["train"], split["test"]
    tr = [by[t].Y[320:] for t in train]
    te = [by[t].Y[320:] for t in test]
    Xtr = np.vstack(tr)
    Xte = np.vstack(te)
    pooled_tr = float(np.mean(np.var(Xtr, axis=0, ddof=1)))
    pooled_te = float(np.mean(np.var(Xte, axis=0, ddof=1)))
    within_tr = float(np.mean([np.mean(np.var(x, axis=0, ddof=1)) for x in tr]))
    within_te = float(np.mean([np.mean(np.var(x, axis=0, ddof=1)) for x in te]))
    means_tr = np.array([x.mean(0) for x in tr])
    means_te = np.array([x.mean(0) for x in te])
    between_tr = float(np.mean(np.var(means_tr, axis=0, ddof=1)))
    between_te = float(np.mean(np.var(means_te, axis=0, ddof=1)))
    # Same-length 100-frame windows.
    tw = []
    for x in tr:
        for s in range(0, len(x) - 100 + 1, 100):
            tw.append(float(np.mean(np.var(x[s:s + 100], axis=0, ddof=1))))
    ew = [float(np.mean(np.var(x[100:200], axis=0, ddof=1))) for x in te]
    # Archived definition.
    archive = json.load(open(ROOT / ".research" / "neurobranch-v13" / "raw" / "nonstationarity.json"))
    out = {
        "train_pooled_variance": pooled_tr,
        "train_within_recording_variance": within_tr,
        "train_between_recording_mean_variance": between_tr,
        "train_100frame_window_mean_variance": float(np.mean(tw)),
        "train_100frame_window_median_variance": float(np.median(tw)),
        "test_pooled_variance": pooled_te,
        "test_within_recording_variance": within_te,
        "test_between_recording_mean_variance": between_te,
        "test_100frame_window_mean_variance": float(np.mean(ew)),
        "test_100frame_values": ew,
        "archived_train_variance": archive["train_mean_unit_variance"],
        "archived_test_variance": float(np.mean(ew)),
        "archived_ratio_test_over_train": float(np.mean(ew)) / archive["train_mean_unit_variance"],
        "archived_train_over_test": archive["train_mean_unit_variance"] / float(np.mean(ew)),
        "ratios": {
            "archive_test_over_train": float(np.mean(ew)) / archive["train_mean_unit_variance"],
            "archive_train_over_test": archive["train_mean_unit_variance"] / float(np.mean(ew)),
            "within_test_over_train": within_te / within_tr,
            "matched_100frame_test_over_train": float(np.mean(ew)) / float(np.mean(tw)),
            "matched_100frame_train_over_test": float(np.mean(tw)) / float(np.mean(ew)),
            "pooled_test_over_train": pooled_te / pooled_tr,
            "between_share_train": between_tr / pooled_tr,
            "between_share_test": between_te / pooled_te,
        },
        "block_variance_mean_by_recording": {},
        "note": ("The archived 0.219 is train pooled covariance divided by a test within-window variance. "
                 "The pooled training quantity includes between-recording mean differences; it is not the "
                 "same estimand as a within-recording variance."),
    }
    for name, blocks in archive["blocks"].items():
        out["block_variance_mean_by_recording"][name] = float(np.mean([b["mean_unit_variance"] for b in blocks]))
    out["block_variance_grand_mean"] = float(np.mean(list(out["block_variance_mean_by_recording"].values())))
    Out = OUT / "nonstationarity_decomposition.json"
    Out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
