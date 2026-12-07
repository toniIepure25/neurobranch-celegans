"""Data layer for NeuroBranch V2.

Differences from the V1 experiment layer, each of which fixes a documented weakness:

* **No imputation by default.** The V1 panel zero-filled ~12.6 % of the training
  matrix. V2 offers a *strict* panel (labels present in every animal of the fold) as
  the primary configuration, and keeps the filled panel only as a sensitivity arm.
* **Non-overlapping evaluation windows.** V1 used stride 8 with a span of 25 frames,
  inflating the nominal sample size by 3.1x. V2 evaluates on windows separated by
  ``lookback + max_horizon``.
* **Recording identity is explicit.** The export has no animal IDs, so each recording
  is treated as an animal and same-day recordings are also exposed as a ``day`` group
  for cluster-robust sensitivity analysis.
* **Train-only statistics.** Means/stds are fitted on training animals and applied to
  the held-out animal, as in V1, but the transform is now part of the model object
  rather than a side effect of the loader.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = [
    "Recording",
    "load_recordings",
    "panel",
    "day_groups",
    "build_arrays",
    "make_windows",
    "Windows",
    "train_stats",
]


@dataclass(frozen=True)
class Recording:
    animal_id: str
    day: str
    path: str
    traces: np.ndarray  # [T, n_roi]
    labels: tuple[str, ...]

    @property
    def n_frames(self) -> int:
        return int(self.traces.shape[0])


@dataclass
class Windows:
    past: np.ndarray  # [B, L, N]
    future: dict[int, np.ndarray]  # h -> [B, N]
    origin: np.ndarray  # [B] frame index of the forecast origin
    animal: np.ndarray  # [B] index into the animal list
    independent: bool = field(default=True)


def _load_label_map(path: Path) -> dict[str, dict[str, int]]:
    import json

    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, int]] = {}
    for animal, payload in raw.items():
        mapping: dict[str, int] = {}
        for entries in (payload.get("classes") or {}).values():
            for entry in entries or []:
                label, row = entry.get("label"), entry.get("trace_row_julia")
                if label and row is not None:
                    mapping.setdefault(str(label), int(row) - 1)
        out[animal] = mapping
    return out


def load_recordings(data_dir: str | Path, *, limit: int | None = None) -> list[Recording]:
    import h5py

    root = Path(data_dir)
    paths = sorted(root.glob("*cudata.h5"))
    if not paths:
        raise FileNotFoundError(f"no recordings under {root}")
    if limit:
        paths = paths[: int(limit)]
    labels = _load_label_map(root / "NeuroPAL_labels_parsed.json")
    out: list[Recording] = []
    for path in paths:
        animal = path.stem.replace("-cudata", "")
        with h5py.File(path, "r") as handle:
            traces = np.asarray(handle["gcamp/trace_array"][:], dtype=np.float32)
        if traces.ndim != 2 or not np.isfinite(traces).all():
            raise ValueError(f"{path.name}: bad trace array")
        mapping = labels.get(animal, {})
        cols = [""] * traces.shape[1]
        for label, column in mapping.items():
            if 0 <= column < traces.shape[1] and not cols[column]:
                cols[column] = label
        out.append(
            Recording(
                animal_id=animal,
                day=animal.rsplit("-", 1)[0],
                path=str(path),
                traces=traces,
                labels=tuple(cols),
            )
        )
    return out


def day_groups(recordings: list[Recording]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for rec in recordings:
        groups.setdefault(rec.day, []).append(rec.animal_id)
    return groups


def panel(
    recordings: list[Recording],
    held_out: str,
    train_ids: list[str],
    *,
    mode: str = "strict",
    min_frac: float = 0.8,
) -> list[str]:
    """Neuron labels for a fold.

    ``strict``: present in the held-out animal and in *every* training animal (no
    imputation). ``filled``: present in the held-out animal and in at least
    ``min_frac`` of the training animals (missing training columns are zero-filled
    downstream). Only label *availability* is used, never trace values.
    """

    by_id = {r.animal_id: {lab for lab in r.labels if lab} for r in recordings}
    held = by_id[held_out]
    if mode == "strict":
        common = set(held)
        for aid in train_ids:
            common &= by_id[aid]
        return sorted(common)
    if mode == "filled":
        counts: dict[str, int] = {}
        for aid in train_ids:
            for lab in by_id[aid]:
                counts[lab] = counts.get(lab, 0) + 1
        need = int(np.ceil(min_frac * len(train_ids)))
        return sorted(lab for lab in held if counts.get(lab, 0) >= need)
    raise ValueError(f"unknown panel mode {mode!r}")


def build_arrays(
    recordings: list[Recording], ids: list[str], labels: list[str], *, fill: bool = False
) -> tuple[dict[str, np.ndarray], int]:
    """``{animal: [T, N]}`` restricted to ``labels``; returns (arrays, n_missing_cells).

    Missing labels are encoded as ``NaN`` rather than ``0``. V1 wrote zeros *before*
    z-scoring, so a missing entry became ``(0 - mean)/std`` -- a large spurious value.
    Encoding as NaN lets ``train_stats`` compute unbiased moments and lets
    ``apply_stats`` turn a missing entry into exactly 0 in z-space, i.e. mean
    imputation on the scale the models actually see.
    """

    by_id = {r.animal_id: r for r in recordings}
    out: dict[str, np.ndarray] = {}
    missing_cells = 0
    for aid in ids:
        rec = by_id[aid]
        index = {lab: j for j, lab in enumerate(rec.labels) if lab}
        missing = [lab for lab in labels if lab not in index]
        if missing and not fill:
            raise ValueError(f"{aid}: missing {len(missing)} labels in strict mode")
        block = np.full((rec.n_frames, len(labels)), np.nan, dtype=np.float32)
        for j, lab in enumerate(labels):
            col = index.get(lab)
            if col is not None:
                block[:, j] = rec.traces[:, col]
        missing_cells += len(missing)
        out[aid] = block
    return out, missing_cells


def train_stats(arrays: dict[str, np.ndarray], train_ids: list[str]) -> dict[str, np.ndarray]:
    import warnings

    stacked = np.concatenate([arrays[a] for a in train_ids], axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(stacked, axis=0)
        std = np.nanstd(stacked, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)
    return {"mean": mean, "std": std}


def apply_stats(arrays: dict[str, np.ndarray], stats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {}
    for aid, arr in arrays.items():
        scaled = (arr - stats["mean"]) / stats["std"]
        out[aid] = np.nan_to_num(scaled, nan=0.0).astype(np.float32)
    return out


def make_windows(
    sequences: dict[str, np.ndarray],
    *,
    lookback: int,
    horizons: tuple[int, ...],
    stride: int | None = None,
    independent: bool = True,
) -> Windows:
    """Sliding windows over per-animal sequences.

    ``independent=True`` (default) uses ``stride = lookback + max(horizons)`` so that no
    two evaluation windows share a frame. ``stride`` overrides it explicitly (used for
    training windows, where overlap is acceptable).
    """

    max_h = max(horizons)
    if stride is None:
        stride = lookback + max_h if independent else max(1, (lookback + max_h) // 4)
    pasts, futures, origins, animal_idx = [], {h: [] for h in horizons}, [], []
    ids = list(sequences)
    for aidx, aid in enumerate(ids):
        arr = sequences[aid]
        if arr.ndim != 2:
            raise ValueError("sequences must be [T, N]")
        last = arr.shape[0] - max_h
        for t in range(lookback, last + 1, stride):
            window = arr[t - lookback : t]
            if not np.isfinite(window).all():
                continue
            pasts.append(window)
            for h in horizons:
                futures[h].append(arr[t + h - 1])
            origins.append(t)
            animal_idx.append(aidx)
    if not pasts:
        raise ValueError("no windows produced")
    return Windows(
        past=np.stack(pasts).astype(np.float32),
        future={h: np.stack(v).astype(np.float32) for h, v in futures.items()},
        origin=np.asarray(origins),
        animal=np.asarray(animal_idx),
        independent=independent,
    )
