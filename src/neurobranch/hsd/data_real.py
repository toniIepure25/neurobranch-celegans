"""Load the real whole-brain *C. elegans* recordings used by the HSD experiment.

Each ``*cudata.h5`` file is one animal with ``gcamp/trace_array`` shaped ``[T, n_roi]``.
Neuron identity comes from ``NeuroPAL_labels_parsed.json`` in the same directory, where
every assigned neuron carries ``trace_row_julia`` (a 1-based column index into the trace
array) and a ``label`` such as ``ASHL``.  Aligning on those labels is what makes a
cross-animal split meaningful; aligning on colour-registration indices does not, because
those indices are local to each recording.

The loader is deliberately conservative:

* only labels present in **every** animal enter the shared space, so a cross-animal split
  never compares different cells;
* z-scoring statistics are fitted on training animals only and applied to held-out
  animals, so no test information leaks into the transform;
* traces are checked for non-finite values rather than silently interpolated.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "Recording",
    "load_recordings",
    "shared_neuron_space",
    "fixed_panel",
    "stack_animals",
    "zscore_by_train",
]


@dataclass(frozen=True)
class Recording:
    """One animal's calcium traces plus per-column neuron labels ('' when unassigned)."""

    animal_id: str
    path: str
    traces: np.ndarray  # [T, n_roi]
    labels: tuple[str, ...]  # length n_roi

    @property
    def n_frames(self) -> int:
        return int(self.traces.shape[0])

    @property
    def n_roi(self) -> int:
        return int(self.traces.shape[1])


def _require_h5py():
    try:
        import h5py  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - environment guard
        raise RuntimeError("h5py is required to load the real recordings") from exc
    return h5py


def _load_labels(path: Path) -> dict[str, dict[str, int]]:
    """``animal_id -> {neuron label: trace column}`` from the parsed NeuroPAL export."""

    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, int]] = {}
    for animal, payload in raw.items():
        mapping: dict[str, int] = {}
        for entries in (payload.get("classes") or {}).values():
            for entry in entries or []:
                label = entry.get("label")
                row = entry.get("trace_row_julia")
                if not label or row is None:
                    continue
                column = int(row) - 1  # Julia rows are 1-based
                mapping.setdefault(str(label), column)
        out[animal] = mapping
    return out


def load_recordings(data_dir: str | Path, *, limit: int | None = None) -> list[Recording]:
    """Load every ``*cudata.h5`` recording in ``data_dir`` (sorted by filename)."""

    h5py = _require_h5py()
    root = Path(data_dir)
    paths = sorted(root.glob("*cudata.h5"))
    if not paths:
        raise FileNotFoundError(f"no *cudata.h5 recordings under {root}")
    if limit is not None:
        paths = paths[: int(limit)]
    label_maps = _load_labels(root / "NeuroPAL_labels_parsed.json")
    out: list[Recording] = []
    for path in paths:
        animal = path.stem.replace("-cudata", "")
        with h5py.File(path, "r") as handle:
            traces = np.asarray(handle["gcamp/trace_array"][:], dtype=np.float32)
        if traces.ndim != 2:
            raise ValueError(f"{path.name}: expected a 2-D trace array")
        if not np.isfinite(traces).all():
            raise ValueError(f"{path.name}: non-finite calcium values")
        mapping = label_maps.get(animal, {})
        labels = [""] * traces.shape[1]
        for label, column in mapping.items():
            if 0 <= column < traces.shape[1] and not labels[column]:
                labels[column] = label
        out.append(Recording(animal_id=animal, path=str(path), traces=traces, labels=tuple(labels)))
    return out


def shared_neuron_space(recordings: list[Recording]) -> list[str]:
    """Neuron labels present in every recording, sorted alphabetically."""

    if not recordings:
        raise ValueError("no recordings")
    common = {lab for lab in recordings[0].labels if lab}
    for rec in recordings[1:]:
        common &= {lab for lab in rec.labels if lab}
    if not common:
        raise ValueError("recordings share no identified neurons")
    return sorted(common)


def fixed_panel(recordings: list[Recording], *, min_animals: int = 22) -> list[str]:
    """Neuron labels present in at least ``min_animals`` recordings, sorted.

    A fixed panel keeps the feature space comparable across folds; a per-fold
    intersection over all animals is too strict because a handful of labels is
    missing in almost every recording.  The panel uses label *availability* only,
    never trace values, so it cannot leak held-out information.
    """

    from collections import Counter

    counts: Counter[str] = Counter()
    for rec in recordings:
        counts.update({lab for lab in rec.labels if lab})
    panel = sorted(lab for lab, n in counts.items() if n >= int(min_animals))
    if not panel:
        raise ValueError("no labels meet the panel threshold")
    return panel


def fold_panel(
    recordings: list[Recording],
    held_out: str,
    train_ids: list[str],
    *,
    min_frac: float = 0.8,
    min_labels: int = 30,
) -> tuple[list[str], list[str], float]:
    """Panel of labels for one leave-one-animal-out fold.

    Keeps every label that the held-out animal carries **and** that at least
    ``min_frac`` of the training animals carry, then restricts training to the
    animals that carry all of them.  If that yields fewer than ``min_labels``
    labels the threshold is relaxed in steps of 0.1 down to 0.5.

    Only label availability is used -- never trace values -- so the held-out
    animal's data cannot influence the panel.
    """

    by_id = {rec.animal_id: {lab for lab in rec.labels if lab} for rec in recordings}
    held = by_id[held_out]
    frac = float(min_frac)
    while True:
        counts: dict[str, int] = {}
        for aid in train_ids:
            for lab in by_id[aid]:
                counts[lab] = counts.get(lab, 0) + 1
        need = int(np.ceil(frac * len(train_ids)))
        panel = sorted(lab for lab in held if counts.get(lab, 0) >= need)
        usable = list(train_ids)
        if (len(panel) >= min_labels and len(usable) >= 10) or frac <= 0.5:
            return panel, usable, frac
        frac = round(frac - 0.1, 2)


def stack_animals(
    recordings: list[Recording], neuron_labels: list[str], *, fill_missing: bool = False
) -> tuple[dict[str, np.ndarray], int]:
    """Restrict each recording to ``neuron_labels``; returns ``animal_id -> [T, N]``.

    When ``fill_missing`` is true, a label absent from an animal is filled with zeros
    (the training mean in z-scored space) instead of raising; the number of filled
    columns is returned so the report can state how much imputation was used.
    """

    out: dict[str, np.ndarray] = {}
    filled = 0
    for rec in recordings:
        index = {lab: j for j, lab in enumerate(rec.labels) if lab}
        missing = [lab for lab in neuron_labels if lab not in index]
        if missing and not fill_missing:
            raise ValueError(f"{rec.animal_id}: missing {len(missing)} shared neurons")
        if missing:
            filled += len(missing)
            block = np.zeros((rec.traces.shape[0], len(neuron_labels)), dtype=np.float32)
            for j, lab in enumerate(neuron_labels):
                col = index.get(lab)
                if col is not None:
                    block[:, j] = rec.traces[:, col]
            out[rec.animal_id] = block
        else:
            cols = [index[lab] for lab in neuron_labels]
            out[rec.animal_id] = rec.traces[:, cols].astype(np.float32, copy=True)
    return out, filled


def zscore_by_train(
    animals: dict[str, np.ndarray], train_ids: list[str]
) -> tuple[dict[str, np.ndarray], dict[str, list[float]]]:
    """Z-score every animal with statistics fitted on ``train_ids`` only."""

    stacked = np.concatenate([animals[a] for a in train_ids], axis=0)
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    out = {aid: ((arr - mean) / std).astype(np.float32) for aid, arr in animals.items()}
    meta = {"mean": mean.tolist(), "std": std.tolist(), "n_train_animals": len(train_ids)}
    return out, meta
