"""Animal- and cell-resolved data preparation for the mechanistic benchmark.

The Baskoylu & Flavell (2026) export contains one HDF5 file per animal, with
NeuroPAL labels for a subset of traces.  Identities are cell *types* (for
example ``AVAL``), not a registration of the same individual cell across
animals.  This distinction is recorded in every result.

The benchmark uses only cell types present in at least ``min_animals`` animals.
Missing traces are not imputed with a test-set statistic: they are masked during
fitting and evaluation, and zero-filled only after a training-only standardizer
has been fitted.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from neurobranch.data.baskoylu import (
    DEFAULT_LABELS,
    DEFAULT_RAW,
    FreelyMovingRecording,
    discover_recordings,
    load_labels,
    load_recording,
)
from neurobranch.data.randi import canonical_neuron_name, load_connectome

DEFAULT_CONNECTOME = "references/external/aconnectome_witvliet_2020_8_utf8.csv"


@dataclass(frozen=True)
class AnimalSeries:
    animal_id: str
    x: np.ndarray  # (time, cell), raw GCaMP, zero only where unobserved
    observed: np.ndarray  # (cell,), static observation mask
    reversal: np.ndarray  # (time,)
    velocity: np.ndarray  # (time,)
    time_s: np.ndarray  # (time,)
    source_sha256: str


@dataclass
class MechanisticDataset:
    cells: tuple[str, ...]
    animals: tuple[AnimalSeries, ...]
    adjacency: np.ndarray  # (cell, cell), non-negative edge count
    chemical: np.ndarray
    electrical: np.ndarray
    mask: np.ndarray  # adjacency > 0, plus diagonal
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_cells(self) -> int:
        return len(self.cells)

    @property
    def n_animals(self) -> int:
        return len(self.animals)

    def animal(self, animal_id: str) -> AnimalSeries:
        for a in self.animals:
            if a.animal_id == animal_id:
                return a
        raise KeyError(animal_id)


def _cell_names(recording: FreelyMovingRecording) -> dict[str, int]:
    out: dict[str, int] = {}
    for raw_name, index in recording.identified_indices.items():
        name = canonical_neuron_name(raw_name)
        if name is not None and name not in out:
            out[name] = index
    return out


def _connectome_matrices(
    cells: tuple[str, ...], path: str | Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    table = load_connectome(path)
    index = {name: i for i, name in enumerate(cells)}
    chemical = np.zeros((len(cells), len(cells)), dtype=np.float64)
    electrical = np.zeros_like(chemical)
    for row in table.itertuples(index=False):
        i = index.get(row.pre)
        j = index.get(row.post)
        if i is None or j is None or i == j:
            continue
        weight = float(row.synapses)
        if not np.isfinite(weight) or weight <= 0:
            continue
        if row.type == "chemical":
            chemical[i, j] += weight
        elif row.type == "electrical":
            electrical[i, j] += weight
            electrical[j, i] += weight
    adjacency = chemical + electrical
    mask = adjacency > 0
    np.fill_diagonal(mask, True)
    return adjacency, chemical, electrical, mask


def build_dataset(
    data_dir: str | Path = DEFAULT_RAW,
    labels_path: str | Path = DEFAULT_LABELS,
    connectome_path: str | Path = DEFAULT_CONNECTOME,
    *,
    min_animals: int = 22,
) -> MechanisticDataset:
    """Build a cell-type-aligned dataset with explicit observation masks."""
    labels = load_labels(labels_path)
    recordings = [load_recording(path, labels=labels) for path in discover_recordings(data_dir)]
    if len(recordings) < 10:
        raise ValueError(f"expected at least 10 animals, found {len(recordings)}")

    per_animal = {rec.animal_id: _cell_names(rec) for rec in recordings}
    counts: Counter[str] = Counter()
    for names in per_animal.values():
        counts.update(names.keys())
    cells = tuple(sorted(name for name, n in counts.items() if n >= min_animals))
    if len(cells) < 10:
        raise ValueError(f"only {len(cells)} cells pass min_animals={min_animals}")

    animals: list[AnimalSeries] = []
    for rec in recordings:
        index = per_animal[rec.animal_id]
        observed = np.array([name in index for name in cells], dtype=bool)
        x = np.zeros((rec.n_frames, len(cells)), dtype=np.float64)
        for j, name in enumerate(cells):
            if name in index:
                x[:, j] = rec.traces_raw[:, index[name]]
        if not np.all(np.isfinite(x)):
            raise ValueError(f"{rec.animal_id}: non-finite assembled traces")
        animals.append(
            AnimalSeries(
                animal_id=rec.animal_id,
                x=x,
                observed=observed,
                reversal=rec.reversal_vec.astype(np.int8, copy=False),
                velocity=rec.velocity,
                time_s=rec.time_seconds,
                source_sha256=rec.source_sha256,
            )
        )

    adjacency, chemical, electrical, mask = _connectome_matrices(cells, connectome_path)
    metadata = {
        "dataset": "Baskoylu & Flavell (2026), freely-moving whole-brain calcium imaging",
        "doi": "doi:10.5061/dryad.w9ghx3g4v",
        "license": "CC0-1.0",
        "n_animals": len(animals),
        "n_cells": len(cells),
        "min_animals": min_animals,
        "cell_counts": {name: int(counts[name]) for name in cells},
        "frames_per_animal": sorted({a.x.shape[0] for a in animals}),
        "n_edges": int(np.triu(mask, 1).sum() + np.tril(mask, -1).sum()),
        "edge_density": float(mask.sum() / (len(cells) ** 2)),
        "chemical_edges": int(np.count_nonzero(chemical)),
        "electrical_edges": int(np.count_nonzero(electrical)),
        "identity_unit": "NeuroPAL cell type; not a within-animal registration",
        "source_sha256": {a.animal_id: a.source_sha256 for a in animals},
    }
    return MechanisticDataset(
        cells=cells,
        animals=tuple(animals),
        adjacency=adjacency,
        chemical=chemical,
        electrical=electrical,
        mask=mask,
        metadata=metadata,
    )


def split_animals(
    dataset: MechanisticDataset,
    *,
    seed: int = 17,
    n_val: int = 5,
    n_test: int = 5,
) -> dict[str, Any]:
    """Stratify by reversal rate and split at the animal level."""
    ids = np.array([a.animal_id for a in dataset.animals])
    rates = np.array([float(np.mean(a.reversal)) for a in dataset.animals])
    median = float(np.median(rates))
    strata = np.where(rates > median, "high_reversal", "low_reversal")
    train_val, test = train_test_split(
        ids, test_size=n_test, random_state=seed, stratify=strata
    )
    train_val_strata = np.where(
        np.array([rates[np.where(ids == x)[0][0]] for x in train_val]) > median,
        "high_reversal",
        "low_reversal",
    )
    train, val = train_test_split(
        train_val,
        test_size=n_val,
        random_state=seed + 1,
        stratify=train_val_strata,
    )
    out = {
        "seed": seed,
        "unit": "animal",
        "train": sorted(train.tolist()),
        "validation": sorted(val.tolist()),
        "test": sorted(test.tolist()),
        "reversal_rate": {a.animal_id: float(np.mean(a.reversal)) for a in dataset.animals},
        "strata": {a.animal_id: str(s) for a, s in zip(dataset.animals, strata)},
    }
    if set(out["train"]) & set(out["validation"]) or set(out["train"]) & set(out["test"]):
        raise AssertionError("animal split is not disjoint")
    if set(out["validation"]) & set(out["test"]):
        raise AssertionError("animal split is not disjoint")
    return out


def fit_scaler(
    dataset: MechanisticDataset, train_ids: list[str] | tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-cell mean and standard deviation on training animals only."""
    n = dataset.n_cells
    sums = np.zeros(n)
    sums2 = np.zeros(n)
    counts = np.zeros(n)
    for animal_id in train_ids:
        a = dataset.animal(animal_id)
        for j in range(n):
            if not a.observed[j]:
                continue
            v = a.x[:, j]
            sums[j] += float(v.sum())
            sums2[j] += float(np.square(v).sum())
            counts[j] += v.size
    mean = np.divide(sums, counts, out=np.zeros(n), where=counts > 0)
    var = np.divide(sums2, counts, out=np.ones(n), where=counts > 0) - np.square(mean)
    std = np.sqrt(np.maximum(var, 0.0))
    std[~np.isfinite(std) | (std < 1e-8)] = 1.0
    return mean, std


def apply_scaler(a: AnimalSeries, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    z = (a.x - mean) / std
    z = np.clip(z, -5.0, 5.0)
    z[:, ~a.observed] = 0.0
    return z


def stack_transitions(
    dataset: MechanisticDataset,
    ids: list[str] | tuple[str, ...],
    mean: np.ndarray,
    std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return flattened one-step transitions and target observation masks."""
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    obs: list[np.ndarray] = []
    for animal_id in ids:
        a = dataset.animal(animal_id)
        z = apply_scaler(a, mean, std)
        xs.append(z[:-1])
        ys.append(z[1:])
        obs.append(np.broadcast_to(a.observed, (z.shape[0] - 1, a.observed.size)))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(obs)
