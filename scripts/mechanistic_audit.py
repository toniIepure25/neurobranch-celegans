"""Phase A data-foundation audit for the mechanistic benchmark."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from neurobranch.mechanistic.data import (
    DEFAULT_CONNECTOME,
    build_dataset,
    split_animals,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/baskoylu2026/files")
    parser.add_argument("--labels", type=Path, default=ROOT / "data/raw/baskoylu2026/neuropal_labels.tsv")
    parser.add_argument("--connectome", type=Path, default=ROOT / DEFAULT_CONNECTOME)
    parser.add_argument("--out", type=Path, default=ROOT / "reports/mechanistic_h100")
    parser.add_argument("--min-animals", type=int, default=22)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    dataset = build_dataset(
        args.data_dir, args.labels, args.connectome, min_animals=args.min_animals
    )
    split = split_animals(dataset, seed=args.seed)
    coverage = {
        a.animal_id: {
            "observed_cells": int(a.observed.sum()),
            "total_cells": int(a.observed.size),
            "coverage": float(a.observed.mean()),
            "n_frames": int(a.x.shape[0]),
            "n_reversals": int(a.reversal.sum()),
            "source_sha256": a.source_sha256,
        }
        for a in dataset.animals
    }
    cell_presence = Counter()
    for a in dataset.animals:
        cell_presence.update(np.array(dataset.cells)[a.observed].tolist())
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset.metadata,
        "split": split,
        "coverage": coverage,
        "cell_presence": dict(sorted(cell_presence.items())),
        "connectome": {
            "off_diagonal_pairs": int(np.count_nonzero(np.triu(dataset.adjacency, 1))),
            "directed_nonzero_entries": int(np.count_nonzero(dataset.adjacency)),
            "support_entries": int(dataset.mask.sum()),
            "support_density": float(dataset.mask.mean()),
            "chemical_nonzero": int(np.count_nonzero(dataset.chemical)),
            "electrical_nonzero": int(np.count_nonzero(dataset.electrical)),
        },
    }
    (args.out / "data_foundation.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    lines = [
        "# Mechanistic Phase A data foundation",
        "",
        f"- Animals: {dataset.n_animals}",
        f"- Cells passing `min_animals={args.min_animals}`: {dataset.n_cells}",
        f"- Frames per animal: {dataset.metadata['frames_per_animal']}",
        f"- Support entries (including diagonal): {int(dataset.mask.sum())}",
        f"- Support density: {dataset.mask.mean():.4f}",
        f"- Train / validation / test animals: "
        f"{len(split['train'])} / {len(split['validation'])} / {len(split['test'])}",
        f"- Test animals: {', '.join(split['test'])}",
        "",
        "Identity unit: NeuroPAL cell type, not a within-animal registration.",
        "Missing traces are masked, never imputed with test statistics.",
    ]
    (args.out / "PHASE_A_DATA.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"n_animals": dataset.n_animals, "n_cells": dataset.n_cells}, indent=2))


if __name__ == "__main__":
    main()
