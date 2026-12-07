"""Loader for the Baskoylu & Flavell observational calcium recordings.

The 27 recordings do not share an ROI indexing. To obtain a comparable multivariate series we use the 23 neuron
classes that the NeuroPAL label table reports in every recording and average the labelled ROIs within each class.
This is a class-level observational series, not a cell-resolution connectome state.

Each recording is standardized using only its first 320 frames (20%); evaluation uses later frames. No future
observations are used for scaling.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

__all__ = ['load_baskoylu', 'split_recordings', 'DATA_DOI', 'LICENSE']

DATA_DOI = 'doi:10.5061/dryad.w9ghx3g4v'
LICENSE = 'CC0-1.0'
ROOT = Path(__file__).resolve().parents[4]
RAW_DIR = ROOT / 'neurobranch-celegans' / 'data' / 'external' / 'p5_baskoylu'
LABELS = ROOT / 'neurobranch-celegans' / 'data' / 'raw' / 'baskoylu2026' / 'neuropal_labels.tsv'
WARMUP = 320


def _common_classes(labels: pd.DataFrame) -> list[str]:
    sets = [set(g['neuron_class'].dropna().astype(str)) for _, g in labels.groupby('animal_id')]
    common = set.intersection(*sets)
    return sorted(common)


def load_baskoylu(warmup: int = WARMUP):
    labels = pd.read_csv(LABELS, sep='\t')
    labels['trace_index'] = labels['trace_index'].astype(int)
    classes = _common_classes(labels)
    out = {}
    meta = {}
    for path in sorted(RAW_DIR.glob('*cudata.h5')):
        aid = path.name[: -len('-cudata.h5')]
        with h5py.File(path, 'r') as f:
            raw = np.asarray(f['gcamp/trace_array_original'][:], float)
            t = np.asarray(f['timing/timestamp_confocal'][:], float).ravel()
        sub = labels[labels['animal_id'] == aid]
        cols = []
        for c in classes:
            idx = sub.loc[sub['neuron_class'] == c, 'trace_index'].values
            idx = idx[(idx >= 0) & (idx < raw.shape[1])]
            if len(idx) == 0:
                raise ValueError(f'{aid}: missing class {c}')
            cols.append(raw[:, idx].mean(axis=1))
        Y = np.column_stack(cols)
        mu = Y[:warmup].mean(0)
        sd = Y[:warmup].std(0) + 1e-8
        Z = (Y - mu) / sd
        out[aid] = Z.astype(np.float64)
        meta[aid] = {'file': path.name, 'n_frames': int(len(t)), 'n_roi': int(raw.shape[1]),
                     'dt_median_s': float(np.median(np.diff(t))), 'duration_s': float(t[-1] - t[0]),
                     'classes': classes, 'warmup': int(warmup)}
    return out, meta


def split_recordings(ids, seed=2026, n_train=18, n_val=4, n_test=5):
    ids = sorted(ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    train = [ids[i] for i in perm[:n_train]]
    val = [ids[i] for i in perm[n_train:n_train + n_val]]
    test = [ids[i] for i in perm[n_train + n_val:n_train + n_val + n_test]]
    return {'train': sorted(train), 'val': sorted(val), 'test': sorted(test)}
