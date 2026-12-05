"""V10 Baskoylu loader with explicit trace/panel variants.

Variants exist because prior NeuroBranch work used z-scored ``gcamp/trace_array`` and a cell-level fixed panel, while
V9 used raw ``trace_array_original`` and a 23-neuron-class average. V10 makes the choice explicit and auditable.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

DATA_DOI = 'doi:10.5061/dryad.w9ghx3g4v'
LICENSE = 'CC0-1.0'
ROOT = Path(__file__).resolve().parents[4]
RAW_DIR = ROOT / 'neurobranch-celegans' / 'data' / 'external' / 'p5_baskoylu'
LABELS_TSV = ROOT / 'neurobranch-celegans' / 'data' / 'raw' / 'baskoylu2026' / 'neuropal_labels.tsv'
LABELS_JSON = RAW_DIR / 'NeuroPAL_labels_parsed.json'
WARMUP = 320


def _parsed_labels():
    return json.loads(LABELS_JSON.read_text(encoding='utf-8'))


def _tsv_class_maps():
    df = pd.read_csv(LABELS_TSV, sep='\t')
    df['trace_index'] = df['trace_index'].astype(int)
    out = {}
    for aid, g in df.groupby('animal_id'):
        m = {}
        for cls, h in g.groupby('neuron_class'):
            m[str(cls)] = sorted(set(int(x) for x in h['trace_index']))
        out[str(aid)] = m
    return out


def _class_map(payload):
    out = {}
    for cls, entries in (payload.get('classes') or {}).items():
        rows = [int(e['trace_row_julia']) - 1 for e in entries if e.get('trace_row_julia') is not None]
        if rows:
            out[str(cls)] = sorted(set(rows))
    return out


def _cell_map(payload):
    out = {}
    for cls, entries in (payload.get('classes') or {}).items():
        for e in entries:
            lab = e.get('label')
            row = e.get('trace_row_julia')
            if lab and row is not None:
                out[str(lab)] = int(row) - 1
    return out


def panel_labels(which='class', min_animals=22, class_source='tsv'):
    parsed = _parsed_labels()
    if which == 'class' and class_source == 'tsv':
        maps = _tsv_class_maps()
        sets = [set(m) for m in maps.values()]
        return sorted(set.intersection(*sets))
    maps = {aid: (_class_map(p) if which == 'class' else _cell_map(p)) for aid, p in parsed.items()}
    counter = Counter()
    for m in maps.values():
        counter.update(m.keys())
    if which == 'class':
        common = set.intersection(*[set(m) for m in maps.values()])
        return sorted(common)
    return sorted(k for k, n in counter.items() if n >= min_animals)


def load_baskoylu(trace_key='trace_array_original', panel='class', warmup=WARMUP, scale='warmup',
                  min_animals=22, ids=None, class_source='tsv'):
    """Load a comparable multivariate series.

    trace_key: ``trace_array_original`` (raw), ``trace_array`` (z-scored by the dataset), or
    ``traces_array_F_F20``.
    panel: ``class`` (neuron-class average; available in all recordings) or ``cell`` (fixed cell panel; may be missing).
    class_source: ``tsv`` reproduces V9 exactly; ``json`` uses the parsed NeuroPAL export (22 common classes).
    scale: ``warmup`` (causal first-``warmup`` z-score), ``none``, or ``dataset`` (use trace as supplied).
    """
    parsed = _parsed_labels()
    if panel == 'class' and class_source == 'tsv':
        maps = _tsv_class_maps()
    else:
        maps = {aid: (_class_map(p) if panel == 'class' else _cell_map(p)) for aid, p in parsed.items()}
    labels = panel_labels(panel, min_animals, class_source=class_source)
    ids = sorted(parsed) if ids is None else sorted(ids)
    out, meta = {}, {}
    for aid in ids:
        path = RAW_DIR / f'{aid}-cudata.h5'
        with h5py.File(path, 'r') as f:
            raw = np.asarray(f[f'gcamp/{trace_key}'][:], float)
            t = np.asarray(f['timing/timestamp_confocal'][:], float).ravel()
        mapping = maps[aid]
        cols = []
        for lab in labels:
            if panel == 'class':
                idx = mapping.get(lab, [])
                if not idx:
                    cols.append(np.full(len(raw), np.nan))
                else:
                    cols.append(raw[:, idx].mean(axis=1))
            else:
                if lab not in mapping:
                    cols.append(np.full(len(raw), np.nan))
                else:
                    cols.append(raw[:, mapping[lab]])
        Y = np.column_stack(cols)
        if scale == 'warmup':
            mu = np.nanmean(Y[:warmup], axis=0)
            sd = np.nanstd(Y[:warmup], axis=0) + 1e-8
            Z = (Y - mu) / sd
        elif scale == 'none':
            Z = Y.copy()
        elif scale == 'dataset':
            Z = Y.copy()
        else:
            raise ValueError(scale)
        out[aid] = Z.astype(np.float64)
        meta[aid] = {'file': path.name, 'n_frames': int(len(t)), 'n_roi': int(raw.shape[1]),
                     'dt_median_s': float(np.median(np.diff(t))), 'duration_s': float(t[-1] - t[0]),
                     'n_labels': len(labels), 'n_missing_labels': int(sum(not np.isfinite(c).all() for c in Y.T)),
                     'trace_key': trace_key, 'panel': panel, 'scale': scale, 'warmup': warmup}
    return out, meta, labels


def split_recordings(ids, seed=2026, n_train=18, n_val=4, n_test=5):
    ids = sorted(ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    return {'train': sorted(ids[i] for i in perm[:n_train]),
            'val': sorted(ids[i] for i in perm[n_train:n_train + n_val]),
            'test': sorted(ids[i] for i in perm[n_train + n_val:n_train + n_val + n_test])}
