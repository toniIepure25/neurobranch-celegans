"""Provenance-enforcing data access for V4.

Every loader states the provenance class of what it returns, refuses paths outside the declared data roots, and
records a content hash per file so an artefact can be tied to exact bytes. No loader silently falls back to a
different dataset: a missing file is an error, not a substitution.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ALLOWED_ROOTS = (
    Path('neurobranch-celegans/data/external/p5_baskoylu'),
    Path('neurobranch-celegans/data/raw/baskoylu2026'),
    Path('neurobranch-celegans/data/raw/randi2023/exported_data'),
    Path('neurobranch-celegans/data/raw/kato2015'),
)

CLASS = {
    'p5_baskoylu': 'development',
    'baskoylu2026': 'development',
    'randi2023': 'development',
    'kato2015': 'previously inspected',
}


@dataclass
class Dataset:
    frames: dict[str, np.ndarray]   # recording id -> (T, N) array
    panel: list[str]                # column identity, positional if the source has no names
    provenance: str                 # provenance class
    source_hashes: dict[str, str]   # file -> sha256 prefix

    @property
    def recordings(self) -> list[str]:
        return sorted(self.frames)


def _check(path: Path) -> Path:
    rp = path.resolve()
    if not any(str(rp).startswith(str(Path(r).resolve())) for r in ALLOWED_ROOTS):
        raise PermissionError(f'{path} is outside the declared V4 data roots; refusing to read it')
    return rp


def sha256_prefix(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:n]


def load_baskoylu(root: str | Path = 'neurobranch-celegans/data/external/p5_baskoylu',
                  min_panel: int = 30) -> Dataset:
    """Baskoylu spontaneous recordings. `gcamp/trace_array` is (frames, traces) with ROI matches to a common
    'org' index (`gcamp/match_org_to_skip`), so a cross-recording panel can be built on shared ROI identities
    rather than on column positions."""
    import h5py

    root = _check(Path(root))
    files = sorted(root.glob('*cudata.h5'))
    if not files:
        raise FileNotFoundError(f'no *cudata.h5 under {root}')
    per_rec, hashes = {}, {}
    for f in files:
        with h5py.File(f, 'r') as h:
            traces = np.array(h['gcamp/trace_array'], dtype=float)
            match = np.array(h['gcamp/match_org_to_skip'])
            hashes[f.name] = sha256_prefix(f)
        # match_org_to_skip: row 0 = skip (column) index, row 1 = org index (or vice versa); accept either
        # orientation by checking which row indexes the columns in range
        a, b = match[0], match[1]
        if a.max() < traces.shape[1] and b.max() >= traces.shape[1]:
            skip, org = a, b
        elif b.max() < traces.shape[1] and a.max() >= traces.shape[1]:
            skip, org = b, a
        else:
            skip, org = a, b
        mapping = {int(o): int(s) for s, o in zip(skip, org) if 0 <= int(s) < traces.shape[1]}
        per_rec[f.stem.replace('-cudata', '')] = (traces, mapping)
    common = set.intersection(*[set(m) for _, m in per_rec.values()])
    if len(common) < min_panel:
        raise RuntimeError(f'only {len(common)} shared ROIs across {len(per_rec)} recordings')
    panel = sorted(common)
    frames = {}
    for rec, (traces, mapping) in per_rec.items():
        cols = [mapping[o] for o in panel]
        Z = traces[:, cols]
        mu, sd = Z.mean(axis=0), Z.std(axis=0) + 1e-9
        frames[rec] = (Z - mu) / sd
    return Dataset(frames, [str(o) for o in panel], CLASS['p5_baskoylu'], hashes)


def load_kato(path: str | Path = 'neurobranch-celegans/data/raw/kato2015/WT_NoStim.mat') -> Dataset:
    """Kato 2015. Neurons are positional: `NeuronNames` holds cell indices as strings, so there is no anatomical
    identity to align across worms."""
    import h5py

    p = _check(Path(path))
    frames = {}
    with h5py.File(p, 'r') as f:
        g = f['WT_NoStim']
        for i in range(g['deltaFOverF'].shape[0]):
            D = np.array(f[g['deltaFOverF'][i, 0]], dtype=float).T
            mu, sd = D.mean(axis=0), D.std(axis=0) + 1e-9
            frames[f'worm{i}'] = (D - mu) / sd
    return Dataset(frames, [], CLASS['kato2015'], {p.name: sha256_prefix(p)})


def chronological_split(T: int, purge: int = 20, fracs=(0.6, 0.1, 0.3)) -> dict[str, slice]:
    """Chronological train/validation/test blocks with a purge gap between them."""
    t1 = int(fracs[0] * T)
    t2 = t1 + int(fracs[1] * T)
    return {'train': slice(0, t1), 'val': slice(t1 + purge, t2), 'test': slice(t2 + purge, T)}
