"""V14 data and window construction for the restricted Baskoylu benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from neurobranch.v12.data import load_baskoylu


@dataclass(frozen=True)
class Split:
    by: dict
    train: list[str]
    val: list[str]
    test: list[str]
    audit: dict


@dataclass(frozen=True)
class Windows:
    x: np.ndarray       # [n, C, N]
    y: np.ndarray       # [n, H, N]
    origins: np.ndarray
    recordings: np.ndarray


def load_split(seed: int = 2027) -> Split:
    recs, audit = load_baskoylu()
    by = {r.recording_id: r for r in recs}
    ids = sorted(by)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    return Split(by=by, train=sorted(ids[i] for i in perm[:16]),
                 val=sorted(ids[i] for i in perm[16:21]), test=sorted(ids[i] for i in perm[21:27]),
                 audit=audit)


def segment(split: Split, recording: str, start: int = 320) -> np.ndarray:
    return np.asarray(split.by[recording].Y[start:], float)


def windows(split: Split, recordings: Iterable[str], context: int, horizon: int, *, stride: int = 16,
            start: int = 320) -> Windows:
    xs, ys, origins, recs = [], [], [], []
    for rec in recordings:
        Y = segment(split, rec, start)
        if len(Y) < context + horizon:
            continue
        for t in range(context, len(Y) - horizon + 1, stride):
            xs.append(Y[t - context:t])
            ys.append(Y[t:t + horizon])
            origins.append(t)
            recs.append(rec)
    if not xs:
        raise ValueError("no windows")
    return Windows(np.asarray(xs), np.asarray(ys), np.asarray(origins), np.asarray(recs))


def flatten_neurons(w: Windows, neuron: int | None = None):
    X = w.x if neuron is None else w.x[:, :, neuron]
    Y = w.y if neuron is None else w.y[:, :, neuron]
    return X.reshape(len(X), -1), Y.reshape(len(Y), -1)
