"""V15 common-origin datasets built on the frozen V14 loader."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from neurobranch.v14.data import Split, load_split, segment, windows as v14_windows


@dataclass(frozen=True)
class Windows:
    x: np.ndarray       # [n,C,N] causal context
    y: np.ndarray       # [n,H,N] target
    origins: np.ndarray
    recordings: np.ndarray


def common_windows(split: Split, recordings: Iterable[str], context: int, horizon: int,
                   *, min_origin: int = 192, stride: int = 16, start: int = 320) -> Windows:
    """Windows whose origins begin at a shared minimum, independent of context.

    The V14 segment starts at frame 320.  Origins are relative to that segment and
    are shared across every context length up to ``min_origin``.  Targets are
    therefore identical across context lengths.
    """
    xs, ys, origins, recs = [], [], [], []
    for rec in recordings:
        Y = segment(split, rec, start)
        lo = max(int(context), int(min_origin))
        if len(Y) < lo + horizon:
            continue
        for t in range(lo, len(Y) - horizon + 1, stride):
            xs.append(Y[t - context:t])
            ys.append(Y[t:t + horizon])
            origins.append(t)
            recs.append(rec)
    if not xs:
        raise ValueError("no common windows")
    return Windows(np.asarray(xs), np.asarray(ys), np.asarray(origins), np.asarray(recs))


def v14_full_windows(split: Split, recordings: Iterable[str], context: int, horizon: int,
                     *, stride: int = 16) -> Windows:
    w = v14_windows(split, recordings, context, horizon, stride=stride)
    return Windows(w.x, w.y, w.origins, w.recordings)


def subset(w: Windows, mask: np.ndarray) -> Windows:
    return Windows(w.x[mask], w.y[mask], w.origins[mask], w.recordings[mask])


def by_recording(w: Windows) -> dict[str, Windows]:
    return {r: subset(w, w.recordings == r) for r in sorted(set(w.recordings))}


__all__ = ["Windows", "Split", "load_split", "segment", "common_windows", "v14_full_windows",
           "subset", "by_recording"]
