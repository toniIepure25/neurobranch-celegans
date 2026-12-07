"""Bounded public-EEG access for the MPSA workstream (D1, PhysioNet EEGMMIDB).

Only the subset declared by ``scripts/mpsa_fetch_eegmmidb.py`` is read.  Every
function returns plain NumPy arrays plus explicit sampling metadata; nothing
here mutates the downloaded files.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_ROOT = Path("data/external/eegmmidb-1.0.0")

# PhysioNet EEGMMIDB: 64 EEG channels, nominal 160 Hz.
SFREQ = 160.0
N_CHANNELS = 64
BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


@dataclass(frozen=True)
class Run:
    subject: str
    run: str
    signal: np.ndarray  # (n_channels, n_samples), volts
    sfreq: float
    onsets: np.ndarray  # seconds
    durations: np.ndarray
    descriptions: tuple[str, ...]
    ch_names: tuple[str, ...]

    @property
    def duration(self) -> float:
        return self.signal.shape[1] / self.sfreq

    def epochs(self, tmin: float, tmax: float, labels: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
        """Extract cue-locked epochs ``[onset+tmin, onset+tmax)`` for listed labels."""
        lo = int(round(tmin * self.sfreq))
        hi = int(round(tmax * self.sfreq))
        n = hi - lo
        xs, ys = [], []
        for onset, desc in zip(self.onsets, self.descriptions):
            if desc not in labels:
                continue
            start = int(round(onset * self.sfreq)) + lo
            stop = start + n
            if start < 0 or stop > self.signal.shape[1]:
                continue
            xs.append(self.signal[:, start:stop])
            ys.append(labels[desc])
        if not xs:
            return np.empty((0, self.signal.shape[0], n), dtype=np.float32), np.empty(0, dtype=int)
        return np.stack(xs).astype(np.float32), np.asarray(ys, dtype=int)


def read_run(path: Path) -> Run:
    import mne

    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    eeg = [ch for ch in raw.ch_names if ch.upper() not in {"EVENT MARKER", "STI 014"}]
    raw.pick(eeg)
    data = raw.get_data().astype(np.float32)
    ann = raw.annotations
    onsets = np.asarray(ann.onset, dtype=float) if len(ann) else np.zeros(0)
    durations = np.asarray(ann.duration, dtype=float) if len(ann) else np.zeros(0)
    descriptions = tuple(ann.description) if len(ann) else ()
    run = Run(
        subject=path.parent.name,
        run=path.stem[-3:],
        signal=data,
        sfreq=float(raw.info["sfreq"]),
        onsets=onsets,
        durations=durations,
        descriptions=descriptions,
        ch_names=tuple(raw.ch_names),
    )
    raw.close()
    return run


def load_manifest(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def subset(root: Path = DATA_ROOT) -> list[Path]:
    files = sorted(root.glob("S*/S*R*.edf"))
    if not files:
        raise FileNotFoundError(f"no EDF files under {root}; run scripts/mpsa_fetch_eegmmidb.py first")
    return files


def bandpass(signal: np.ndarray, sfreq: float, lo: float, hi: float, causal: bool = False) -> np.ndarray:
    """Zero-phase (retrospective) or causal one-pass band-pass.

    Retrospective filtering is used only for decoding experiments and is labelled
    as such; prospective forecasting uses the causal path.
    """
    from scipy.signal import butter, filtfilt, lfilter

    nyq = sfreq / 2.0
    b, a = butter(4, [lo / nyq, min(hi / nyq, 0.99)], btype="band")
    if causal:
        return lfilter(b, a, signal, axis=-1).astype(np.float32)
    return filtfilt(b, a, signal, axis=-1).astype(np.float32)
