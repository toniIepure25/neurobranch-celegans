"""Canonical, dataset-specific loaders for the V12 exploratory laboratory.

The loaders do not repair provenance.  Each record carries an explicit
information contract, prior-exposure label, and eligible claim level.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[4]
BASK = REPO / "neurobranch-celegans" / "data" / "external" / "p5_baskoylu"
ATANAS = REPO / "neurobranch-celegans" / "data" / "external" / "p5_dandi_cache"
DUNN_ADAPTER = REPO / ".research" / "neurobranch-dunn2025-acquisition" / "tools"
DUNN_SAMPLES = Path(r"C:\NeuroBranch-data\dunn2025-acquisition")


@dataclass
class Recording:
    dataset: str
    recording_id: str
    animal_id: str | None
    Y: np.ndarray  # [T, N], model units (not necessarily physical)
    t: np.ndarray  # seconds, per frame
    velocity: np.ndarray | None = None
    reversal: np.ndarray | None = None
    labels: tuple[str, ...] = ()
    raw_neurons: int = 0
    panel: str = ""
    trace_units: str = ""
    preprocessing: str = ""
    prior_exposure: str = ""
    claim_level: str = ""
    animal_independence: str = "unresolved"
    notes: tuple[str, ...] = ()

    @property
    def n_frames(self) -> int:
        return int(self.Y.shape[0])

    @property
    def n_units(self) -> int:
        return int(self.Y.shape[1])

    @property
    def dt(self) -> float:
        return float(np.median(np.diff(self.t)))


def _zprefix(Y: np.ndarray, warmup: int) -> np.ndarray:
    mu = np.nanmean(Y[:warmup], axis=0)
    sd = np.nanstd(Y[:warmup], axis=0) + 1e-8
    return (Y - mu) / sd


def load_baskoylu() -> tuple[list[Recording], dict[str, Any]]:
    """27 animals, 23-class panel, causal prefix z-score.

    The panel is the V9/V10/V11 reproduction panel (TSV class maps, 23 classes
    common to all recordings).  Averaging within a class destroys cell identity
    but preserves a coarser population coordinate.  Raw GCaMP is the source.
    """
    if str(REPO / "neurobranch-hsd" / "src") not in sys.path:
        sys.path.insert(0, str(REPO / "neurobranch-hsd" / "src"))
    from neurobranch.v10.biology import load_baskoylu as _load

    data, meta, labels = _load(
        trace_key="trace_array_original",
        panel="class",
        warmup=320,
        scale="warmup",
        class_source="tsv",
    )
    recs: list[Recording] = []
    for aid in sorted(data):
        with h5py.File(BASK / f"{aid}-cudata.h5", "r") as f:
            t = np.asarray(f["timing/timestamp_confocal"][:], float).ravel()
            vel = np.asarray(f["behavior/velocity"][:], float).ravel()
            rev = np.asarray(f["behavior/reversal_vec"][:], float).ravel()
        Y = np.asarray(data[aid], float)
        if not (len(t) == len(vel) == len(rev) == len(Y)):
            raise ValueError(f"Baskoylu length mismatch {aid}")
        recs.append(
            Recording(
                dataset="baskoylu2026",
                recording_id=aid,
                animal_id=aid,
                Y=Y,
                t=t - t[0],
                velocity=vel,
                reversal=rev,
                labels=tuple(labels),
                raw_neurons=int(meta[aid]["n_roi"]),
                panel="23 neuron-class means",
                trace_units="raw GCaMP, prefix z-score",
                preprocessing="class mean; first-320-frame z-score; no future scaling",
                prior_exposure="NeuroBranch V9-V11 used this dataset; not independent",
                claim_level="L1 retrospective within-recording; animal known",
                animal_independence="one recording per animal in this deposit; developmental use",
                notes=(
                    "trace_array_original is raw GCaMP; trace_array is a full-recording z-score and is not used",
                    "events and timestamps are per confocal frame",
                    "class averaging is not cell-level identity",
                ),
            )
        )
    audit = {
        "dataset": "Baskoylu & Flavell 2026",
        "doi": "10.5061/dryad.w9ghx3g4v",
        "license": "CC0-1.0",
        "n_recordings": len(recs),
        "n_animals": len({r.animal_id for r in recs}),
        "n_panel": len(labels),
        "panel": list(labels),
        "frames_per_recording": sorted({r.n_frames for r in recs}),
        "median_dt_s": float(np.median([r.dt for r in recs])),
        "prior_exposure": "all animals previously analysed",
        "independence": "recording-level and animal-known, but not untouched",
    }
    return recs, audit


def load_atanas() -> tuple[list[Recording], dict[str, Any]]:
    """38 animals, 147-ish ROI panel, selected NWB arrays already cached.

    The processed trace has full-recording bleach correction and interpolation
    upstream.  We use a prefix z-score for modelling but do not call the input
    prospective: a future-informed upstream preprocessing step cannot be undone
    by prefix scaling.
    """
    recs: list[Recording] = []
    for npz in sorted(ATANAS.glob("*.npz")):
        mpath = npz.with_suffix(".json")
        if not mpath.exists():
            continue
        meta = json.loads(mpath.read_text(encoding="utf-8"))
        with np.load(npz, allow_pickle=True) as z:
            c = np.asarray(z["calcium"], float)
            lab = tuple(str(x) for x in z["labels"])
            t = np.asarray(z["neural_time"], float).ravel()
            vel = np.asarray(z["velocity"], float).ravel()
            ang = np.asarray(z["angular_velocity"], float).ravel()
            rev = np.asarray(z["reversal"], float).ravel()
        if len(t) != len(c) or len(vel) != len(c):
            raise ValueError(f"Atanas length mismatch {npz.name}")
        Y = _zprefix(c, min(300, len(c)))
        subject = str(meta.get("subject", npz.stem))
        recs.append(
            Recording(
                dataset="atanas2023",
                recording_id=subject,
                animal_id=subject,
                Y=Y,
                t=t - t[0],
                velocity=vel,
                reversal=rev,
                labels=lab,
                raw_neurons=int(c.shape[1]),
                panel="identity-labelled ROI panel (not class-averaged)",
                trace_units="processed SignalCalciumImResponseSeries; prefix z-score",
                preprocessing="upstream ROI/background/bleach/interpolation; first-300-frame z-score",
                prior_exposure="all 38 animals used in P5/P6/P7; P5 negative",
                claim_level="L1/L3 exploratory reanalysis only; not independent confirmation",
                animal_independence="verified one animal per NWB asset; cohort previously analysed",
                notes=(
                    "SignalRawFluor aliases the processed series in the probed asset",
                    "angular velocity is a centered 15 s filter and is not used as a causal feature",
                    "behaviour labels are independently measured but not experimentally controlled",
                ),
            )
        )
        # Store angular only in audit; causal behaviour models exclude it.
        recs[-1].notes = recs[-1].notes + (f"angular_finite={bool(np.isfinite(ang).all())}",)
    audit = {
        "dataset": "Atanas et al. 2023",
        "doi": "10.1016/j.cell.2023.07.035",
        "n_recordings": len(recs),
        "n_animals": len({r.animal_id for r in recs}),
        "n_units_range": [min(r.n_units for r in recs), max(r.n_units for r in recs)],
        "n_common_labels": len(set.intersection(*[set(r.labels) for r in recs])),
        "median_dt_s": float(np.median([r.dt for r in recs])),
        "prior_exposure": "all animals used in P5/P6/P7; P5 negative",
        "independence": "no untouched animal; ineligible for L4",
    }
    return recs, audit


def load_dunn() -> tuple[list[Recording], dict[str, Any]]:
    """Two development samples, frame-indexed, no animal identity.

    No forecasting score is computed from these recordings.  They contribute
    descriptive spectral/autocorrelation diagnostics only.
    """
    if str(DUNN_ADAPTER) not in sys.path:
        sys.path.insert(0, str(DUNN_ADAPTER))
    from dunn2025_adapter import load_recording  # type: ignore

    recs: list[Recording] = []
    for pkl in sorted(DUNN_SAMPLES.glob("*.pkl")):
        r = load_recording(pkl, strict=False)
        Y = _zprefix(np.asarray(r.dff, float), min(200, r.dff.shape[0]))
        recs.append(
            Recording(
                dataset="dunn2025",
                recording_id=r.recording_id,
                animal_id=None,
                Y=Y,
                t=np.asarray(r.timestamps_s, float),
                labels=tuple(x or "" for x in r.neuron_identity),
                raw_neurons=int(r.dff.shape[1]),
                panel="within-recording ROI panel",
                trace_units="processed gce_quant; unknown baseline; prefix z-score",
                preprocessing="upstream gce_quant; first-200-volume z-score",
                prior_exposure="two samples inspected as development resources",
                claim_level="L0/L1 descriptive diagnostics only; no animal-level claim",
                animal_independence="0 verified animals",
                notes=(
                    "animal_id unresolved; subject_id is a recording timestamp",
                    "gce_quant uses a per-time-point local background ratio",
                    "frame_time_list has 12 plane times per volume; mapping not owner-verified",
                ),
            )
        )
    audit = {
        "dataset": "Dunn et al. 2025",
        "doi": "10.1016/j.cub.2025.10.018",
        "n_recordings_available": 95,
        "n_local_samples": len(recs),
        "n_verified_animals": 0,
        "animal_key": "UNRESOLVED",
        "normalization": "gce_quant; baseline window undocumented",
        "prior_exposure": "development samples only; cohort not analysed",
    }
    return recs, audit


def chronological_indices(n: int, train: float = 0.60, val: float = 0.15) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Contiguous, purged chronological segments.  No window crosses a boundary."""
    a = int(np.floor(train * n))
    b = int(np.floor((train + val) * n))
    return np.arange(0, a), np.arange(a, b), np.arange(b, n)


def build_common_label_panel(recs: list[Recording], min_animals: int | None = None) -> tuple[np.ndarray, list[str]]:
    """Columns of unique shared labels; duplicate labels within an animal are dropped."""
    if not recs:
        raise ValueError("no recordings")
    counts: dict[str, int] = {}
    for rec in recs:
        for lab in set(rec.labels):
            if lab:
                counts[lab] = counts.get(lab, 0) + 1
    need = len(recs) if min_animals is None else min_animals
    names = sorted(k for k, v in counts.items() if v >= need)
    cols = []
    for rec in recs:
        pos = {lab: i for i, lab in enumerate(rec.labels)}
        cols.append([pos[n] for n in names if rec.labels.count(n) == 1])
    keep = [j for j in range(len(names)) if all(j < len(c) for c in cols)]
    names = [names[j] for j in keep]
    return np.array(keep, int), names
