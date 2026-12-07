"""EEG temporal-memory and Markov-deficit experiment on PhysioNet EEGMMIDB (D1).

Resting-state runs R01 (eyes open) and R02 (eyes closed) are used as continuous
series.  For each subject we compute a sliding log band-power vector and ask how
well the future band-power vector (0.5 s and 1.0 s ahead) can be predicted from
contexts of increasing length, with every context compressed to the same latent
dimension and every fold fitted on training subjects only.

Outputs a JSON record consumed by the archive documents.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from neurobranch.mpsa import features as F
from neurobranch.mpsa import metrics as M
from neurobranch.mpsa.data import bandpass, load_manifest
from neurobranch.mpsa.pipeline import (
    concat_subjects,
    grouped_folds,
    inner_folds,
    outer_split,
    select_and_fit_ridge,
    target_variance,
)

CONTEXTS = {"A0_current": 1, "A1_0.5s": 2, "A2_1s": 4, "A2b_2s": 8, "A2c_4s": 16}
HORIZONS = {"h1_0.25s": 1, "h2_0.5s": 2, "h4_1.0s": 4}
LMAX = 16
K_LATENT = 16
RUNS = ("R01", "R02")


def subject_series(path_root: Path, subject: str, run: str, win: float, step: float) -> np.ndarray:
    from neurobranch.mpsa.data import read_run

    path = path_root / subject / f"{subject}{run}.edf"
    r = read_run(path)
    sig = bandpass(r.signal, r.sfreq, 1.0, 45.0, causal=True)
    return F.bandpower_series(sig, r.sfreq, win=win, step=step)


def build_arrays(series: dict[tuple[str, str], np.ndarray], horizon: int):
    """Return per-subject X/Y for every context length plus multiscale and persistence."""
    xs: dict[str, dict[str, np.ndarray]] = {c: {} for c in CONTEXTS}
    xs["A4_multiscale"] = {}
    ys: dict[str, np.ndarray] = {}
    pers: dict[str, np.ndarray] = {}
    for key, P in series.items():
        subject, _run = key
        t_max = P.shape[0] - horizon
        idx = np.arange(LMAX - 1, t_max)
        if len(idx) < 10:
            continue
        y = P[idx + horizon]
        parts = []
        for name, L in CONTEXTS.items():
            parts.append((name, F.history_stack(P, idx, L)))
        multi = np.concatenate(
            [
                F.history_stack(P, idx, 1),
                np.stack([P[idx - j] for j in range(4)]).mean(axis=0),
                np.stack([P[idx - j] for j in range(16)]).mean(axis=0),
            ],
            axis=1,
        )
        if subject in ys:
            ys[subject] = np.concatenate([ys[subject], y])
            pers[subject] = np.concatenate([pers[subject], P[idx]])
            for name, block in parts:
                prev = xs[name].get(subject, np.empty((0, block.shape[1]), dtype=np.float32))
                xs[name][subject] = np.concatenate([prev, block.astype(np.float32)])
            prev_multi = xs["A4_multiscale"].get(subject, np.empty((0, multi.shape[1]), dtype=np.float32))
            xs["A4_multiscale"][subject] = np.concatenate([prev_multi, multi.astype(np.float32)])
        else:
            ys[subject] = y
            pers[subject] = P[idx]
            for name, block in parts:
                xs[name][subject] = block.astype(np.float32)
            xs["A4_multiscale"][subject] = multi.astype(np.float32)
    return xs, ys, pers


def run_horizon(xs, ys, pers, subjects, fold_map, horizon_name):
    results = {}
    for fold in range(5):
        train, test = outer_split(fold_map, fold)
        train = [s for s in train if s in ys]
        test = [s for s in test if s in ys]
        ref_var = target_variance(ys, train)
        for name, x_by_subject in xs.items():
            pca = F.PCATransform(K_LATENT).fit(concat_subjects(x_by_subject, train))
            xtr = {s: pca.transform(x_by_subject[s]) for s in train}
            xte = {s: pca.transform(x_by_subject[s]) for s in test}
            alpha, pred = select_and_fit_ridge({**xtr, **xte}, ys, train, test, alphas=(0.01, 0.1, 1.0, 10.0, 100.0))
            offset = 0
            for s in test:
                n = len(ys[s])
                sl = slice(offset, offset + n)
                nmse = M.normalized_mse(ys[s], pred[sl], ref_var)
                results.setdefault(name, {}).setdefault(s, []).append(
                    {"nmse": nmse, "alpha": alpha, "fold": fold, "n": n}
                )
                offset += n
        # Capacity controls: larger latent for long contexts, and raw features without PCA.
        for control_name, (source_name, k) in {
            "A2c_4s_k64": ("A2c_4s", 64),
        }.items():
            x_by_subject = xs[source_name]
            pca = F.PCATransform(k).fit(concat_subjects(x_by_subject, train))
            xtr = {s: pca.transform(x_by_subject[s]) for s in train}
            xte = {s: pca.transform(x_by_subject[s]) for s in test}
            alpha, pred = select_and_fit_ridge({**xtr, **xte}, ys, train, test, alphas=(0.01, 0.1, 1.0, 10.0, 100.0))
            offset = 0
            for s in test:
                n = len(ys[s])
                nmse = M.normalized_mse(ys[s], pred[offset : offset + n], ref_var)
                results.setdefault(control_name, {}).setdefault(s, []).append(
                    {"nmse": nmse, "alpha": alpha, "fold": fold, "n": n}
                )
                offset += n
        for control_name, source_name in {"raw_A0": "A0_current", "raw_A2b_2s": "A2b_2s"}.items():
            x_by_subject = xs[source_name]
            xtr = {s: x_by_subject[s] for s in train}
            xte = {s: x_by_subject[s] for s in test}
            alpha, pred = select_and_fit_ridge({**xtr, **xte}, ys, train, test, alphas=(0.1, 1.0, 10.0, 100.0))
            offset = 0
            for s in test:
                n = len(ys[s])
                nmse = M.normalized_mse(ys[s], pred[offset : offset + n], ref_var)
                results.setdefault(control_name, {}).setdefault(s, []).append(
                    {"nmse": nmse, "alpha": alpha, "fold": fold, "n": n}
                )
                offset += n
        # Persistence on the same origins.
        for s in test:
            nmse = M.normalized_mse(ys[s], pers[s], ref_var)
            results.setdefault("P0_persistence", {}).setdefault(s, []).append(
                {"nmse": nmse, "alpha": None, "fold": fold, "n": len(ys[s])}
            )
    # Reduce folds: average per-subject NMSE over the single fold that tested it.
    summary = {}
    for name, per in results.items():
        values = np.array([np.mean([r["nmse"] for r in rows]) for rows in per.values()])
        alphas = [r["alpha"] for rows in per.values() for r in rows if r["alpha"] is not None]
        summary[name] = {
            "mean_nmse": float(values.mean()),
            "median_nmse": float(np.median(values)),
            "sem": float(values.std(ddof=1) / np.sqrt(len(values))),
            "ci95": list(M.bootstrap_ci(values)),
            "per_subject": {s: float(np.mean([r["nmse"] for r in rows])) for s, rows in per.items()},
            "selected_alphas": sorted(set(alphas)),
            "n_subjects": int(len(values)),
        }
    return summary


def run_markov(series, horizon=2, k_state=8, tag_suffix=""):
    """M0..M3: does latent history help beyond the current latent state?"""
    # Build current-observation latent and its lags, plus the full-history reference.
    z_series = {}
    y_series = {}
    for key, P in series.items():
        subject, _run = key
        idx = np.arange(LMAX - 1, P.shape[0] - horizon)
        y_series.setdefault(subject, []).append(P[idx + horizon])
        z_series.setdefault(subject, []).append((P, idx))
    ys = {s: np.concatenate(v) for s, v in y_series.items()}
    fold_map = grouped_folds(sorted(ys), k=5, seed=20261207)
    configs = {f"M0_state{tag_suffix}": 0, f"M1_plus1lag{tag_suffix}": 1, f"M2_plus3lags{tag_suffix}": 3}
    results = {}
    for fold in range(5):
        train, test = outer_split(fold_map, fold)
        train = [s for s in train if s in ys]
        test = [s for s in test if s in ys]
        ref_var = target_variance(ys, train)
        # PCA of current band-power, fitted on training origins.
        current = {s: np.concatenate([P[idx] for P, idx in z_series[s]]) for s in ys}
        pca = F.PCATransform(k_state).fit(concat_subjects(current, train))
        z = {s: pca.transform(current[s]) for s in ys}
        offsets = {}
        acc = 0
        for s in train + test:
            offsets[s] = (acc, acc + len(ys[s]))
            acc += len(ys[s])
        for name, n_lags in configs.items():
            xtr = {s: _lagged(z[s], n_lags) for s in train}
            xte = {s: _lagged(z[s], n_lags) for s in test}
            alpha, pred = select_and_fit_ridge({**xtr, **xte}, ys, train, test, alphas=(0.01, 0.1, 1.0, 10.0, 100.0))
            off = 0
            for s in test:
                n = len(ys[s])
                results.setdefault(name, {}).setdefault(s, []).append(
                    {"nmse": M.normalized_mse(ys[s], pred[off : off + n], ref_var), "alpha": alpha}
                )
                off += n
        # M3: full 4 s history compressed to 64 dims.
        xfull = {}
        for s in ys:
            blocks = [F.history_stack(P, idx, 16) for P, idx in z_series[s]]
            xfull[s] = np.concatenate(blocks)
        pca3 = F.PCATransform(64).fit(concat_subjects(xfull, train))
        xtr = {s: pca3.transform(xfull[s]) for s in train}
        xte = {s: pca3.transform(xfull[s]) for s in test}
        alpha, pred = select_and_fit_ridge({**xtr, **xte}, ys, train, test, alphas=(0.1, 1.0, 10.0, 100.0))
        off = 0
        for s in test:
            n = len(ys[s])
            results.setdefault(f"M3_observed_history{tag_suffix}", {}).setdefault(s, []).append(
                {"nmse": M.normalized_mse(ys[s], pred[off : off + n], ref_var), "alpha": alpha}
            )
            off += n
    summary = {}
    for name, per in results.items():
        values = np.array([np.mean([r["nmse"] for r in rows]) for rows in per.values()])
        summary[name] = {
            "mean_nmse": float(values.mean()),
            "ci95": list(M.bootstrap_ci(values)),
            "n_subjects": int(len(values)),
            "per_subject": {s: float(np.mean([r["nmse"] for r in rows])) for s, rows in per.items()},
        }
    return summary


def _lagged(z: np.ndarray, n_lags: int) -> np.ndarray:
    """Concatenate the current latent with its last ``n_lags`` values.

    Lagged rows at the start of a subject's sequence are zero-padded; those rows
    are a small minority and are identical for every configuration.
    """
    if n_lags == 0:
        return z.copy()
    parts = [z]
    for j in range(1, n_lags + 1):
        pad = np.zeros((j, z.shape[1]), dtype=z.dtype)
        parts.append(np.concatenate([pad, z[:-j]], axis=0))
    return np.concatenate(parts, axis=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/external/eegmmidb-1.0.0")
    ap.add_argument("--manifest", default=".research/neurobranch-mpsa/raw/eegmmidb_subset_manifest.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--win", type=float, default=0.5)
    ap.add_argument("--step", type=float, default=0.25)
    args = ap.parse_args()

    manifest = load_manifest(Path(args.manifest))
    subjects = sorted({e["subject"] for e in manifest["entries"]})
    root = Path(args.data)
    series = {}
    for s in subjects:
        for run in RUNS:
            if not (root / s / f"{s}{run}.edf").exists():
                continue
            series[(s, run)] = subject_series(root, s, run, args.win, args.step)

    record = {
        "dataset": "physionet-eegmmidb",
        "version": "1.0.0",
        "runs": list(RUNS),
        "window_seconds": args.win,
        "step_seconds": args.step,
        "latent_dim": K_LATENT,
        "horizons": {},
        "markov": {},
        "n_subjects": len(subjects),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for hname, h in HORIZONS.items():
        xs, ys, pers = build_arrays(series, h)
        folds = grouped_folds(sorted(ys), k=5, seed=20261207)
        record["horizons"][hname] = run_horizon(xs, ys, pers, sorted(ys), folds, hname)
        print(f"done {hname}")
        out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    record["markov"] = run_markov(series)
    print("done markov")
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    record["markov_k64"] = run_markov(series, k_state=64, tag_suffix="_k64")
    print("done markov k64")
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
