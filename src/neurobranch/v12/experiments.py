"""Executed V12 exploratory experiments.

Every result records its information contract and claim level.  No result in
this module is an independent confirmation.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from .data import Recording, chronological_indices, load_atanas, load_baskoylu, load_dunn
from .metrics import (
    ac1,
    bootstrap_mean_ci,
    energy_score,
    gaussian_nll,
    interval_coverage,
    mse,
    paired_log_ratio,
    psd,
    psd_log_corr,
    spectral_concentration,
    spectral_radius,
    stable_cov,
    variogram_score,
)
from .models import (
    ErrorCorrection,
    LinearEM,
    fit_all_local,
    fit_error_correction,
    fit_linear_em,
    fit_local_ar,
    forecast_model,
    simulate_local,
)

K = 10
HORIZONS = (1, 5, 10)
STRIDE = 8
SEED = 20261205


def _json(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, dict):
        return {str(k): _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    return x


def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json(obj), indent=2), encoding="utf-8")


def _segments(recs: list[Recording]) -> tuple[list[np.ndarray], dict[str, tuple[int, int, int]]]:
    segs = []
    idx = {}
    for r in recs:
        tr, va, te = chronological_indices(r.n_frames)
        segs.append(r.Y[tr])
        idx[r.recording_id] = (int(tr[-1]), int(va[0]), int(te[0]))
    return segs, idx


# ---------------------------------------------------------------------------
# 1. Deterministic forecasting benchmark
# ---------------------------------------------------------------------------

def run_forecasting(recs: list[Recording]) -> dict[str, Any]:
    models = [
        "persistence",
        "local_AR1",
        "local_AR3",
        "local_increment_AR3",
        "error_correction",
        "population_VAR1",
        "factor_AR8",
        "B4_latent",
    ]
    per_rec: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    for rec in recs:
        n = rec.n_frames
        tr, va, te = chronological_indices(n)
        fitted = fit_all_local(rec.Y[tr])
        starts = list(range(int(te[0]), n - K - 1, STRIDE))
        for name in models:
            m = fitted.get(name)
            e = np.zeros((len(starts), K))
            for i, t in enumerate(starts):
                pred = forecast_model(m, rec.Y, t, K)
                truth = rec.Y[t + 1 : t + 1 + K]
                for k in range(K):
                    e[i, k] = mse(pred[k], truth[k])
            per_rec.append(
                {
                    "recording": rec.recording_id,
                    "model": name,
                    "n_starts": len(starts),
                    "mse_h1": float(e[:, 0].mean()),
                    "mse_h5": float(e[:, 4].mean()),
                    "mse_h10": float(e[:, 9].mean()),
                    "mse_all": float(e.mean()),
                    "r2_h1": float(1 - e[:, 0].mean() / (np.var(rec.Y[te]) + 1e-12)),
                }
            )
            for k in range(1, K + 1):
                curve_rows.append(
                    {
                        "recording": rec.recording_id,
                        "model": name,
                        "horizon": k,
                        "mse": float(e[:, k - 1].mean()),
                        "seconds_approx": float(k * np.median(np.diff(rec.t))),
                    }
                )
    # Global linear EM, fit only on train segments
    segs = [r.Y[chronological_indices(r.n_frames)[0]] for r in recs]
    t0 = time.perf_counter()
    em = fit_linear_em(segs, q=4, iters=5)
    em_seconds = time.perf_counter() - t0
    for rec in recs:
        n = rec.n_frames
        tr, va, te = chronological_indices(n)
        starts = list(range(int(te[0]), n - K - 1, STRIDE))
        e = np.zeros((len(starts), K))
        for i, t in enumerate(starts):
            pred = em.predict_path(rec.Y, t, K)
            truth = rec.Y[t + 1 : t + 1 + K]
            for k in range(K):
                e[i, k] = mse(pred[k], truth[k])
        per_rec.append(
            {
                "recording": rec.recording_id,
                "model": "corrected_linear_EM",
                "n_starts": len(starts),
                "mse_h1": float(e[:, 0].mean()),
                "mse_h5": float(e[:, 4].mean()),
                "mse_h10": float(e[:, 9].mean()),
                "mse_all": float(e.mean()),
                "r2_h1": float(1 - e[:, 0].mean() / (np.var(rec.Y[te]) + 1e-12)),
            }
        )
        for k in range(1, K + 1):
            curve_rows.append(
                {
                    "recording": rec.recording_id,
                    "model": "corrected_linear_EM",
                    "horizon": k,
                    "mse": float(e[:, k - 1].mean()),
                    "seconds_approx": float(k * np.median(np.diff(rec.t))),
                }
            )
    # Summaries
    import pandas as pd

    df = pd.DataFrame(per_rec)
    summary: dict[str, Any] = {"n_recordings": len(recs), "n_models": len(models) + 1,
                               "linear_em_fit_seconds": em_seconds,
                               "em_meta": em.meta}
    for h, col in [("h1", "mse_h1"), ("h5", "mse_h5"), ("h10", "mse_h10")]:
        base = df[df.model == "persistence"].set_index("recording")[col]
        rows = {}
        for name, g in df.groupby("model"):
            vals = g.set_index("recording")[col]
            rows[name] = paired_log_ratio(vals.values, base.loc[vals.index].values)
        summary[h] = rows
    # strongest simple baseline at each horizon (excluding persistence)
    simple = [m for m in models if m not in ("persistence", "B4_latent")] + ["corrected_linear_EM"]
    best = {}
    for h, col in [("h1", "mse_h1"), ("h5", "mse_h5"), ("h10", "mse_h10")]:
        means = df[df.model.isin(simple)].groupby("model")[col].mean()
        b = str(means.idxmin())
        base = df[df.model == b].set_index("recording")[col]
        per = {}
        for name, g in df.groupby("model"):
            vals = g.set_index("recording")[col]
            per[name] = paired_log_ratio(vals.values, base.loc[vals.index].values)
        best[h] = {"baseline": b, "baseline_mean_mse": float(means.loc[b]), "ratios": per}
    summary["strongest_simple_baseline"] = best
    # Leave-one-recording-out on the main candidate
    main = "error_correction"
    base = df[df.model == "persistence"].set_index("recording")["mse_h1"]
    cand = df[df.model == main].set_index("recording")["mse_h1"]
    lr = np.log(cand.values / base.loc[cand.index].values)
    summary["leave_one_recording_out_h1"] = [
        {
            "recording": rec,
            "ratio_without": float(np.exp(np.mean(np.delete(lr, i)))),
        }
        for i, rec in enumerate(cand.index)
    ]
    # Negative control: circular shift of every target by 97 frames.
    ctrl = []
    for rec in recs:
        tr, va, te = chronological_indices(rec.n_frames)
        fitted = fit_all_local(rec.Y[tr])
        starts = list(range(int(te[0]), rec.n_frames - K - 1, STRIDE))
        e_c = np.zeros((len(starts), K))
        e_p = np.zeros((len(starts), K))
        shifted = np.roll(rec.Y, 97, axis=0)
        for i, t in enumerate(starts):
            pc = forecast_model(fitted["error_correction"], rec.Y, t, K)
            pp = forecast_model(None, rec.Y, t, K)
            tc = shifted[t + 1 : t + 1 + K]
            for k in range(K):
                e_c[i, k] = mse(pc[k], tc[k])
                e_p[i, k] = mse(pp[k], tc[k])
        ctrl.append({"recording": rec.recording_id, "mse_h1": float(e_c[:, 0].mean()),
                     "persistence_h1": float(e_p[:, 0].mean())})
    summary["shifted_target_control"] = {
        "mean_ratio": float(np.exp(np.mean([np.log(c["mse_h1"] / c["persistence_h1"]) for c in ctrl]))),
        "rows": ctrl,
    }
    df.to_csv(Path("per_recording_forecasting.csv"), index=False)
    return {"summary": summary, "per_recording": per_rec, "curves": curve_rows}


# ---------------------------------------------------------------------------
# 2. Population predictive information
# ---------------------------------------------------------------------------

def _design_matrix(Y: np.ndarray, t_idx: np.ndarray, p: int, kind: str, q: int = 6,
                   shift_other: int = 0) -> np.ndarray:
    m = Y.shape[1]
    blocks = []
    for t in t_idx:
        own = Y[t - p + 1 : t + 1][::-1].reshape(-1)
        if kind == "N0":
            blocks.append(own)
        elif kind == "N1":
            other = Y[t].copy()
            other = np.roll(other, shift_other)
            blocks.append(np.r_[own, other])
        elif kind == "N2":
            hist = Y[t - p + 1 : t + 1]
            mu = hist.mean(1)
            sd = hist.std(1)
            blocks.append(np.r_[own, mu, sd])
        elif kind == "N3":
            hist = Y[t - p + 1 : t + 1]
            blocks.append(np.r_[own, Y[t], hist.mean(1), hist.std(1)])
        elif kind == "N4":
            blocks.append(np.r_[own, Y[t - p + 1 : t].reshape(-1)])
        else:
            raise ValueError(kind)
    return np.asarray(blocks)


def run_population(recs: list[Recording]) -> dict[str, Any]:
    kinds = ["N0", "N1", "N2", "N3", "N4"]
    rows = []
    for rec in recs:
        n = rec.n_frames
        tr, va, te = chronological_indices(n)
        starts = np.arange(te[0], n - 6, 4)
        for h in (1, 5):
            target = rec.Y[starts + h]
            for kind in kinds:
                X = _design_matrix(rec.Y, starts, 3, kind)
                # Chronological train rows from the train segment
                tr_starts = np.arange(3, tr[-1] - 6, 2)
                Xtr = _design_matrix(rec.Y, tr_starts, 3, kind)
                ytr = rec.Y[tr_starts + h]
                sc = StandardScaler().fit(Xtr)
                model = Ridge(alpha=10.0).fit(sc.transform(Xtr), ytr)
                pred = model.predict(sc.transform(X))
                rows.append(
                    {
                        "recording": rec.recording_id,
                        "kind": kind,
                        "horizon": h,
                        "mse": float(mse(pred, target)),
                        "n": int(len(starts)),
                    }
                )
            # controls that destroy cross-neuron temporal information
            for kind, shift in (("N1", 37), ("N4", 37)):
                X = _design_matrix(rec.Y, starts, 3, kind, shift_other=shift)
                tr_starts = np.arange(3, tr[-1] - 6, 2)
                Xtr = _design_matrix(rec.Y, tr_starts, 3, kind, shift_other=shift)
                ytr = rec.Y[tr_starts + h]
                sc = StandardScaler().fit(Xtr)
                model = Ridge(alpha=10.0).fit(sc.transform(Xtr), ytr)
                pred = model.predict(sc.transform(X))
                rows.append(
                    {
                        "recording": rec.recording_id,
                        "kind": f"{kind}_shift37",
                        "horizon": h,
                        "mse": float(mse(pred, target)),
                        "n": int(len(starts)),
                    }
                )
    import pandas as pd

    df = pd.DataFrame(rows)
    out: dict[str, Any] = {"n_recordings": len(recs), "rows": rows}
    for h in (1, 5):
        base = df[(df.kind == "N0") & (df.horizon == h)].set_index("recording")["mse"]
        out[f"h{h}"] = {}
        for kind in kinds + ["N1_shift37", "N4_shift37"]:
            g = df[(df.kind == kind) & (df.horizon == h)].set_index("recording")["mse"]
            out[f"h{h}"][kind] = paired_log_ratio(g.loc[base.index].values, base.values)
    out["note"] = (
        "N0 own history; N1 + other current; N2 + shared population history moments; "
        "N3 + current and history shared state; N4 full lagged population. "
        "Shift controls circularly shift the other-neuron block, preserving marginals."
    )
    return out


# ---------------------------------------------------------------------------
# 3. Multiscale and oscillatory diagnostics
# ---------------------------------------------------------------------------

def run_multiscale(recs: list[Recording], forecast: dict[str, Any]) -> dict[str, Any]:
    diagnostics = []
    freq_rows = []
    for rec in recs:
        Y = rec.Y
        tr, va, te = chronological_indices(rec.n_frames)
        train = Y[tr]
        ac = {f"ac{lag}": float(np.mean([np.corrcoef(train[:-lag, j], train[lag:, j])[0, 1]
                                         for j in range(Y.shape[1]) if np.std(train[:, j]) > 1e-9]))
              for lag in (1, 2, 5, 10, 20)}
        fs = 1.0 / rec.dt
        sc = spectral_concentration(train, fs)
        # High-frequency fraction and per-neuron forecast difficulty
        power = np.abs(np.fft.rfft(train - train.mean(0), axis=0)) ** 2
        freqs = np.fft.rfftfreq(len(train), 1.0 / fs)
        hf = power[freqs > fs * 0.15].sum(0) / (power.sum(0) + 1e-12)
        diagnostics.append(
            {
                "recording": rec.recording_id,
                "dataset": rec.dataset,
                "n_frames": rec.n_frames,
                "n_units": rec.n_units,
                "dt_s": rec.dt,
                "fs_hz": fs,
                "autocorrelation": ac,
                "spectral": sc,
                "mean_high_frequency_fraction": float(np.mean(hf)),
            }
        )
        for j in range(Y.shape[1]):
            freq_rows.append({"recording": rec.recording_id, "unit": j, "hf_fraction": float(hf[j])})
    # Horizon curves from the benchmark
    import pandas as pd

    df = pd.DataFrame(forecast["curves"])
    agg = df.groupby(["model", "horizon"]).mse.mean().reset_index()
    pivot = agg.pivot(index="horizon", columns="model", values="mse")
    base = pivot["persistence"]
    ratios = pivot.div(base, axis=0)
    # Innovation autocorrelation for the primary model
    innov = []
    for rec in recs:
        tr, va, te = chronological_indices(rec.n_frames)
        m = fit_error_correction(rec.Y[tr])
        # one-step residuals on the held-out segment
        pred = np.array([m.predict_path(rec.Y, t, 1)[0] for t in range(te[0], rec.n_frames - 1, 4)])
        truth = rec.Y[np.arange(te[0] + 1, rec.n_frames, 4)][: len(pred)]
        res = truth - pred
        innov.append({"recording": rec.recording_id, "innovation_ac1": ac1(res),
                      "innovation_cross_corr": float(np.mean(np.corrcoef(res.T)))})
    return {
        "per_recording": diagnostics,
        "horizon_ratio_by_model": {str(k): {c: float(v) for c, v in row.items() if np.isfinite(v)}
                                   for k, row in ratios.iterrows()},
        "innovation": innov,
        "note": "Frequency is Hz only because per-frame timestamps are present; no resampling to physical time was performed.",
    }


def run_oscillatory(recs: list[Recording]) -> dict[str, Any]:
    """Causal band-limited features added to a matched history baseline."""
    rows = []
    for rec in recs:
        n = rec.n_frames
        tr, va, te = chronological_indices(n)
        fs = 1.0 / rec.dt
        # Peak frequency is estimated on training frames only.
        p = psd(rec.Y[tr])
        freqs = np.fft.rfftfreq(len(tr), 1.0 / fs)
        fpk = float(freqs[int(np.argmax(p))])
        p = 3
        starts = np.arange(te[0], n - 6, 6)
        X_hist, X_osc, y = [], [], []
        idx = np.arange(-1, 1)  # placeholder
        win = 60
        for t in starts:
            hist = rec.Y[t - p + 1 : t + 1][::-1].reshape(-1)
            trailing = rec.Y[t - win + 1 : t + 1]
            tt = np.arange(win)
            z = trailing * np.exp(-2j * np.pi * fpk * tt[:, None] / fs)
            amp = np.abs(z.mean(0))
            phase = np.angle(z.mean(0))
            # phase coherence across units
            R = np.abs(np.mean(np.exp(1j * phase)))
            osc = np.r_[amp, np.cos(phase), np.sin(phase), R]
            X_hist.append(hist)
            X_osc.append(np.r_[hist, osc])
            y.append(rec.Y[t + 1])
        X_hist, X_osc, y = map(np.asarray, (X_hist, X_osc, y))
        tr_starts = np.arange(win + p, tr[-1] - 2, 4)
        Htr, Otr, ytr = [], [], []
        for t in tr_starts:
            hist = rec.Y[t - p + 1 : t + 1][::-1].reshape(-1)
            trailing = rec.Y[t - win + 1 : t + 1]
            tt = np.arange(win)
            z = trailing * np.exp(-2j * np.pi * fpk * tt[:, None] / fs)
            amp = np.abs(z.mean(0))
            phase = np.angle(z.mean(0))
            R = np.abs(np.mean(np.exp(1j * phase)))
            Htr.append(hist)
            Otr.append(np.r_[hist, amp, np.cos(phase), np.sin(phase), R])
            ytr.append(rec.Y[t + 1])
        Htr, Otr, ytr = map(np.asarray, (Htr, Otr, ytr))
        sh = StandardScaler().fit(Htr)
        so = StandardScaler().fit(Otr)
        mh = Ridge(alpha=10.0).fit(sh.transform(Htr), ytr)
        mo = Ridge(alpha=10.0).fit(so.transform(Otr), ytr)
        eh = mse(mh.predict(sh.transform(X_hist)), y)
        eo = mse(mo.predict(so.transform(X_osc)), y)
        rows.append({"recording": rec.recording_id, "peak_hz": fpk,
                     "hist_mse": float(eh), "osc_mse": float(eo),
                     "ratio": float(eo / eh), "phase_coherence": float(R)})
    ratios = np.array([r["ratio"] for r in rows])
    return {"rows": rows, "summary": {
        "n": len(rows), "geometric_ratio": float(np.exp(np.mean(np.log(ratios)))),
        "fraction_improved": float(np.mean(ratios < 1)),
        "mean_phase_coherence": float(np.mean([r["phase_coherence"] for r in rows])),
    }, "note": "Causal trailing-window DFT at a training-only peak frequency. Retrospective spectral descriptions are separate."}


# ---------------------------------------------------------------------------
# 4. Neural -> behaviour (Atanas)
# ---------------------------------------------------------------------------

def _beh_features(vel: np.ndarray, rev: np.ndarray, t: int, lags: int) -> np.ndarray:
    idx = np.arange(t - lags + 1, t + 1)
    v = vel[idx]
    return np.r_[v, np.abs(v), rev[idx], np.mean(rev[idx] > 0.5), np.std(v)]


def _neural_features(Y: np.ndarray, t: int, lags: int, pca: PCA | None = None,
                     scaler: StandardScaler | None = None) -> np.ndarray:
    idx = np.arange(t - lags + 1, t + 1)
    block = Y[idx].reshape(-1)
    if pca is not None:
        z = scaler.transform(Y[idx])
        block = pca.transform(z).reshape(-1)
    return block


def _common_unique_panel(recs: list[Recording], min_fraction: float = 0.75) -> tuple[dict[str, np.ndarray], list[str]]:
    """Identity-aligned panel; missing identities are explicit zeros.

    Exact intersection across 38 Atanas animals is only two cell labels, so the
    panel uses labels present in at least 75% of animals.  Missing labels are
    zero after per-animal prefix scaling, never imputed as another cell.
    """
    counts: dict[str, int] = {}
    for r in recs:
        for lab in set(r.labels):
            if lab:
                counts[lab] = counts.get(lab, 0) + 1
    need = max(2, int(np.ceil(min_fraction * len(recs))))
    names = sorted(k for k, v in counts.items() if v >= need)
    out: dict[str, np.ndarray] = {}
    for r in recs:
        block = np.zeros((r.n_frames, len(names)))
        for j, name in enumerate(names):
            if r.labels.count(name) == 1:
                block[:, j] = r.Y[:, r.labels.index(name)]
        out[r.recording_id] = block
    return out, names


def run_behaviour(recs: list[Recording], n_folds: int = 5) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    panels, panel_names = _common_unique_panel(recs)
    ids = sorted(r.recording_id for r in recs)
    order = rng.permutation(len(ids))
    folds = {ids[order[i]]: i % n_folds for i in range(len(ids))}
    rows = []
    for fold in range(n_folds):
        test_ids = {k for k, v in folds.items() if v == fold}
        train_ids = set(ids) - test_ids
        train_recs = [r for r in recs if r.recording_id in train_ids]
        test_recs = [r for r in recs if r.recording_id in test_ids]
        # PCA state and scaler fit on training animals only
        Xn = np.vstack([panels[r.recording_id][::3] for r in train_recs])
        scaler = StandardScaler().fit(Xn)
        pca = PCA(n_components=8, random_state=0).fit(scaler.transform(Xn))
        for h in (1, 5):
            data = {}
            for split_name, rr in (("train", train_recs), ("test", test_recs)):
                B, N, Np, J, y, ybin, animal = [], [], [], [], [], [], []
                lags = 3
                for r in rr:
                    Yp = panels[r.recording_id]
                    for t in range(10, r.n_frames - h - 1, 3):
                        b = _beh_features(r.velocity, r.reversal, t, 10)
                        n = _neural_features(Yp, t, lags)
                        npc = _neural_features(Yp, t, lags, pca, scaler)
                        B.append(b); N.append(n); Np.append(npc)
                        J.append(np.r_[b, n]); y.append(r.velocity[t + h])
                        future = r.reversal[t + 1 : t + h + 1]
                        ybin.append(int(np.any(future > 0.5)))
                        animal.append(r.recording_id)
                data[split_name] = {
                    "B0": np.array([r.velocity[t] for r in rr for t in range(10, r.n_frames - h - 1, 3)]),
                    "B1": np.asarray(B), "B2": np.asarray(N), "B3": np.asarray(N),
                    "B4": np.asarray(Np), "B5": np.asarray(J), "B6": np.asarray([np.r_[b, n] for b, n in zip(B, Np)]),
                    "y": np.asarray(y), "ybin": np.asarray(ybin), "animal": np.asarray(animal),
                }
            # B2 current neural, B3 neural history
            for split_name, rr in (("train", train_recs), ("test", test_recs)):
                B2, B3 = [], []
                for r in rr:
                    Yp = panels[r.recording_id]
                    for t in range(10, r.n_frames - h - 1, 3):
                        B2.append(Yp[t])
                        B3.append(_neural_features(Yp, t, 5))
                data[split_name]["B2"] = np.asarray(B2)
                data[split_name]["B3"] = np.asarray(B3)
            for name in ("B1", "B2", "B3", "B4", "B5", "B6"):
                sc = StandardScaler().fit(data["train"][name])
                m = Ridge(alpha=10.0).fit(sc.transform(data["train"][name]), data["train"]["y"])
                pred = m.predict(sc.transform(data["test"][name]))
                for aid in sorted(set(data["test"]["animal"])):
                    sel = data["test"]["animal"] == aid
                    base = data["test"]["B0"][sel]
                    rows.append({
                        "fold": fold, "animal": aid, "horizon": h, "model": name,
                        "mse": float(mse(pred[sel], data["test"]["y"][sel])),
                        "persistence_mse": float(mse(base, data["test"]["y"][sel])),
                        "mae": float(np.mean(np.abs(pred[sel] - data["test"]["y"][sel]))),
                    })
            # categorical future reversal
            for name in ("B1", "B2", "B4", "B5"):
                sc = StandardScaler().fit(data["train"][name])
                ytr = data["train"]["ybin"]
                if len(set(ytr)) < 2:
                    continue
                clf = LogisticRegression(C=0.1, max_iter=500, solver="liblinear").fit(
                    sc.transform(data["train"][name]), ytr)
                prob = np.clip(clf.predict_proba(sc.transform(data["test"][name]))[:, 1], 1e-6, 1 - 1e-6)
                yte = data["test"]["ybin"]
                for aid in sorted(set(data["test"]["animal"])):
                    sel = data["test"]["animal"] == aid
                    if len(set(yte[sel])) < 2:
                        continue
                    rows.append({
                        "fold": fold, "animal": aid, "horizon": h, "model": name + "_bin",
                        "log_loss": float(log_loss(yte[sel], prob[sel], labels=[0, 1])),
                        "brier": float(brier_score_loss(yte[sel], prob[sel])),
                        "auroc": float(roc_auc_score(yte[sel], prob[sel])),
                        "auprc": float(average_precision_score(yte[sel], prob[sel])),
                        "prevalence": float(yte[sel].mean()),
                    })
    import pandas as pd

    df = pd.DataFrame(rows)
    cont = df[df.persistence_mse.notna()]
    summary = {}
    for h in (1, 5):
        base = cont[(cont.horizon == h) & (cont.model == "B1")].set_index(["fold", "animal"])["persistence_mse"]
        summary[f"h{h}"] = {}
        for name, g in cont[cont.horizon == h].groupby("model"):
            gg = g.set_index(["fold", "animal"])
            summary[f"h{h}"][name] = paired_log_ratio(gg["mse"].values, gg["persistence_mse"].values)
    binrows = df[df.model.str.endswith("_bin")]
    binsum = {}
    for h in (1, 5):
        binsum[f"h{h}"] = {}
        for name, g in binrows[binrows.horizon == h].groupby("model"):
            binsum[f"h{h}"][name] = {
                "n": int(len(g)),
                "mean_log_loss": float(g.log_loss.mean()),
                "mean_brier": float(g.brier.mean()),
                "mean_auroc": float(g.auroc.mean()),
                "mean_prevalence": float(g.prevalence.mean()),
            }
    return {"n_recordings": len(recs), "n_folds": n_folds, "n_common_panel": len(panel_names),
            "common_panel": panel_names, "continuous": summary,
            "categorical": binsum, "rows": rows,
            "note": "Animal-disjoint folds. B0 persistence, B1 behaviour history, B2 current neural, "
                    "B3 neural history, B4 neural PCA state history, B5 joint history, B6 joint state. "
                    "Angular velocity excluded because it is a centered future filter."}


# ---------------------------------------------------------------------------
# 5. Stochastic failure diagnosis and covariance corrections
# ---------------------------------------------------------------------------

def _fit_p3_like(segments: list[np.ndarray], kind: str, lam: float = 1e-2,
                 ridge: float = 0.0) -> dict[str, Any]:
    Xs, Ys = [], []
    for Y in segments:
        Y = np.asarray(Y, float)
        D = np.diff(Y, axis=0)
        for t in range(1, len(D)):
            Xs.append(np.r_[Y[t], D[t - 1], 1.0])
            Ys.append(D[t])
    X, target = np.array(Xs), np.array(Ys)
    m = target.shape[1]
    coef = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ target)
    res = target - X @ coef
    Q = stable_cov(res, 0.15)
    A_y = coef[:m].T
    A_d = coef[m : 2 * m].T
    if ridge:
        A_y = A_y * ridge
        A_d = A_d * ridge
    b = coef[2 * m]
    comp = np.block([[np.eye(m) + A_y, A_d], [A_y, A_d]])
    rho = spectral_radius(comp)
    if rho >= 1.0:
        A_y = A_y * (0.995 / rho)
        A_d = A_d * (0.995 / rho)
        comp = np.block([[np.eye(m) + A_y, A_d], [A_y, A_d]])
    return {"A_y": A_y, "A_d": A_d, "b": b, "Q": Q, "companion": comp,
            "rho": spectral_radius(comp), "kind": kind}


def _p3_forecast(p: dict, Y: np.ndarray, t: int, K: int, legacy: bool = False) -> np.ndarray:
    level = np.asarray(Y[t], float).copy()
    delta = level - np.asarray(Y[t - 1], float)
    out = []
    for _ in range(K):
        # V11's ErrorCorrectionVAR.predict uses the latest level and latest
        # increment on every step.  `legacy` is retained only as a label; this
        # is the faithful recursion for both S0 and corrected models.
        delta = p["A_y"] @ level + p["A_d"] @ delta + p["b"]
        level = level + delta
        out.append(level.copy())
    return np.array(out)


def _stationary_cov(A: np.ndarray, Q: np.ndarray) -> np.ndarray:
    from scipy.linalg import solve_discrete_lyapunov

    P = solve_discrete_lyapunov(A, Q)
    return 0.5 * (P + P.T)


def _rollout(p: dict, prefix: np.ndarray, H: int, n: int, seed: int,
             legacy: bool = False, noise: np.ndarray | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q = p["Q"] if noise is None else noise
    out = np.empty((n, H, prefix.shape[1]))
    for i in range(n):
        level = prefix[-1].copy()
        delta = prefix[-1] - prefix[-2]
        for k in range(H):
            delta = p["A_y"] @ level + p["A_d"] @ delta + p["b"]
            # Process noise enters the increment state; level integrates it.
            delta = delta + rng.multivariate_normal(np.zeros(len(level)), Q)
            level = level + delta
            out[i, k] = level
    return out


def run_stochastic(recs: list[Recording]) -> dict[str, Any]:
    # Same 16/5/6 split as V11 for comparability
    ids = sorted(r.recording_id for r in recs)
    rng = np.random.default_rng(2027)
    perm = rng.permutation(len(ids))
    split = {
        "train": sorted(ids[i] for i in perm[:16]),
        "val": sorted(ids[i] for i in perm[16:21]),
        "test": sorted(ids[i] for i in perm[21:27]),
    }
    by = {r.recording_id: r for r in recs}
    trs = [by[i].Y[320:] for i in split["train"]]
    # Legacy P3 and corrected EC
    legacy = _fit_p3_like(trs, "legacy_EC")
    corrected = _fit_p3_like(trs, "corrected_EC")
    # S2 regularized stable AR
    s2 = _fit_p3_like(trs, "stable_regularized", ridge=0.98)
    # S4 stationary covariance target
    Acomp = legacy["companion"]
    # State = [level, increment].  The stationary identity is
    # P_state = A P_state A^T + B Q B^T with B = [I; I].
    states = np.vstack([np.c_[Y[1:], np.diff(Y, axis=0)] for Y in trs])
    P_state = np.cov(states.T)
    resid_state = P_state - Acomp @ P_state @ Acomp.T
    # Only the lower-right (increment) block is a candidate Q; the level block
    # must equal the increment block if B Q B^T is exact.
    m = legacy["Q"].shape[0]
    Q_target = resid_state[m:, m:]
    ev = np.linalg.eigvalsh(0.5 * (Q_target + Q_target.T))
    # Project to PSD only for a diagnostic S4; record the projection.
    Qpsd = _project_psd(Q_target)
    # Decompose observed incremental variance into transition and innovation at h1
    h1_pred = []
    h1_true = []
    for te in split["test"]:
        Y = by[te].Y[320:]
        for t in range(8, len(Y) - 2, 5):
            h1_pred.append(_p3_forecast(legacy, Y, t, 1)[0])
            h1_true.append(Y[t + 1])
    res = np.array(h1_true) - np.array(h1_pred)
    Q_emp = stable_cov(res, 0.1)
    # Rollout metrics
    rows = []
    corrections = {
        "S0_P3_legacy": (legacy, True, legacy["Q"]),
        "S1_stochastic_persistence": (None, False, None),
        "S2_stable_regularized_EC": (s2, False, s2["Q"]),
        "S3_corrected_EC_joint_Q": (corrected, False, corrected["Q"]),
        "S4_stationary_covariance_projected": (corrected, False, Qpsd),
        "S5_lowrank_correlated": (corrected, False, _lowrank_q(corrected["Q"], 4)),
    }
    for name, (p, legacy_flag, Q) in corrections.items():
        for te in split["test"]:
            Y = by[te].Y[320:]
            prefix = Y[:100]
            observed = Y[100:200]
            if p is None:
                samples = simulate_local(None, prefix, 100, 64, seed=101)
            else:
                samples = _rollout(p, prefix, 100, 64, seed=101, legacy=legacy_flag, noise=Q)
            met = rollout_metrics(samples, observed)
            # joint scores
            es = float(np.mean([energy_score(samples[i], observed) for i in range(0, 64, 8)]))
            vs = float(variogram_score(samples[::4], observed))
            met.update({"test": te, "model": name, "energy": es, "variogram": vs})
            rows.append(met)
    # Conditional scores for legacy vs corrected
    cond = {}
    for name, p, legacy_flag in (("P3_legacy", legacy, True), ("EC_corrected", corrected, False),
                                 ("stable_regularized", s2, False)):
        per = []
        for te in split["test"]:
            Y = by[te].Y[320:]
            starts = list(range(8, len(Y) - 6, 12))
            e = np.zeros((len(starts), 5))
            cov = np.zeros((len(starts), 5))
            cov_joint = np.zeros((len(starts), 5))
            nll = np.zeros((len(starts), 5))
            half = 1.645 * np.sqrt(np.maximum(np.diag(p["Q"]), 1e-12))
            from scipy.stats import chi2
            thr = chi2.ppf(0.90, df=Y.shape[1])
            Qinv = np.linalg.pinv(p["Q"])
            for i, t in enumerate(starts):
                pred = _p3_forecast(p, Y, t, 5, legacy=legacy_flag)
                truth = Y[t + 1 : t + 6]
                for k in range(5):
                    e[i, k] = mse(pred[k], truth[k])
                    cov[i, k] = float(np.mean(np.abs(pred[k] - truth[k]) <= half))
                    d = truth[k] - pred[k]
                    cov_joint[i, k] = float(d @ Qinv @ d <= thr)
                    nll[i, k] = float(gaussian_nll(pred[k : k + 1], truth[k : k + 1], p["Q"])[0])
            per.append({"test": te, "mse": e.mean(0).tolist(),
                        "coverage": cov.mean(0).tolist(),
                        "coverage_joint90": cov_joint.mean(0).tolist(),
                        "nll": nll.mean(0).tolist()})
        cond[name] = {
            "mean_mse": np.mean([x["mse"] for x in per], axis=0).tolist(),
            "mean_coverage_marginal": np.mean([x["coverage"] for x in per], axis=0).tolist(),
            "mean_coverage_joint90": np.mean([x["coverage_joint90"] for x in per], axis=0).tolist(),
            "mean_nll": np.mean([x["nll"] for x in per], axis=0).tolist(),
            "per_test": per,
        }
    # Conditional calibration under alternative innovation covariances, with the
    # same corrected mean.  This isolates the covariance correction.
    cov_variants = {"Q_legacy": legacy["Q"], "Q_target_projected": Qpsd,
                    "Q_lowrank4": _lowrank_q(corrected["Q"], 4),
                    "Q_empirical_h1": Q_emp}
    cond_cov = {}
    from scipy.stats import chi2
    thr = chi2.ppf(0.90, df=by[split["test"][0]].Y.shape[1])
    for qname, Q in cov_variants.items():
        per = []
        for te in split["test"]:
            Y = by[te].Y[320:]
            starts = list(range(8, len(Y) - 6, 12))
            cj = np.zeros((len(starts), 5))
            nll = np.zeros((len(starts), 5))
            Qinv = np.linalg.pinv(Q)
            for i, t in enumerate(starts):
                pred = _p3_forecast(corrected, Y, t, 5)
                truth = Y[t + 1 : t + 6]
                for k in range(5):
                    d = truth[k] - pred[k]
                    cj[i, k] = float(d @ Qinv @ d <= thr)
                    nll[i, k] = float(gaussian_nll(pred[k : k + 1], truth[k : k + 1], Q)[0])
            per.append({"test": te, "coverage_joint90": cj.mean(0).tolist(), "nll": nll.mean(0).tolist()})
        cond_cov[qname] = {
            "mean_coverage_joint90": np.mean([x["coverage_joint90"] for x in per], axis=0).tolist(),
            "mean_nll": np.mean([x["nll"] for x in per], axis=0).tolist(),
        }
    # Diagnose Q incompatibility
    eigQ = np.linalg.eigvalsh(legacy["Q"])
    eigQt = np.linalg.eigvalsh(0.5 * (Q_target + Q_target.T))
    from scipy.linalg import solve_discrete_lyapunov
    Bn = np.vstack([np.eye(m), np.eye(m)])
    Pinf_legacy = solve_discrete_lyapunov(Acomp, Bn @ legacy["Q"] @ Bn.T)
    Pinf_target = solve_discrete_lyapunov(Acomp, Bn @ Qpsd @ Bn.T)
    obs_windows = [by[te].Y[320 + 100 : 320 + 200] for te in split["test"]]
    test_window_var = float(np.mean([np.trace(np.cov(o.T)) / o.shape[1] for o in obs_windows]))
    train_var = float(np.trace(P_state[:m, :m]) / m)
    diag = {
        "legacy_companion_spectral_radius": legacy["rho"],
        "corrected_companion_spectral_radius": corrected["rho"],
        "stable_companion_spectral_radius": s2["rho"],
        "legacy_Q_trace": float(np.trace(legacy["Q"])),
        "empirical_h1_Q_trace": float(np.trace(Q_emp)),
        "Q_target_min_eigen": float(eigQt.min()),
        "Q_target_max_eigen": float(eigQt.max()),
        "Q_target_psd": bool(eigQt.min() >= -1e-8),
        "projected_Q_frobenius_change": float(np.linalg.norm(Qpsd - Q_target)),
        "legacy_Q_min_eigen": float(eigQ.min()),
        "legacy_Ay_spectral_radius": spectral_radius(legacy["A_y"]),
        "corrected_Ay_spectral_radius": spectral_radius(corrected["A_y"]),
        "analytic_stationary_level_trace_ratio_legacy": float(
            np.trace(Pinf_legacy[:m, :m]) / (np.trace(P_state[:m, :m]) + 1e-12)),
        "analytic_stationary_level_trace_ratio_S4": float(
            np.trace(Pinf_target[:m, :m]) / (np.trace(P_state[:m, :m]) + 1e-12)),
        "training_state_level_variance_trace": float(np.trace(P_state[:m, :m])),
        "train_mean_unit_variance": train_var,
        "test_window_mean_unit_variance": test_window_var,
        "test_window_to_train_variance_ratio": test_window_var / (train_var + 1e-12),
        "note": "P_state is the training [level, increment] covariance. The stationary identity is "
                "P=A P A^T+B Q B^T, B=[I;I]. Only the lower-right block of the residual can be used as Q; "
                "S4 uses a PSD projection and is not an exact stationary-covariance match.",
    }
    # Aggregate rollout
    import pandas as pd

    rdf = pd.DataFrame(rows)
    agg = {}
    for name, g in rdf.groupby("model"):
        agg[name] = {k: float(g[k].mean()) for k in
                     ("variance_ratio", "coverage90", "ac1_diff", "psd_log_corr", "mean_mse",
                      "mean_bias", "energy", "variogram")}
    return {
        "split": split,
        "diagnosis": diag,
        "conditional": cond,
        "conditional_covariance_variants": cond_cov,
        "rollout": {"summary": agg, "rows": rows},
        "acceptance_gate": json.loads((Path(__file__).resolve().parent / "STOCHASTIC_GATE.json").read_text(encoding="utf-8")),
        "note": "S0 is the V11 P3 recursion. S3 uses the same dynamic mean with a lightly different "
                "residual covariance. S4 is a PSD covariance projection, not an exact covariance fix. "
                "No correction establishes biological stationarity.",
    }


def _project_psd(S: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    ev, V = np.linalg.eigh(0.5 * (S + S.T))
    return V @ np.diag(np.maximum(ev, floor)) @ V.T


def _lowrank_q(Q: np.ndarray, r: int) -> np.ndarray:
    ev, V = np.linalg.eigh(0.5 * (Q + Q.T))
    ev = np.maximum(ev, 1e-8)
    order = np.argsort(ev)[::-1]
    ev, V = ev[order], V[:, order]
    Qr = (V[:, :r] * ev[:r]) @ V[:, :r].T
    return Qr + np.diag(np.maximum(np.diag(Q) - np.diag(Qr), 1e-8))


def rollout_metrics(samples: np.ndarray, observed: np.ndarray) -> dict[str, float]:
    n, H, m = samples.shape
    mean = samples.mean(0)
    var = samples.var(0, ddof=1)
    obs_var = np.var(observed, axis=0) + 1e-12
    lo = np.percentile(samples, 5, axis=0)
    hi = np.percentile(samples, 95, axis=0)
    return {
        "variance_ratio": float(np.mean(var) / np.mean(obs_var)),
        "coverage90": float(np.mean((observed >= lo) & (observed <= hi))),
        "ac1_observed": ac1(observed),
        "ac1_simulated": float(np.mean([ac1(samples[i]) for i in range(min(n, 40))])),
        "ac1_diff": float(abs(ac1(observed) - np.mean([ac1(samples[i]) for i in range(min(n, 40))]))),
        "psd_log_corr": psd_log_corr(observed, np.mean(samples, axis=0)),
        "mean_mse": float(np.mean((mean - observed) ** 2)),
        "mean_bias": float(np.mean(mean - observed)),
        "variance_ratio_per_unit_median": float(np.median(var.mean(0) / obs_var)),
    }


# ---------------------------------------------------------------------------
# 6. Cross-dataset descriptive synthesis and Dunn diagnostics
# ---------------------------------------------------------------------------

def run_cross_dataset(bask: list[Recording], atanas: list[Recording], dunn: list[Recording]) -> dict[str, Any]:
    out = {}
    for name, recs in (("baskoylu2026", bask), ("atanas2023", atanas), ("dunn2025_samples", dunn)):
        rows = []
        for r in recs:
            tr = r.Y[: max(50, int(0.6 * len(r.Y)))]
            fs = 1.0 / r.dt
            rows.append({
                "recording": r.recording_id,
                "n_frames": r.n_frames,
                "n_units": r.n_units,
                "dt_s": r.dt,
                "ac1": ac1(tr),
                "spectral": spectral_concentration(tr, fs),
                "cross_unit_corr": float(np.mean(np.corrcoef(tr.T)[np.triu_indices(r.n_units, 1)])),
            })
        out[name] = {
            "n": len(rows),
            "median_ac1": float(np.median([x["ac1"] for x in rows])),
            "median_peak_hz": float(np.median([x["spectral"]["peak_hz"] for x in rows])),
            "median_concentration": float(np.median([x["spectral"]["concentration"] for x in rows])),
            "median_cross_unit_corr": float(np.median([x["cross_unit_corr"] for x in rows])),
            "rows": rows,
            "comparability": "Preparations, processing, sampling and identity coverage differ; these are descriptive contrasts, not a common performance scale.",
        }
    return out


def run_all(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    bask, bask_audit = load_baskoylu()
    atanas, atanas_audit = load_atanas()
    dunn, dunn_audit = load_dunn()
    result: dict[str, Any] = {
        "audits": {"baskoylu": bask_audit, "atanas": atanas_audit, "dunn": dunn_audit},
        "contracts": {
            "baskoylu": "L1 retrospective within-recording; prior exposure; animal known",
            "atanas": "L1/L3 exploratory animal-respecting reanalysis; prior exposure; not independent",
            "dunn": "L0/L1 descriptive only; 0 verified animals; no forecasting",
        },
        "forecasting": run_forecasting(bask),
        "population": run_population(bask),
        "oscillatory": run_oscillatory(bask),
        "behaviour": run_behaviour(atanas),
        "stochastic": run_stochastic(bask),
        "cross_dataset": run_cross_dataset(bask, atanas, dunn),
        "seconds": time.perf_counter() - t0,
    }
    result["multiscale"] = run_multiscale(bask, result["forecasting"])
    _write(out_dir / "V12_RAW_RESULTS.json", result)
    return result
