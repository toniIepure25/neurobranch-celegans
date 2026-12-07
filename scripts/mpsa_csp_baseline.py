"""CSP / FBCSP-style strong decoding baseline for the EEG condition task.

CSP is fitted inside every training fold (subject-disjoint for cross-subject;
training run only for cross-run). Features are log-variances of 2 top and 2
bottom spatial filters, classified by shrinkage LDA.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from neurobranch.mpsa import features as FT
from neurobranch.mpsa import metrics as M
from neurobranch.mpsa.data import bandpass, load_manifest, read_run
from neurobranch.mpsa.models import shrinkage_lda
from neurobranch.mpsa.pipeline import grouped_folds, outer_split

LABELS = {"T1": 0, "T2": 1}
RUNS = ("R03", "R04")
TMIN, TMAX = 0.5, 2.5
BANDS = ((8.0, 13.0), (13.0, 30.0))
N_COMP = 2


def csp_filters(covs: np.ndarray, y: np.ndarray, n_comp: int) -> np.ndarray:
    c1 = covs[y == 0].mean(axis=0)
    c2 = covs[y == 1].mean(axis=0)
    reg = 1e-6 * np.trace(c1 + c2) / c1.shape[0]
    w, v = eigh(c1, c2 + reg * np.eye(c1.shape[0]))
    order = np.argsort(w)
    top = v[:, order[-n_comp:]]
    bottom = v[:, order[:n_comp]]
    return np.concatenate([top, bottom], axis=1)


def csp_features(covs: np.ndarray, filters: np.ndarray) -> np.ndarray:
    feats = []
    for c in covs:
        proj = filters.T @ c @ filters
        feats.append(np.log(np.clip(np.diag(proj), 1e-12, None)))
    return np.stack(feats)


def fit_predict_csp(covs_tr, y_tr, covs_te, n_comp=N_COMP):
    filters = csp_filters(covs_tr, y_tr, n_comp)
    ztr = csp_features(covs_tr, filters)
    zte = csp_features(covs_te, filters)
    model = shrinkage_lda().fit(ztr, y_tr)
    return model.predict(zte)


def load_epochs(root: Path, manifest: dict, band=None):
    covs, lab = {}, {}
    for e in manifest["entries"]:
        s, run = e["subject"], e["run"]
        if run not in RUNS:
            continue
        path = root / s / f"{s}{run}.edf"
        if not path.exists():
            continue
        r = read_run(path)
        epochs, y = r.epochs(TMIN, TMAX, LABELS)
        if band is not None:
            epochs = np.stack([bandpass(ep, r.sfreq, band[0], band[1], causal=False) for ep in epochs])
        covs[(s, run)] = FT.covariance_epochs(epochs)
        lab[(s, run)] = y
    return covs, lab


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    manifest = load_manifest(Path(args.manifest))
    root = Path(args.data)

    record = {"dataset": "physionet-eegmmidb", "version": "1.0.0", "task": "T1 vs T2", "n_components": N_COMP, "feature": "CSP log-variance"}
    for band_name, band in (("broadband_8_30", None), ("fb_alpha", BANDS[0]), ("fb_beta", BANDS[1])):
        covs, lab = load_epochs(root, manifest, band)
        subjects = sorted({k[0] for k in covs})
        print(f"{band_name}: {len(covs)} subject-runs")

        # A. Cross-subject, 5-fold subject-disjoint, CSP fitted on training folds.
        folds = grouped_folds(subjects, k=5, seed=20261207)
        preds, ys, sids = [], [], []
        for fold in range(5):
            train, test = outer_split(folds, fold)
            xtr = np.concatenate([covs[(s, r)] for s in train for r in RUNS if (s, r) in covs])
            ytr = np.concatenate([lab[(s, r)] for s in train for r in RUNS if (s, r) in covs])
            xte = np.concatenate([covs[(s, r)] for s in test for r in RUNS if (s, r) in covs])
            yte = np.concatenate([lab[(s, r)] for s in test for r in RUNS if (s, r) in covs])
            sid = np.concatenate([np.full(len(lab[(s, r)]), s) for s in test for r in RUNS if (s, r) in covs])
            preds.append(fit_predict_csp(xtr, ytr, xte))
            ys.append(yte)
            sids.append(sid)
        y_all, p_all, sid_all = np.concatenate(ys), np.concatenate(preds), np.concatenate(sids)
        per_subject = {str(s): M.balanced_accuracy(y_all[sid_all == s], p_all[sid_all == s]) for s in np.unique(sid_all)}
        accs = np.array(list(per_subject.values()))
        n_above = int(np.sum(accs > 0.5))
        from scipy.stats import binomtest

        record.setdefault("cross_subject", {})[band_name] = {
            "balanced_accuracy": M.balanced_accuracy(y_all, p_all),
            "subject_mean_balanced_accuracy": float(accs.mean()),
            "subject_ci95": list(M.bootstrap_ci(accs)),
            "n_subjects_above_chance": n_above,
            "sign_test_p_one_sided": float(binomtest(n_above, len(accs), 0.5, alternative="greater").pvalue),
            "per_subject": per_subject,
            "n_test_trials": int(len(y_all)),
        }

        # B. Cross-run within subject.
        for train_run, test_run in (("R03", "R04"), ("R04", "R03")):
            accs = []
            for s in subjects:
                if (s, train_run) not in covs or (s, test_run) not in covs:
                    continue
                pred = fit_predict_csp(covs[(s, train_run)], lab[(s, train_run)], covs[(s, test_run)])
                accs.append(M.balanced_accuracy(lab[(s, test_run)], pred))
            accs = np.array(accs)
            record.setdefault("cross_run", {})[f"{band_name}_{train_run}_to_{test_run}"] = {
                "mean_balanced_accuracy": float(accs.mean()),
                "ci95": list(M.bootstrap_ci(accs)),
                "n_subjects": int(len(accs)),
            }
            print(f"  {band_name} {train_run}->{test_run}: {accs.mean():.3f}")
    Path(args.out).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
