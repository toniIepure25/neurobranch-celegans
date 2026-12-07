"""Cross-subject and cross-run motor-state decoding baselines on EEGMMIDB (D1).

Left- versus right-fist trials from the execution (R03) and imagery (R04) runs
are decoded from log band power and log-Euclidean covariance features.  The
cross-subject protocol holds out whole subjects; the cross-run protocol trains
on one run and tests on the other within each subject.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from neurobranch.mpsa import features as F
from neurobranch.mpsa import metrics as M
from neurobranch.mpsa.data import bandpass, load_manifest, read_run
from neurobranch.mpsa.models import logistic, shrinkage_lda
from neurobranch.mpsa.pipeline import grouped_folds, outer_split

LABELS = {"T1": 0, "T2": 1}
TMIN, TMAX = 0.5, 2.5
RUNS = ("R03", "R04")


def subject_features(root: Path, subject: str, run: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r = read_run(root / subject / f"{subject}{run}.edf")
    sig = bandpass(r.signal, r.sfreq, 8.0, 30.0, causal=False)
    epochs, y = r.epochs(TMIN, TMAX, LABELS)
    bp = F.bandpower_epochs(epochs, r.sfreq)
    covs = F.covariance_epochs(epochs)
    tangent = F.tangent_vectors(covs)
    return bp, tangent, y, np.asarray([subject] * len(y))


def fit_predict(kind: str, xtr: np.ndarray, ytr: np.ndarray, xte: np.ndarray) -> np.ndarray:
    clf = shrinkage_lda() if kind != "logistic" else logistic()
    clf.fit(xtr, ytr)
    return clf.predict(xte)


def permutation_null(kind: str, xtr, ytr, xte, yte, n_perm: int = 200, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    observed = M.balanced_accuracy(yte, fit_predict(kind, xtr, ytr, xte))
    null = []
    for _ in range(n_perm):
        yp = rng.permutation(yte)
        null.append(M.balanced_accuracy(yp, fit_predict(kind, xtr, ytr, xte)))
    null = np.asarray(null)
    return {
        "observed": float(observed),
        "null_mean": float(null.mean()),
        "null_q95": float(np.quantile(null, 0.95)),
        "p_value": float((1 + np.sum(null >= observed)) / (1 + n_perm)),
        "n_perm": n_perm,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/external/eegmmidb-1.0.0")
    ap.add_argument("--manifest", default=".research/neurobranch-mpsa/raw/eegmmidb_subset_manifest.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    manifest = load_manifest(Path(args.manifest))
    subjects = sorted({e["subject"] for e in manifest["entries"]})
    root = Path(args.data)

    bp, tan, lab, subj = {}, {}, {}, {}
    for s in subjects:
        for run in RUNS:
            if not (root / s / f"{s}{run}.edf").exists():
                continue
            b, t, y, sid = subject_features(root, s, run)
            bp[(s, run)], tan[(s, run)], lab[(s, run)], subj[(s, run)] = b, t, y, sid
    print(f"features for {len(bp)} subject-runs")

    folds = grouped_folds(subjects, k=5, seed=20261207)
    record = {
        "dataset": "physionet-eegmmidb",
        "version": "1.0.0",
        "runs": list(RUNS),
        "labels": {"T1": "left fist", "T2": "right fist"},
        "epoch_seconds": [TMIN, TMAX],
        "bandpass_hz": [8.0, 30.0],
        "cross_subject": {},
        "cross_run_within_subject": {},
        "permutation": {},
    }

    for feature_name, source in (("bandpower", bp), ("tangent", tan)):
        for kind in ("lda", "logistic"):
            if feature_name == "tangent" and kind == "logistic":
                continue
            preds = []
            for fold in range(5):
                train, test = outer_split(folds, fold)
                xtr = np.concatenate([source[(s, r)] for s in train for r in RUNS if (s, r) in source])
                ytr = np.concatenate([lab[(s, r)] for s in train for r in RUNS if (s, r) in source])
                xte = np.concatenate([source[(s, r)] for s in test for r in RUNS if (s, r) in source])
                yte = np.concatenate([lab[(s, r)] for s in test for r in RUNS if (s, r) in source])
                sid = np.concatenate([subj[(s, r)] for s in test for r in RUNS if (s, r) in source])
                pred = fit_predict(kind, xtr, ytr, xte)
                preds.append((yte, pred, sid, xtr, ytr, xte))
            y_all = np.concatenate([p[0] for p in preds])
            pred_all = np.concatenate([p[1] for p in preds])
            sid_all = np.concatenate([p[2] for p in preds])
            per_subject = {
                str(s): M.balanced_accuracy(y_all[sid_all == s], pred_all[sid_all == s])
                for s in np.unique(sid_all)
            }
            accs = np.asarray(list(per_subject.values()))
            n_above = int(np.sum(accs > 0.5))
            from scipy.stats import binomtest

            record["cross_subject"][f"{feature_name}_{kind}"] = {
                "balanced_accuracy": M.balanced_accuracy(y_all, pred_all),
                "macro_f1": M.macro_f1(y_all, pred_all),
                "subject_mean_balanced_accuracy": float(accs.mean()),
                "subject_ci95": list(M.bootstrap_ci(accs)),
                "n_subjects_above_chance": n_above,
                "sign_test_p_one_sided": float(binomtest(n_above, len(accs), 0.5, alternative="greater").pvalue),
                "per_subject": per_subject,
                "n_test_trials": int(len(y_all)),
                "n_subjects": len(subjects),
            }
            if feature_name == "bandpower" and kind == "lda":
                record["permutation"]["bandpower_lda"] = permutation_null(
                    "lda", preds[0][3], preds[0][4], preds[0][5], preds[0][0]
                )

    # Cross-run within subject: train on R03, test on R04 and vice versa.
    for feature_name, source in (("bandpower", bp), ("tangent", tan)):
        for train_run, test_run in (("R03", "R04"), ("R04", "R03")):
            accs = []
            for s in subjects:
                if (s, train_run) not in source or (s, test_run) not in source:
                    continue
                pred = fit_predict("lda", source[(s, train_run)], lab[(s, train_run)], source[(s, test_run)])
                accs.append(M.balanced_accuracy(lab[(s, test_run)], pred))
            accs = np.asarray(accs)
            record["cross_run_within_subject"][f"{feature_name}_{train_run}_to_{test_run}"] = {
                "mean_balanced_accuracy": float(accs.mean()),
                "median": float(np.median(accs)),
                "ci95": list(M.bootstrap_ci(accs)),
                "n_subjects": int(len(accs)),
                "per_subject": {s: float(a) for s, a in zip(subjects, accs)},
            }
            print(f"done {feature_name} {train_run}->{test_run}: {accs.mean():.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
