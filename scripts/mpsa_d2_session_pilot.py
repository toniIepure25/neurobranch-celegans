"""Cross-session pilot on the four-subject ds004148 subset.

Three analyses, all retrospective (zero-phase filtering; labelled as such):
A. within-subject cross-session five-state decoding (train session 1, test 2/3);
B. within-subject session discrimination (session 1 vs session 2), a measure of
   distribution shift;
C. cross-subject leave-one-subject-out decoding within session 1.

n = 4 subjects: these are descriptive pilot numbers, not population inference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from neurobranch.mpsa import features as FT
from neurobranch.mpsa import metrics as M
from neurobranch.mpsa.models import shrinkage_lda

TASKS = ("eyesclosed", "eyesopen", "subtraction", "music", "memory")
WIN, STRIDE = 2.0, 2.0
BAND = (8.0, 30.0)


def load_features(path: Path) -> tuple[np.ndarray, str, str]:
    import mne

    raw = mne.io.read_raw_brainvision(str(path), preload=True, verbose="ERROR")
    raw.filter(BAND[0], BAND[1], verbose="ERROR")
    data = raw.get_data()
    sfreq = raw.info["sfreq"]
    n = int(WIN * sfreq)
    step = int(STRIDE * sfreq)
    epochs = np.stack([data[:, i : i + n] for i in range(0, data.shape[1] - n, step)])
    covs = FT.covariance_epochs(epochs)
    return FT.tangent_vectors(covs), path.name.split("_task-")[1].split("_")[0], raw.info["sfreq"]


def fit_eval(xtr, ytr, xte, yte):
    model = shrinkage_lda().fit(xtr, ytr)
    return M.balanced_accuracy(yte, model.predict(xte))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    files = sorted(root.glob("sub-*/ses-*/eeg/*_task-*_eeg.vhdr"))
    print(f"{len(files)} runs")
    store: dict[tuple[str, str, str], np.ndarray] = {}
    labels: dict[tuple[str, str, str], str] = {}
    for f in files:
        subject = f.parts[-4]
        session = f.parts[-3]
        if not any(t in f.name for t in TASKS):
            continue
        x, task, sfreq = load_features(f)
        store[(subject, session, task)] = x
        labels[(subject, session, task)] = task
    subjects = sorted({k[0] for k in store})
    sessions = sorted({k[1] for k in store})
    print("subjects", subjects, "sessions", sessions, "sfreq", sfreq)
    record = {
        "dataset": "ds004148",
        "snapshot": "1.0.1",
        "subjects": subjects,
        "sessions": sessions,
        "n_subjects": len(subjects),
        "window_s": WIN,
        "band_hz": list(BAND),
        "filter": "zero-phase (retrospective)",
        "note": "descriptive pilot; n=4 subjects",
        "cross_session": {},
        "session_discrimination": {},
        "cross_subject": {},
    }

    for train_s, test_s in (("ses-session1", "ses-session2"), ("ses-session1", "ses-session3"), ("ses-session2", "ses-session3")):
        per_subject = {}
        for s in subjects:
            xtr, ytr, xte, yte = [], [], [], []
            for t in TASKS:
                if (s, train_s, t) in store:
                    xtr.append(store[(s, train_s, t)])
                    ytr += [t] * len(store[(s, train_s, t)])
                if (s, test_s, t) in store:
                    xte.append(store[(s, test_s, t)])
                    yte += [t] * len(store[(s, test_s, t)])
            if not xtr or not xte:
                continue
            per_subject[s] = fit_eval(np.concatenate(xtr), np.array(ytr), np.concatenate(xte), np.array(yte))
        vals = np.array(list(per_subject.values()))
        record["cross_session"][f"{train_s}_to_{test_s}"] = {
            "per_subject": {k: float(v) for k, v in per_subject.items()},
            "mean": float(vals.mean()),
            "min": float(vals.min()),
            "max": float(vals.max()),
            "chance": 0.2,
        }
        print("cross-session", train_s, "->", test_s, round(float(vals.mean()), 3), per_subject)

    for s in subjects:
        xtr, xte = [], []
        for t in TASKS:
            if (s, "ses-session1", t) in store:
                xtr.append(store[(s, "ses-session1", t)])
            if (s, "ses-session2", t) in store:
                xte.append(store[(s, "ses-session2", t)])
        if not xtr or not xte:
            continue
        x = np.concatenate(xtr + xte)
        y = np.concatenate([np.zeros(len(a)) for a in xtr] + [np.ones(len(a)) for a in xte])
        n = len(y) // 2
        acc = fit_eval(x[:n], y[:n], x[n:], y[n:])
        record["session_discrimination"][s] = float(acc)
        print("session discrimination", s, round(float(acc), 3))

    loso = {}
    for s in subjects:
        xtr, ytr, xte, yte = [], [], [], []
        for other in subjects:
            if other == s:
                continue
            for t in TASKS:
                if (other, "ses-session1", t) in store:
                    xtr.append(store[(other, "ses-session1", t)])
                    ytr += [t] * len(store[(other, "ses-session1", t)])
        for t in TASKS:
            if (s, "ses-session1", t) in store:
                xte.append(store[(s, "ses-session1", t)])
                yte += [t] * len(store[(s, "ses-session1", t)])
        loso[s] = float(fit_eval(np.concatenate(xtr), np.array(ytr), np.concatenate(xte), np.array(yte)))
    record["cross_subject"] = {"leave_one_subject_out": loso, "mean": float(np.mean(list(loso.values())))}
    Path(args.out).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in record.items() if k in ("cross_session", "session_discrimination", "cross_subject")}, indent=1)[:2000])


if __name__ == "__main__":
    main()
