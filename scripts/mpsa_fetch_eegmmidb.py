"""Fetch a bounded, versioned subset of the PhysioNet EEGMMIDB release (D1).

The full release is 109 subjects x 14 runs (~4 GB).  The authorised pilot
ceiling for this workstream is 5 GB of public acquisition, and the local disk
has under 6 GB free, so this fetcher downloads a declared subject/run matrix
only, verification included.

Every file is written under ``data/external/eegmmidb-1.0.0/<subject>/`` and
hashed with SHA-256.  A JSON manifest records bytes, hashes, EDF header facts
and annotation counts.  Nothing is uploaded or redistributed.

Usage:
    python scripts/mpsa_fetch_eegmmidb.py --subjects 1-30 --runs R01,R02,R03,R04,R07,R08
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

BASE = "https://physionet.org/files/eegmmidb/1.0.0"
VERSION = "1.0.0"
LICENCE = "ODC-BY 1.0"
RUN_LABELS = {
    "R01": "baseline, eyes open",
    "R02": "baseline, eyes closed",
    "R03": "motor execution: left vs right fist",
    "R04": "motor imagery: left vs right fist",
    "R07": "motor imagery: both fists vs both feet",
    "R08": "motor imagery: both fists vs both feet",
}


def parse_subjects(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        elif part:
            out.append(int(part))
    return out


def download(task: tuple[str, str, Path], retries: int = 4) -> tuple[str, str, int]:
    sid, run, target = task
    url = f"{BASE}/{sid}/{sid}{run}.edf"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 1_000_000:
        return sid, run, target.stat().st_size
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=(10, 45)) as r:
                r.raise_for_status()
                tmp = target.with_suffix(target.suffix + ".part")
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            fh.write(chunk)
                tmp.replace(target)
                return sid, run, target.stat().st_size
        except Exception as exc:  # noqa: BLE001 - network retries are intentional
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{sid}{run}: {last!r}")


def edf_facts(path: Path) -> dict:
    import mne

    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    ann = raw.annotations
    descriptions = list(ann.description) if len(ann) else []
    facts = {
        "sfreq": float(raw.info["sfreq"]),
        "n_channels": int(len(raw.ch_names)),
        "duration_seconds": float(raw.n_times / raw.info["sfreq"]),
        "n_annotations": int(len(ann)),
        "annotation_counts": {d: descriptions.count(d) for d in sorted(set(descriptions))},
        "channels_head": raw.ch_names[:5],
    }
    raw.close()
    return facts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="1-30")
    ap.add_argument("--runs", default="R01,R02,R03,R04,R07,R08")
    ap.add_argument("--root", default="data/external/eegmmidb-1.0.0")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    subjects = [f"S{s:03d}" for s in parse_subjects(args.subjects)]
    runs = [r.strip() for r in args.runs.split(",") if r.strip()]
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)

    tasks = [(sid, run, root / sid / f"{sid}{run}.edf") for sid in subjects for run in runs]
    results, failures = {}, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download, t): t for t in tasks}
        for fut in as_completed(futures):
            sid, run, _ = futures[fut]
            try:
                _, _, nbytes = fut.result()
                results[(sid, run)] = nbytes
                print(f"ok {sid}{run} {nbytes}")
            except Exception as exc:  # noqa: BLE001
                failures.append({"subject": sid, "run": run, "error": repr(exc)[:200]})
                print(f"FAIL {sid}{run} {exc!r}")

    entries = []
    for (sid, run), nbytes in sorted(results.items()):
        path = root / sid / f"{sid}{run}.edf"
        entry = {
            "subject": sid,
            "run": run,
            "run_label": RUN_LABELS.get(run, "unknown"),
            "file": f"{sid}/{sid}{run}.edf",
            "bytes": nbytes,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "url": f"{BASE}/{sid}/{sid}{run}.edf",
        }
        if not args.skip_verify:
            entry["edf"] = edf_facts(path)
        entries.append(entry)

    manifest = {
        "dataset": "physionet-eegmmidb",
        "version": VERSION,
        "licence": LICENCE,
        "base_url": BASE,
        "subjects": subjects,
        "runs": runs,
        "n_files": len(entries),
        "bytes_total": sum(e["bytes"] for e in entries),
        "entries": entries,
        "failures": failures,
        "notes": [
            "Bounded pilot subset of the 109-subject release; not the full dataset.",
            "EDF annotations are T0 (rest), T1 and T2 task cues per the PhysioNet documentation.",
            "Subject identifiers are the release identifiers S001..S109.",
        ],
    }
    out = Path(args.manifest) if args.manifest else root / "subset_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out} files={len(entries)} bytes={sum(e['bytes'] for e in entries)} failures={len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
