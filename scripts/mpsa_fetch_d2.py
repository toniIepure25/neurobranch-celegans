"""Selective public download of OpenNeuro ds004148 (snapshot 1.0.1).

Only the ``eeg/`` files of the requested subjects are fetched. No data are
uploaded or redistributed. A SHA-256 manifest is written for provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

BUCKET = "https://s3.amazonaws.com/openneuro.org"
SNAPSHOT = "1.0.1"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def list_keys(prefix: str) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    token = None
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        r = requests.get(BUCKET, params=params, timeout=60)
        r.raise_for_status()
        root = ET.fromstring(r.text)
        for c in root.findall("s3:Contents", NS):
            key = c.find("s3:Key", NS).text
            size = int(c.find("s3:Size", NS).text)
            out.append((key, size))
        truncated = root.find("s3:IsTruncated", NS).text == "true"
        if not truncated:
            break
        token = root.find("s3:NextContinuationToken", NS).text
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(key: str, size: int, dest_root: Path) -> dict:
    dest = dest_root / key.split("/", 1)[1]
    if dest.exists() and dest.stat().st_size == size:
        return {"key": key, "bytes": size, "sha256": sha256(dest), "status": "cached"}
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BUCKET}/{key}"
    tmp = dest.with_suffix(dest.suffix + ".part")
    last: Exception | None = None
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=(15, 45)) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            tmp.replace(dest)
            return {"key": key, "bytes": size, "sha256": sha256(dest), "status": "downloaded"}
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"{key}: {last}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", required=True, help="comma separated, e.g. 01,02,03,04")
    ap.add_argument("--root", default="data/external/ds004148")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    subjects = [s.strip() for s in args.subjects.split(",")]
    dest_root = Path(args.root)
    jobs: list[tuple[str, int]] = []
    for s in subjects:
        for key, size in list_keys(f"ds004148/sub-{s}/"):
            if "/eeg/" in key:
                jobs.append((key, size))
    total = sum(size for _, size in jobs)
    print(f"{len(jobs)} eeg files, {total} bytes ({total / 1e9:.2f} GB)")
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, k, s, dest_root): k for k, s in jobs}
        done = 0
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            done += res["bytes"]
            if len(results) % 20 == 0 or len(results) == len(jobs):
                print(f"  {len(results)}/{len(jobs)} files, {done / 1e9:.2f} GB")
    payload = {
        "dataset": "ds004148",
        "snapshot": SNAPSHOT,
        "subjects": subjects,
        "n_files": len(results),
        "bytes": sum(r["bytes"] for r in results),
        "entries": sorted(results, key=lambda r: r["key"]),
    }
    Path(args.manifest).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.manifest}")


if __name__ == "__main__":
    main()
