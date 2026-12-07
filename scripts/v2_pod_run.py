"""Parallel V2 benchmark driver: one process per fold, then a single merged artefact.

Used on the `train-01-0-0` pod (32 vCPU, CPU-only) and usable locally. Each worker calls
``bench.run_fold`` and returns a JSON-serialisable payload; the parent writes the merged
artefact atomically so an interrupted run never leaves a half-written result file.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def _worker(args: dict) -> dict:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    from neurobranch.v2.bench import run_fold

    fold = args["held_out"]
    fold_dir = Path(args.pop("fold_dir"))
    target = fold_dir / f"{fold}.json"
    if target.exists():
        return json.loads(target.read_text(encoding="utf-8"))
    payload = run_fold(**args)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    tmp.replace(target)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--folds", default="")
    parser.add_argument("--models", default="M00,M01,M01r,M02,M03,M04,M04r,M05,M06,M07,M08,M09,M10,M11")
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument("--min-frac", type=float, default=0.8)
    parser.add_argument("--lookback", type=int, default=16)
    parser.add_argument("--horizons", default="1,5,10")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--tune-pca", action="store_true", default=True)
    parser.add_argument("--fold-dir", default="")
    args = parser.parse_args(argv)

    from neurobranch.v2.bench import summarize
    from neurobranch.v2.data import load_recordings

    recordings = load_recordings(args.data_dir)
    all_ids = sorted(r.animal_id for r in recordings)
    folds = [f for f in (args.folds.split(",") if args.folds else all_ids) if f]
    base = {
        "data_dir": args.data_dir,
        "models": tuple(m.strip() for m in args.models.split(",") if m.strip()),
        "seeds": tuple(int(s) for s in args.seeds.split(",")),
        "panel_mode": "filled",
        "min_frac": args.min_frac,
        "lookback": args.lookback,
        "horizons": tuple(int(h) for h in args.horizons.split(",")),
        "epochs": args.epochs,
    }

    fold_dir = Path(args.fold_dir) if args.fold_dir else Path(str(args.out) + ".d")
    fold_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    payloads: list[dict] = []
    failed: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_worker, {**base, "held_out": f, "fold_dir": str(fold_dir)}): f for f in folds}
        for future in as_completed(futures):
            fold = futures[future]
            try:
                payload = future.result()
            except Exception as exc:  # noqa: BLE001 - reported, not swallowed
                failed.append({"fold": fold, "error": f"{type(exc).__name__}: {exc}"})
                print(f"[FAIL] {fold}: {type(exc).__name__}: {exc}", flush=True)
                continue
            payloads.append(payload)
            done = len(payloads)
            print(f"[{done}/{len(folds)}] {fold} in {payload['elapsed_seconds']}s", flush=True)

    payloads.sort(key=lambda p: p["fold"])
    merged = {
        "protocol": "v2-gate0",
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "wall_seconds": round(time.time() - started, 1),
        "config": {k: list(v) if isinstance(v, tuple) else v for k, v in base.items() if k != "data_dir"},
        "data_dir": str(args.data_dir),
        "folds": payloads,
        "failed": failed,
        "summary": summarize(payloads) if payloads else {},
    }
    out = Path(args.out)
    tmp = out.with_suffix(".tmp")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(merged, indent=1), encoding="utf-8")
    tmp.replace(out)
    print(f"wrote {out} ({out.stat().st_size/1e6:.1f} MB), failed={len(failed)}, wall={merged['wall_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
