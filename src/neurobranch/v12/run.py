"""CLI for V12 experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiments import run_all


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(".research/neurobranch-v12/raw"))
    args = ap.parse_args()
    res = run_all(args.out)
    print(json.dumps({
        "seconds": res["seconds"],
        "n_baskoylu": res["audits"]["baskoylu"]["n_recordings"],
        "n_atanas": res["audits"]["atanas"]["n_recordings"],
        "n_dunn": res["audits"]["dunn"]["n_local_samples"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
