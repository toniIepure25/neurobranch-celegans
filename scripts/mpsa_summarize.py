"""Print compact summaries of MPSA result JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def synthetic(path: Path) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    for kind in ("linear", "switching", "markov"):
        for h in ("h1", "h4"):
            r = d[kind][h]
            parts = [f"{k}={r[k]['mean_nmse']:.4f}" for k in ("L1", "L2", "L4", "L8", "L16", "L32")]
            rec = r["latent_recovery"]
            print(f"{kind:9s} {h} " + " ".join(parts) +
                  f" | oracle={r['oracle']['mean_nmse']} R2 L1={rec['L1']['mean_r2']:.3f} L32={rec['L32']['mean_r2']:.3f}")


def forecasting(path: Path) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    for h, rows in d["horizons"].items():
        print(f"== {h}")
        for name, v in rows.items():
            print(f"  {name:16s} mean={v['mean_nmse']:.4f} ci={v['ci95'][0]:.4f},{v['ci95'][1]:.4f} n={v['n_subjects']}")
    print("== markov")
    for name, v in d["markov"].items():
        print(f"  {name:20s} mean={v['mean_nmse']:.4f} ci={v['ci95'][0]:.4f},{v['ci95'][1]:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["synthetic", "forecasting"])
    ap.add_argument("path", type=Path)
    args = ap.parse_args()
    {"synthetic": synthetic, "forecasting": forecasting}[args.kind](args.path)


if __name__ == "__main__":
    main()
