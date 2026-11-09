"""Build a machine-readable manifest for the mechanistic H100 program."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reports/mechanistic_h100/manifest.json")
    parser.add_argument("--benchmark-commit", default="5982abb")
    parser.add_argument("--twin-commit", default="2a0ed4f")
    args = parser.parse_args()

    outputs = [
        "reports/mechanistic_h100/summary.json",
        "reports/mechanistic_h100/data_foundation.json",
        "reports/mechanistic_h100/dataset_audit.json",
        "reports/mechanistic_h100/metrics.csv",
        "reports/mechanistic_h100/test_predictions.npz",
        "reports/mechanistic_h100/models.npz",
        "reports/mechanistic_h100/twin_prototype.json",
        "reports/mechanistic_h100/figures/primary_h20.png",
        "reports/mechanistic_h100/figures/twin_prototype.png",
        "reports/mechanistic_h100/phase_c/benchmark_aggregate_response.csv",
        "reports/mechanistic_h100/phase_c/benchmark_aggregate_response_residual.csv",
        "reports/mechanistic_h100/phase_c/randi_coverage.json",
        "reports/mechanistic_h100/phase_c/response_reliability.json",
    ]
    inputs = [
        "data/raw/baskoylu2026/neuropal_labels.tsv",
        "references/external/aconnectome_witvliet_2020_8_utf8.csv",
    ]
    payload = {
        "schema_version": 1,
        "program": "mechanistic-h100",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "NEGATIVE_BOUNDED_RESULT",
        "commits": {
            "benchmark": args.benchmark_commit,
            "twin_prototype": args.twin_commit,
            "head_at_manifest_generation": _git("rev-parse", "HEAD"),
            "dirty_state_at_generation": _git("status", "--porcelain").splitlines(),
        },
        "environment": {
            "manifest_generation": {
                "hostname": socket.gethostname(),
                "platform": platform.platform(),
                "python": sys.version.split()[0],
                "numpy": _version("numpy"),
                "pandas": _version("pandas"),
                "scikit_learn": _version("sklearn"),
                "torch": _version("torch"),
            },
            "official_run": {
                "hostname": "train-h100-02-0-0",
                "python": "3.12.3",
                "numpy": "1.26.4",
                "pandas": "2.2.3",
                "scikit_learn": "1.6.1",
                "torch": "2.8.0a0+5228986c39.nv25.06",
                "compute": "H100 pod; CPU closed-form ridge",
            },
        },
        "inputs": {
            "baskoylu_2026": {
                "doi": "doi:10.5061/dryad.w9ghx3g4v",
                "license": "CC0-1.0",
                "n_animals": 27,
                "frames_per_animal": 1600,
                "per_file_sha256": _per_file_hashes(),
            },
            "randi_2023_archive": {
                "path": "data/raw/randi2023/exported_data.tar.gz",
                "sha256": "d6e7b3d93175b40b7ae17bde2182835e9c2144388142c522ee9be3832f6ce836",
            },
            "connectome": {
                "path": "references/external/aconnectome_witvliet_2020_8_utf8.csv",
                "sha256": "04877a54cefa992c94e12a4ec305af382789d6a93c027295d171da8da060fbfe",
                "note": (
                    "Hash verified in the main checkout; the reference table is "
                    "untracked in the isolated worktree but present on the pod."
                ),
            },
            "files_hashed_in_worktree": {
                p: _sha256(ROOT / p) if (ROOT / p).exists() else "not_present"
                for p in inputs
            },
        },
        "commands": {
            "phase_a": (
                "PYTHONPATH=src python scripts/mechanistic_audit.py "
                "--data-dir data/raw/baskoylu2026/files "
                "--labels data/raw/baskoylu2026/neuropal_labels.tsv "
                "--connectome references/external/aconnectome_witvliet_2020_8_utf8.csv "
                "--out reports/mechanistic_h100"
            ),
            "phase_b": (
                "PYTHONPATH=src python scripts/mechanistic_benchmark.py "
                "--data-dir data/raw/baskoylu2026/files "
                "--labels data/raw/baskoylu2026/neuropal_labels.tsv "
                "--connectome references/external/aconnectome_witvliet_2020_8_utf8.csv "
                "--out reports/mechanistic_h100 --n-boot 2000 --source-head 5982abb"
            ),
            "phase_c": (
                "PYTHONPATH=src python scripts/phase2a_optogenetic_benchmark.py "
                "--rebuild-table"
            ),
            "phase_d": (
                "PYTHONPATH=src python scripts/mechanistic_twin_prototype.py "
                "--data-dir data/raw/baskoylu2026/files "
                "--labels data/raw/baskoylu2026/neuropal_labels.tsv "
                "--connectome references/external/aconnectome_witvliet_2020_8_utf8.csv "
                "--out reports/mechanistic_h100"
            ),
        },
        "outputs": {
            p: {"sha256": _sha256(ROOT / p), "bytes": (ROOT / p).stat().st_size}
            if (ROOT / p).exists()
            else {"status": "missing"}
            for p in outputs
        },
        "test_access_disclosure": (
            "An exploratory local run on the same split preceded protocol freeze; "
            "the pod run is a protocol-frozen replication, not a pristine "
            "first-look confirmatory test. No model or endpoint was changed after test."
        ),
        "claims": {
            "mechanistic_simulation": False,
            "validated_connectome_model": False,
            "digital_twin": False,
            "causal_validation": False,
            "predictive_negative_result": True,
        },
        "secrets": "No SSH keys, tokens, or private credentials are stored in this manifest.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(args.out), "outputs": len(outputs)}, indent=2))


def _version(name: str) -> str:
    try:
        mod = __import__(name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:
        return "not_installed"


def _per_file_hashes() -> dict[str, str]:
    path = ROOT / "reports/mechanistic_h100/data_foundation.json"
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("dataset", {}).get("source_sha256", {})


if __name__ == "__main__":
    main()
