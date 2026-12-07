"""Read-only Studio integration surface for V12.

Only executed exploratory capabilities are exposed.  Intervention prediction and
stochastic simulation are hard-disabled.  The UI must show the information
contract labels from CAPABILITY_MANIFEST.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ARCHIVE = Path(__file__).resolve().parents[4] / ".research" / "neurobranch-v12"
RAW = ARCHIVE / "raw" / "V12_RAW_RESULTS.json"
METRICS = ARCHIVE / "V12_METRICS.json"
MANIFEST = ARCHIVE / "CAPABILITY_MANIFEST.json"


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def capabilities() -> list[dict[str, Any]]:
    m = _load(MANIFEST)
    return [
        {
            "id": c["id"],
            "status": c["status"],
            "claim_level": c["claim_level"],
            "label": c["studio"].get("label", ""),
            "exposed": bool(c["studio"].get("api_exposed", c["studio"].get("exposed"))),
            "promotion": c["promotion"],
        }
        for c in m["capabilities"]
    ]


def forecast_payload() -> dict[str, Any]:
    raw = _load(RAW)
    return {
        "contract": "retrospective within-recording; Baskoylu prior-used; L1; not confirmation",
        "models": raw["forecasting"]["summary"],
        "per_recording": raw["forecasting"]["per_recording"],
        "note": "Lower ratio is better. The shifted-target control is part of the payload.",
    }


def population_payload() -> dict[str, Any]:
    m = _load(METRICS)
    return {
        "contract": "exploratory; Baskoylu 2026; matched targets and features; not causal",
        "h1": m["population"]["h1"],
        "h5": m["population"]["h5"],
        "note": m["population"].get("note", ""),
    }


def multiscale_payload() -> dict[str, Any]:
    m = _load(METRICS)
    return {
        "contract": "descriptive; Baskoylu 2026; real timestamps; no mechanism claim",
        "per_recording": m["multiscale"]["per_recording"],
        "horizon_ratio": m["multiscale"]["horizon_ratio_by_model"],
        "oscillatory": m["oscillatory"]["summary"],
    }


def behaviour_payload() -> dict[str, Any]:
    m = _load(METRICS)
    return {
        "contract": "exploratory animal-disjoint reanalysis; Atanas prior-used; not causal control",
        "continuous": m["behaviour"]["continuous"],
        "categorical": m["behaviour"]["categorical"],
        "incremental_vs_B1": m["behaviour"]["incremental_vs_B1"],
    }


def stochastic_diagnostics_payload() -> dict[str, Any]:
    m = _load(METRICS)
    return {
        "contract": "diagnostic only; not a simulation; no L5",
        "diagnosis": m["stochastic"]["diagnosis"],
        "gate": m["stochastic"]["gate"],
        "rollout": m["stochastic"]["rollout"],
    }


def intervention_payload() -> dict[str, Any]:
    raise PermissionError("Intervention prediction is disabled: L6 is blocked.")


def digital_twin_payload() -> dict[str, Any]:
    raise PermissionError("No validated digital twin exists; stochastic gate failed.")
