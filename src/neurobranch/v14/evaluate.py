"""V14 call-site wrappers that require the final evaluation contract."""

from __future__ import annotations

import numpy as np

from neurobranch.evaluation_final import EvaluationSpec, deterministic_panel
from neurobranch.evaluation_final.spec import SPEC_VERSION


def require_final_spec(spec: EvaluationSpec) -> None:
    if spec.metric_version != SPEC_VERSION:
        raise ValueError(f"V14 adapter requires {SPEC_VERSION}")
    if spec.prediction_mode not in {"conditional", "one_step"}:
        raise ValueError("deterministic adapter only supports conditional/one-step mode")


def final_deterministic(spec: EvaluationSpec, pred, target, reference) -> dict:
    require_final_spec(spec)
    p, y, r = np.asarray(pred), np.asarray(target), np.asarray(reference)
    if p.shape != y.shape or r.shape != y.shape:
        raise ValueError("prediction/target/reference shape mismatch")
    return deterministic_panel(p, y, r)
