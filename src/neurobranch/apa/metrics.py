"""Versioned point-metric extensions of the final V14 evaluator."""

import numpy as np
from scipy.stats import rankdata

from neurobranch.evaluation_final import EvaluationSpec
from neurobranch.v14.evaluate import final_deterministic

EXTENSION_VERSION = "apa-point-1"


def _nullable(value):
    return float(value) if np.isfinite(value) else None


def _correlation(prediction, target, axis):
    p = prediction - prediction.mean(axis=axis, keepdims=True)
    y = target - target.mean(axis=axis, keepdims=True)
    numerator = np.sum(p * y, axis=axis)
    denominator = np.sqrt(np.sum(p**2, axis=axis) * np.sum(y**2, axis=axis))
    defined = (denominator > 0) & (np.ptp(prediction, axis=axis) > 0) & (np.ptp(target, axis=axis) > 0)
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=defined)


def _correlation_summary(values):
    defined = values[np.isfinite(values)]
    return {
        "mean": float(defined.mean()) if defined.size else None,
        "defined_count": int(defined.size),
        "total_count": int(values.size),
    }


def point_panel(spec: EvaluationSpec, prediction, target, persistence):
    """Score complete matched arrays ordered as origin × horizon × channel."""
    p, y, ref = (np.asarray(a, dtype=float) for a in (prediction, target, persistence))
    if y.ndim != 3 or y.shape[1] != spec.horizon or y.size == 0:
        raise ValueError("target must be nonempty and match the declared horizon")
    if spec.axis_semantics != "time-major" or spec.missing_data_mask != "none":
        raise ValueError("point panel requires time-major complete arrays")
    scores = {key: _nullable(value) for key, value in final_deterministic(spec, p, y, ref).items()}
    total = np.sum((y - y.mean()) ** 2)
    scores["r2_pooled"] = float(1 - np.sum((p - y) ** 2) / total) if total > 0 else None
    scores["pearson_within_origin_channel"] = _correlation_summary(_correlation(p, y, axis=1))
    scores["spearman_within_origin_channel"] = _correlation_summary(
        _correlation(rankdata(p, axis=1), rankdata(y, axis=1), axis=1)
    )
    return scores
