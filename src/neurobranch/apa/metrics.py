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


def trial_hierarchical_pearson(sessions):
    """Reduce per-neuron Pearson over trials, then over equally weighted sessions.

    Each session contains (prediction, target, optional Boolean mask) trials.
    Trial arrays are [horizon, channel] and may vary in length and channel count.
    Undefined correlations are omitted at each level and counted explicitly.
    """
    session_values = []
    counts = {"neurons_defined": 0, "neurons_total": 0, "trials_defined": 0, "trials_total": 0}
    for trials in sessions:
        trial_values = []
        for prediction, target, mask in trials:
            p, y = np.asarray(prediction, float), np.asarray(target, float)
            if p.ndim != 2 or p.shape != y.shape or not p.size:
                raise ValueError("trial must have matching, nonempty [horizon, channel] arrays")
            valid = np.ones_like(y, dtype=bool) if mask is None else np.asarray(mask)
            if valid.shape != y.shape or valid.dtype != np.dtype(bool):
                raise ValueError("trial mask must be Boolean with the same shape as its target")
            if not np.isfinite(p[valid]).all() or not np.isfinite(y[valid]).all():
                raise ValueError("nonfinite values in observed trial coordinates")
            neuron_values = []
            for neuron in range(y.shape[1]):
                included = valid[:, neuron]
                if included.sum() < 2:
                    continue
                value = _correlation(p[included, neuron], y[included, neuron], axis=0)
                if np.isfinite(value):
                    neuron_values.append(value)
            counts["neurons_defined"] += len(neuron_values)
            counts["neurons_total"] += y.shape[1]
            counts["trials_total"] += 1
            if neuron_values:
                trial_values.append(float(np.mean(neuron_values)))
        counts["trials_defined"] += len(trial_values)
        session_values.append(float(np.mean(trial_values)) if trial_values else None)
    defined = [value for value in session_values if value is not None]
    return {
        "pearson": float(np.mean(defined)) if defined else None,
        "per_session": session_values,
        "sessions_defined": len(defined),
        "sessions_total": len(session_values),
        **counts,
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
