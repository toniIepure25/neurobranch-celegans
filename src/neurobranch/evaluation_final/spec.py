"""Fail-closed evaluation specification for the V14 external benchmark interface."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

SPEC_VERSION = "v14-eval-1"


class InterfaceError(ValueError):
    """Incompatible or under-specified evaluation request."""


@dataclass(frozen=True)
class EvaluationSpec:
    model_id: str
    dataset_id: str
    recording_id: str
    statistical_unit: str
    prediction_mode: str
    information_contract: str
    forecast_origin: int
    context_length: int
    horizon: int
    target_population: str
    predictive_law: str
    units: str
    axis_semantics: str
    missing_data_mask: str
    score_estimator: str
    aggregation: str
    seed: int
    metric_version: str = SPEC_VERSION

    REQUIRED = (
        "model_id", "dataset_id", "recording_id", "statistical_unit", "prediction_mode",
        "information_contract", "forecast_origin", "context_length", "horizon",
        "target_population", "predictive_law", "units", "axis_semantics",
        "missing_data_mask", "score_estimator", "aggregation", "seed",
    )
    ALLOWED_ESTIMATORS = {"empirical", "fair", "crossfit"}
    ALLOWED_MODES = {"conditional", "autonomous", "one_step"}
    ALLOWED_UNITS = {"recording", "animal"}

    def __post_init__(self) -> None:
        for name in self.REQUIRED:
            value = getattr(self, name)
            if value is None or (isinstance(value, str) and not value.strip()):
                raise InterfaceError(f"missing required field: {name}")
        if self.metric_version != SPEC_VERSION:
            raise InterfaceError(f"metric_version must be {SPEC_VERSION!r}, got {self.metric_version!r}")
        if self.statistical_unit not in self.ALLOWED_UNITS:
            raise InterfaceError(f"unsupported statistical unit: {self.statistical_unit}")
        if self.prediction_mode not in self.ALLOWED_MODES:
            raise InterfaceError(f"unsupported prediction mode: {self.prediction_mode}")
        if self.score_estimator not in self.ALLOWED_ESTIMATORS:
            raise InterfaceError(f"unsupported score estimator: {self.score_estimator}")
        if self.horizon < 1 or self.context_length < 1:
            raise InterfaceError("horizon and context_length must be >= 1")
        if self.forecast_origin < self.context_length:
            raise InterfaceError("forecast_origin must be >= context_length")
        if self.axis_semantics not in {"time-major", "neuron-major"}:
            raise InterfaceError("axis_semantics must be time-major or neuron-major")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MetricRequest:
    metric_id: str
    estimand: str
    axis: str
    normalization: str
    pair_set: str | None = None
    level: float | None = None
    swap_roles: bool = False

    def __post_init__(self) -> None:
        if not self.metric_id.strip():
            raise InterfaceError("metric_id is required")
        if not self.estimand.strip():
            raise InterfaceError("estimand is required")
        if not self.axis.strip():
            raise InterfaceError("axis is required")


@dataclass
class EvaluationRecord:
    spec: EvaluationSpec
    metrics: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)


def validate_metric_compatibility(spec: EvaluationSpec, metric: MetricRequest) -> None:
    """Fail closed on known incompatibilities rather than silently rescoring."""
    joint = metric.axis in {"joint_trajectory", "trajectory"}
    if joint and spec.prediction_mode == "one_step" and spec.horizon > 1:
        raise InterfaceError("joint trajectory metric requested for one-step mode")
    if metric.metric_id.startswith("energy") and metric.axis == "marginal" and metric.estimand == "joint":
        raise InterfaceError("marginal axis cannot carry a joint estimand")
    if metric.metric_id.startswith("variogram") and metric.pair_set is None:
        raise InterfaceError("variogram metric requires an explicit pair_set")
    if metric.level is not None and not (0 < metric.level < 1):
        raise InterfaceError("level must be in (0,1)")


def require_same_target(a: Sequence[float], b: Sequence[float]) -> None:
    if len(a) != len(b):
        raise InterfaceError("target dimensions differ")
    if any(x != y for x, y in zip(a, b)):
        raise InterfaceError("target values differ")
