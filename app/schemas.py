import math
from typing import Literal
from pydantic import BaseModel, Field, field_validator


def _ensure_finite(values: list[float], field_name: str) -> list[float]:
    for v in values:
        if not math.isfinite(v):
            raise ValueError(f"{field_name} must contain only finite numeric values.")
    return values


class PredictRequest(BaseModel):
    history: list[float] = Field(
        ...,
        min_length=24,
        description="Chronological list of at least 24 most recent historical observations.",
        examples=[[120.5 + (i % 24) * 2.1 for i in range(24)]],
    )
    hour_of_day: int = Field(
        default=12,
        ge=0,
        le=23,
        description="Target forecast hour of day (0-23).",
    )
    day_of_week: int = Field(
        default=2,
        ge=0,
        le=6,
        description="Target forecast day of week (0=Monday, 6=Sunday).",
    )
    underage_cost: float = Field(
        default=3.0,
        gt=0,
        description="Unit cost of under-forecasting / stockout (c_u) for asymmetric decisioning.",
    )
    overage_cost: float = Field(
        default=1.0,
        gt=0,
        description="Unit cost of over-forecasting / holding (c_o) for asymmetric decisioning.",
    )

    @field_validator("history")
    @classmethod
    def check_finite_values(cls, values: list[float]) -> list[float]:
        return _ensure_finite(values, "history")


class PredictResponse(BaseModel):
    point_forecast: float
    interval_90: tuple[float, float]
    interval_95: tuple[float, float]
    width_90: float
    width_95: float
    critical_fractile: float
    cost_optimal_decision: float


class DriftCheckRequest(BaseModel):
    live_values: list[float] = Field(
        ...,
        min_length=20,
        description="Recent window of live feature/target or residual values (minimum 20 samples).",
    )
    target_stream: Literal["target", "residuals"] = Field(
        default="target",
        description="Reference distribution against which to evaluate drift.",
    )

    @field_validator("live_values")
    @classmethod
    def check_finite_live_values(cls, values: list[float]) -> list[float]:
        return _ensure_finite(values, "live_values")


class DriftCheckResponse(BaseModel):
    target_stream: str
    sample_size: int
    ks_statistic: float
    ks_p_value: float
    psi: float
    status: Literal["OK", "WARNING", "DRIFT_DETECTED"]
    recommendation: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    calibration_samples: int
    q_90_radius: float
    q_95_radius: float
    empirical_test_coverage_90: float
    empirical_test_coverage_95: float
