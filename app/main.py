from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
import joblib
from fastapi import FastAPI, HTTPException

from app.conformal import SplitConformalCalibrator
from app.drift import StatisticalDriftMonitor
from app.forecaster import TimeSeriesForecaster, extract_single_feature_vector
from app.schemas import (
    DriftCheckRequest,
    DriftCheckResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "calibration_metadata.json"

state: dict = {
    "forecaster": None,
    "calibrator": None,
    "drift_monitor": None,
    "metrics": {},
}


def load_or_bootstrap_state() -> None:
    """Load saved artifacts from disk, or run an in-memory training bootstrap if absent."""
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        from scripts.train_and_calibrate import run_pipeline

        run_pipeline(save_to_disk=True)

    forecaster: TimeSeriesForecaster = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    calibrator = SplitConformalCalibrator.from_dict(metadata["conformal"])
    drift_monitor = StatisticalDriftMonitor.from_dict(metadata["drift"])

    state["forecaster"] = forecaster
    state["calibrator"] = calibrator
    state["drift_monitor"] = drift_monitor
    state["metrics"] = metadata["test_metrics"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_or_bootstrap_state()
    yield
    state.clear()


app = FastAPI(
    title="Probabilistic Forecasting & Data-Drift Monitoring Service",
    description=(
        "Enterprise time-series inference service combining LightGBM forecasting, "
        "Split Conformal Prediction intervals (90%/95%), asymmetric cost decisioning, "
        "and Kolmogorov-Smirnov / PSI distribution-drift alerts."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    calibrator: SplitConformalCalibrator | None = state.get("calibrator")
    metrics: dict = state.get("metrics", {})
    if calibrator is None:
        raise HTTPException(status_code=503, detail="Service artifacts not initialized.")

    return HealthResponse(
        status="healthy",
        model_loaded=state.get("forecaster") is not None,
        calibration_samples=calibrator.n_calibration,
        q_90_radius=round(calibrator.q_90, 4),
        q_95_radius=round(calibrator.q_95, 4),
        empirical_test_coverage_90=round(metrics.get("coverage_90", 0.0), 4),
        empirical_test_coverage_95=round(metrics.get("coverage_95", 0.0), 4),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    forecaster: TimeSeriesForecaster | None = state.get("forecaster")
    calibrator: SplitConformalCalibrator | None = state.get("calibrator")
    if forecaster is None or calibrator is None:
        raise HTTPException(status_code=503, detail="Forecaster or calibrator not loaded.")

    x_vec = extract_single_feature_vector(
        history=request.history,
        hour_of_day=request.hour_of_day,
        day_of_week=request.day_of_week,
    )
    point_pred = float(forecaster.predict(x_vec)[0])
    result = calibrator.predict_intervals(
        point_forecast=point_pred,
        underage_cost=request.underage_cost,
        overage_cost=request.overage_cost,
    )

    return PredictResponse(
        point_forecast=round(float(result["point_forecast"]), 4),
        interval_90=(
            round(float(result["interval_90"][0]), 4),
            round(float(result["interval_90"][1]), 4),
        ),
        interval_95=(
            round(float(result["interval_95"][0]), 4),
            round(float(result["interval_95"][1]), 4),
        ),
        width_90=round(float(result["width_90"]), 4),
        width_95=round(float(result["width_95"]), 4),
        critical_fractile=round(float(result["critical_fractile"]), 4),
        cost_optimal_decision=round(float(result["cost_optimal_decision"]), 4),
    )


@app.post("/drift-check", response_model=DriftCheckResponse)
def check_drift(request: DriftCheckRequest) -> DriftCheckResponse:
    drift_monitor: StatisticalDriftMonitor | None = state.get("drift_monitor")
    if drift_monitor is None:
        raise HTTPException(status_code=503, detail="Drift monitor not initialized.")

    try:
        report = drift_monitor.evaluate_drift(
            name=request.target_stream,
            live_values=request.live_values,
        )
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return DriftCheckResponse(**report)
