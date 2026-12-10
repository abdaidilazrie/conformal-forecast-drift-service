from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np

from app.conformal import SplitConformalCalibrator
from app.drift import StatisticalDriftMonitor
from app.forecaster import TimeSeriesForecaster, build_supervised_dataset

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def generate_synthetic_load_series(
    n_hours: int = 3600, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate realistic hourly energy/demand series with diurnal + weekly cycles,
    mild linear trend, and heteroscedastic peak-hour variance.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_hours)
    hours = t % 24
    days_of_week = (t // 24) % 7

    base = 500.0 + 0.015 * t
    diurnal = 85.0 * np.sin(2.0 * np.pi * (hours - 7) / 24.0) + 30.0 * np.cos(
        4.0 * np.pi * hours / 24.0
    )
    weekly = np.where(days_of_week >= 5, -45.0, 20.0)
    sigma_t = 12.0 + 6.0 * (hours >= 17) * (hours <= 21)
    noise = rng.normal(loc=0.0, scale=sigma_t, size=n_hours)

    series = base + diurnal + weekly + noise
    return series, hours, days_of_week


def run_pipeline(save_to_disk: bool = True) -> dict:
    series, hours, days_of_week = generate_synthetic_load_series(n_hours=3600, seed=42)
    X, y = build_supervised_dataset(series, hours, days_of_week)

    # Chronological split: 65% Train, 20% Conformal Calibration, 15% Out-of-Sample Test
    n_total = len(X)
    train_end = int(0.65 * n_total)
    cal_end = int(0.85 * n_total)

    X_train, y_train = X[:train_end], y[:train_end]
    X_cal, y_cal = X[train_end:cal_end], y[train_end:cal_end]
    X_test, y_test = X[cal_end:], y[cal_end:]

    forecaster = TimeSeriesForecaster(random_state=42).fit(X_train, y_train)

    cal_preds = forecaster.predict(X_cal)
    calibrator = SplitConformalCalibrator().calibrate(y_true=y_cal, y_pred=cal_preds)

    test_preds = forecaster.predict(X_test)
    coverage_metrics = calibrator.evaluate_coverage(y_true=y_test, y_pred=test_preds)
    mae_test = float(np.mean(np.abs(y_test - test_preds)))

    drift_monitor = StatisticalDriftMonitor(n_bins=10)
    drift_monitor.fit_reference("target", y_cal)
    drift_monitor.fit_reference("residuals", y_cal - cal_preds)

    metadata = {
        "conformal": calibrator.to_dict(),
        "drift": drift_monitor.to_dict(),
        "test_metrics": {
            "test_samples": int(len(y_test)),
            "mae": round(mae_test, 4),
            "coverage_90": round(coverage_metrics["coverage_90"], 4),
            "coverage_95": round(coverage_metrics["coverage_95"], 4),
        },
    }

    if save_to_disk:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(forecaster, ARTIFACTS_DIR / "model.joblib")
        with open(ARTIFACTS_DIR / "calibration_metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    print("=== Training & Conformal Calibration Complete ===")
    print(f"Calibration samples (n): {calibrator.n_calibration}")
    print(f"90% Conformal Half-Width (q_90): {calibrator.q_90:.3f}")
    print(f"95% Conformal Half-Width (q_95): {calibrator.q_95:.3f}")
    print(f"Out-of-Sample MAE: {mae_test:.3f}")
    print(f"Out-of-Sample Empirical 90% Coverage: {coverage_metrics['coverage_90']:.2%}")
    print(f"Out-of-Sample Empirical 95% Coverage: {coverage_metrics['coverage_95']:.2%}")
    return metadata


if __name__ == "__main__":
    run_pipeline(save_to_disk=True)
