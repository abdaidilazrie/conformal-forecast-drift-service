import numpy as np
from app.conformal import SplitConformalCalibrator


def test_conformal_finite_sample_coverage():
    rng = np.random.default_rng(7)
    y_cal = rng.normal(loc=100.0, scale=15.0, size=1000)
    y_cal_pred = np.full_like(y_cal, 100.0)

    calibrator = SplitConformalCalibrator().calibrate(y_true=y_cal, y_pred=y_cal_pred)
    assert calibrator.q_95 >= calibrator.q_90 > 0.0

    y_test = rng.normal(loc=100.0, scale=15.0, size=2000)
    y_test_pred = np.full_like(y_test, 100.0)
    metrics = calibrator.evaluate_coverage(y_true=y_test, y_pred=y_test_pred)

    assert metrics["coverage_90"] >= 0.87
    assert metrics["coverage_95"] >= 0.92


def test_interval_ordering_and_asymmetric_decision():
    rng = np.random.default_rng(11)
    residuals = rng.normal(0.0, 10.0, size=500)
    calibrator = SplitConformalCalibrator().calibrate(
        y_true=50.0 + residuals,
        y_pred=np.full(500, 50.0),
    )

    out = calibrator.predict_intervals(
        point_forecast=50.0,
        underage_cost=9.0,
        overage_cost=1.0,
    )
    assert out["interval_95"][0] <= out["interval_90"][0] <= out["point_forecast"]
    assert out["point_forecast"] <= out["interval_90"][1] <= out["interval_95"][1]
    # High underage penalty (tau = 0.90) must shift optimal decision above median point forecast
    assert out["critical_fractile"] == 0.9
    assert out["cost_optimal_decision"] > out["point_forecast"]
