from __future__ import annotations

import math
import numpy as np


class SplitConformalCalibrator:
    """
    Distribution-free Split Conformal Prediction calibrator.
    Provides finite-sample valid symmetric prediction intervals and
    critical-fractile asymmetric cost decisions.
    """

    def __init__(self) -> None:
        self.signed_residuals: np.ndarray | None = None
        self.abs_residuals: np.ndarray | None = None
        self.q_90: float = 0.0
        self.q_95: float = 0.0
        self.n_calibration: int = 0

    @staticmethod
    def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
        n = len(scores)
        if n == 0:
            raise ValueError("Calibration score array cannot be empty.")
        level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
        return float(np.quantile(scores, level, method="higher"))

    def calibrate(self, y_true: np.ndarray, y_pred: np.ndarray) -> SplitConformalCalibrator:
        y_t = np.asarray(y_true, dtype=np.float64)
        y_p = np.asarray(y_pred, dtype=np.float64)
        if y_t.shape != y_p.shape:
            raise ValueError("y_true and y_pred must share the exact same shape.")

        self.signed_residuals = y_t - y_p
        self.abs_residuals = np.abs(self.signed_residuals)
        self.n_calibration = len(self.abs_residuals)

        self.q_90 = self._finite_sample_quantile(self.abs_residuals, alpha=0.10)
        self.q_95 = self._finite_sample_quantile(self.abs_residuals, alpha=0.05)
        return self

    def predict_intervals(
        self,
        point_forecast: float,
        underage_cost: float = 3.0,
        overage_cost: float = 1.0,
    ) -> dict[str, float | tuple[float, float]]:
        if self.n_calibration == 0 or self.signed_residuals is None:
            raise RuntimeError("Calibrator must be fitted before calling predict_intervals.")

        interval_90 = (point_forecast - self.q_90, point_forecast + self.q_90)
        interval_95 = (point_forecast - self.q_95, point_forecast + self.q_95)

        # Critical fractile tau = c_u / (c_u + c_o) under asymmetric piecewise-linear loss
        tau = underage_cost / (underage_cost + overage_cost)
        residual_quantile_tau = float(np.quantile(self.signed_residuals, tau))
        cost_optimal_decision = point_forecast + residual_quantile_tau

        return {
            "point_forecast": float(point_forecast),
            "interval_90": interval_90,
            "interval_95": interval_95,
            "width_90": float(2.0 * self.q_90),
            "width_95": float(2.0 * self.q_95),
            "critical_fractile": float(tau),
            "cost_optimal_decision": float(cost_optimal_decision),
        }

    def evaluate_coverage(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> dict[str, float]:
        y_t = np.asarray(y_true, dtype=np.float64)
        y_p = np.asarray(y_pred, dtype=np.float64)

        in_90 = (y_t >= (y_p - self.q_90)) & (y_t <= (y_p + self.q_90))
        in_95 = (y_t >= (y_p - self.q_95)) & (y_t <= (y_p + self.q_95))

        return {
            "coverage_90": float(np.mean(in_90)),
            "coverage_95": float(np.mean(in_95)),
        }

    def to_dict(self) -> dict:
        return {
            "n_calibration": self.n_calibration,
            "q_90": self.q_90,
            "q_95": self.q_95,
            "signed_residuals": (
                self.signed_residuals.tolist() if self.signed_residuals is not None else []
            ),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> SplitConformalCalibrator:
        obj = cls()
        obj.n_calibration = int(payload["n_calibration"])
        obj.q_90 = float(payload["q_90"])
        obj.q_95 = float(payload["q_95"])
        obj.signed_residuals = np.asarray(payload["signed_residuals"], dtype=np.float64)
        obj.abs_residuals = np.abs(obj.signed_residuals)
        return obj
