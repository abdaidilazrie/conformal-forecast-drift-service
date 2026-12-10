from __future__ import annotations

import numpy as np
import lightgbm as lgb


FEATURE_NAMES = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "lag_24",
    "rolling_mean_6",
    "rolling_std_6",
    "rolling_mean_24",
    "rolling_std_24",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]


def extract_single_feature_vector(
    history: list[float] | np.ndarray,
    hour_of_day: int,
    day_of_week: int,
) -> np.ndarray:
    """Build a single 14-dimensional causal feature vector from the latest 24+ observations."""
    arr = np.asarray(history, dtype=np.float64)
    if arr.shape[0] < 24:
        raise ValueError(f"Expected at least 24 historical points, got {arr.shape[0]}.")

    window_24 = arr[-24:]
    window_6 = arr[-6:]

    hour_rad = 2.0 * np.pi * (hour_of_day % 24) / 24.0
    dow_rad = 2.0 * np.pi * (day_of_week % 7) / 7.0

    features = np.array(
        [
            window_24[-1],                    # lag_1
            window_24[-2],                    # lag_2
            window_24[-3],                    # lag_3
            window_24[-6],                    # lag_6
            window_24[-12],                   # lag_12
            window_24[-24],                   # lag_24
            float(np.mean(window_6)),         # rolling_mean_6
            float(np.std(window_6, ddof=0)),  # rolling_std_6
            float(np.mean(window_24)),        # rolling_mean_24
            float(np.std(window_24, ddof=0)), # rolling_std_24
            float(np.sin(hour_rad)),          # hour_sin
            float(np.cos(hour_rad)),          # hour_cos
            float(np.sin(dow_rad)),           # dow_sin
            float(np.cos(dow_rad)),           # dow_cos
        ],
        dtype=np.float64,
    )
    return features


def build_supervised_dataset(
    series: np.ndarray,
    hours: np.ndarray,
    days_of_week: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform a 1D chronological series into supervised (X, y) matrices starting at t=24."""
    n = len(series)
    if n <= 24:
        raise ValueError("Series length must exceed 24 to construct lagged targets.")

    num_samples = n - 24
    X = np.empty((num_samples, len(FEATURE_NAMES)), dtype=np.float64)
    y = np.empty(num_samples, dtype=np.float64)

    for idx, t in enumerate(range(24, n)):
        X[idx] = extract_single_feature_vector(
            history=series[t - 24 : t],
            hour_of_day=int(hours[t]),
            day_of_week=int(days_of_week[t]),
        )
        y[idx] = float(series[t])

    return X, y


class TimeSeriesForecaster:
    """Wrapper around LightGBM Regressor for low-latency single-step and batch inference."""

    def __init__(self, random_state: int = 42) -> None:
        self.model = lgb.LGBMRegressor(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.9,
            subsample=0.9,
            random_state=random_state,
            n_jobs=1,
            verbose=-1,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> TimeSeriesForecaster:
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_2d = np.atleast_2d(X)
        return np.asarray(self.model.predict(X_2d), dtype=np.float64)
