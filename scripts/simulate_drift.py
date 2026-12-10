from __future__ import annotations

import httpx
import numpy as np
from scripts.train_and_calibrate import generate_synthetic_load_series


def main(base_url: str = "http://localhost:8000") -> None:
    series, hours, days_of_week = generate_synthetic_load_series(n_hours=3600, seed=99)
    in_dist_window = series[-120:].tolist()

    # Inject a +18% demand surge + elevated variance (simulating a regime shift)
    rng = np.random.default_rng(123)
    drifted_window = (series[-120:] * 1.18 + rng.normal(0.0, 28.0, size=120)).tolist()

    with httpx.Client(base_url=base_url, timeout=10.0) as client:
        health = client.get("/health").json()
        print("1. Health Check:", health)

        pred = client.post(
            "/predict",
            json={
                "history": series[-25:-1].tolist(),
                "hour_of_day": int(hours[-1]),
                "day_of_week": int(days_of_week[-1]),
                "underage_cost": 4.0,
                "overage_cost": 1.0,
            },
        ).json()
        print("\n2. Probabilistic Forecast & Asymmetric Decision:", pred)

        drift_ok = client.post(
            "/drift-check",
            json={"live_values": in_dist_window, "target_stream": "target"},
        ).json()
        print("\n3. In-Distribution Drift Check:", drift_ok)

        drift_alert = client.post(
            "/drift-check",
            json={"live_values": drifted_window, "target_stream": "target"},
        ).json()
        print("\n4. Regime-Shift Drift Check:", drift_alert)


if __name__ == "__main__":
    main()
