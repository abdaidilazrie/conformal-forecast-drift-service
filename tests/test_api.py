from fastapi.testclient import TestClient
from app.main import app


def test_api_end_to_end():
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "healthy"
        assert health_data["model_loaded"] is True

        history = [480.0 + (i % 24) * 4.5 for i in range(24)]
        pred_resp = client.post(
            "/predict",
            json={
                "history": history,
                "hour_of_day": 18,
                "day_of_week": 2,
                "underage_cost": 3.0,
                "overage_cost": 1.0,
            },
        )
        assert pred_resp.status_code == 200
        pred_data = pred_resp.json()
        assert pred_data["interval_95"][0] <= pred_data["interval_90"][0]
        assert pred_data["interval_90"][1] <= pred_data["interval_95"][1]

        drift_resp = client.post(
            "/drift-check",
            json={
                "live_values": [950.0 + i * 2.0 for i in range(40)],
                "target_stream": "target",
            },
        )
        assert drift_resp.status_code == 200
        assert drift_resp.json()["status"] == "DRIFT_DETECTED"
