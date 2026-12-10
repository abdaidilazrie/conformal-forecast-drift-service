import numpy as np
from app.drift import StatisticalDriftMonitor


def test_drift_monitor_detects_shift():
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=500.0, scale=25.0, size=1000)

    monitor = StatisticalDriftMonitor(n_bins=10)
    monitor.fit_reference("target", ref)

    in_dist_live = rng.normal(loc=500.0, scale=25.0, size=200)
    ok_res = monitor.evaluate_drift("target", in_dist_live)
    assert ok_res["status"] == "OK"
    assert ok_res["psi"] < 0.10

    shifted_live = rng.normal(loc=565.0, scale=40.0, size=200)
    drift_res = monitor.evaluate_drift("target", shifted_live)
    assert drift_res["status"] == "DRIFT_DETECTED"
    assert drift_res["ks_p_value"] < 0.001
    assert drift_res["psi"] >= 0.25
