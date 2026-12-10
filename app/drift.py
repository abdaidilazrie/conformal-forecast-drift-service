from __future__ import annotations

import numpy as np
from scipy import stats


class StatisticalDriftMonitor:
    """
    Two-stage distributional shift detector combining:
      1. Two-sample Kolmogorov-Smirnov (KS) non-parametric ECDF test
      2. Quantile-binned Population Stability Index (PSI)
    """

    def __init__(self, n_bins: int = 10, eps: float = 1e-6) -> None:
        self.n_bins = n_bins
        self.eps = eps
        self.reference_samples: dict[str, np.ndarray] = {}
        self.bin_edges: dict[str, np.ndarray] = {}
        self.ref_proportions: dict[str, np.ndarray] = {}

    def fit_reference(self, name: str, reference_values: np.ndarray) -> None:
        ref = np.asarray(reference_values, dtype=np.float64)
        if ref.ndim != 1 or len(ref) < 20:
            raise ValueError("Reference distribution must be 1D with at least 20 samples.")

        quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
        edges = np.unique(np.quantile(ref, quantiles))
        if len(edges) < 2:
            edges = np.array([-np.inf, float(edges[0]), np.inf], dtype=np.float64)
        else:
            edges[0] = -np.inf
            edges[-1] = np.inf

        counts, _ = np.histogram(ref, bins=edges)
        proportions = np.clip(counts / len(ref), self.eps, None)
        proportions = proportions / np.sum(proportions)

        self.reference_samples[name] = ref
        self.bin_edges[name] = edges
        self.ref_proportions[name] = proportions

    def evaluate_drift(self, name: str, live_values: list[float] | np.ndarray) -> dict:
        if name not in self.reference_samples:
            raise KeyError(f"Unknown reference stream '{name}'.")

        ref = self.reference_samples[name]
        live = np.asarray(live_values, dtype=np.float64)

        # 1. Two-sample Kolmogorov-Smirnov test
        ks_result = stats.ks_2samp(ref, live, alternative="two-sided", method="auto")
        ks_stat = float(ks_result.statistic)
        ks_p_value = float(ks_result.pvalue)

        # 2. Population Stability Index (PSI)
        edges = self.bin_edges[name]
        ref_pct = self.ref_proportions[name]
        live_counts, _ = np.histogram(live, bins=edges)
        live_pct = np.clip(live_counts / len(live), self.eps, None)
        live_pct = live_pct / np.sum(live_pct)

        psi = float(np.sum((live_pct - ref_pct) * np.log(live_pct / ref_pct)))

        # Severity classification
        if psi >= 0.25 or ks_p_value < 0.001:
            status = "DRIFT_DETECTED"
            recommendation = (
                "Severe distributional shift detected. Trigger conformal recalibration "
                "and retrain base forecaster on recent window."
            )
        elif psi >= 0.10 or ks_p_value < 0.01:
            status = "WARNING"
            recommendation = (
                "Moderate distributional shift observed. Increase monitoring cadence "
                "and audit empirical interval coverage."
            )
        else:
            status = "OK"
            recommendation = "Distribution remains statistically consistent with calibration baseline."

        return {
            "target_stream": name,
            "sample_size": int(len(live)),
            "ks_statistic": round(ks_stat, 6),
            "ks_p_value": round(ks_p_value, 6),
            "psi": round(psi, 6),
            "status": status,
            "recommendation": recommendation,
        }

    def to_dict(self) -> dict:
        return {
            "n_bins": self.n_bins,
            "eps": self.eps,
            "streams": {
                name: {
                    "reference_samples": self.reference_samples[name].tolist(),
                    "bin_edges": [
                        None if np.isneginf(x) or np.isposinf(x) else float(x)
                        for x in self.bin_edges[name]
                    ],
                    "ref_proportions": self.ref_proportions[name].tolist(),
                }
                for name in self.reference_samples
            },
        }

    @classmethod
    def from_dict(cls, payload: dict) -> StatisticalDriftMonitor:
        obj = cls(n_bins=int(payload["n_bins"]), eps=float(payload["eps"]))
        for name, data in payload["streams"].items():
            obj.reference_samples[name] = np.asarray(data["reference_samples"], dtype=np.float64)
            raw_edges = data["bin_edges"]
            edges = np.array(
                [
                    -np.inf if i == 0 else (np.inf if i == len(raw_edges) - 1 else float(val))
                    for i, val in enumerate(raw_edges)
                ],
                dtype=np.float64,
            )
            obj.bin_edges[name] = edges
            obj.ref_proportions[name] = np.asarray(data["ref_proportions"], dtype=np.float64)
        return obj
