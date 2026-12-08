"""Self-contained serving bundle packaging ETA model, late classifier, threshold, geo lookup, and metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd

from src.features import ensure_feature_columns
from src.schemas import ALLOWED_FEATURE_COLUMNS


@dataclass
class DeliveryModelBundle:
    eta_model: Any
    late_model: Any
    alert_threshold: float
    geo_lookup: Dict[str, Tuple[float, float]]
    feature_columns: list[str] = field(default_factory=lambda: list(ALLOWED_FEATURE_COLUMNS))
    metadata: Dict[str, Any] = field(default_factory=dict)

    def predict_df(self, features_df: pd.DataFrame) -> pd.DataFrame:
        X = ensure_feature_columns(features_df)
        eta_pred = np.maximum(0.0, np.asarray(self.eta_model.predict(X), dtype=float))
        proba = np.asarray(self.late_model.predict_proba(X)[:, 1], dtype=float)
        proba = np.clip(proba, 0.0, 1.0)
        alerts = proba >= float(self.alert_threshold)
        return pd.DataFrame(
            {
                "eta_days": eta_pred,
                "late_probability": proba,
                "late_alert": alerts,
            }
        )

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "DeliveryModelBundle":
        bundle = joblib.load(path)
        if not isinstance(bundle, cls):
            raise TypeError(f"Expected DeliveryModelBundle at {path}, got {type(bundle)}")
        return bundle


def create_simple_median_bundle(
    median_eta: float = 11.0,
    base_late_rate: float = 0.075,
    alert_threshold: float = 0.15,
    geo_lookup: Dict[str, Tuple[float, float]] | None = None,
    version: str = "median-bootstrap-v0",
) -> DeliveryModelBundle:
    """Create a minimal median/constant bundle for Step 2 end-to-end smoke runs."""
    from src.models.baselines import GlobalMedianBaseline, RouteLateRateBaseline

    dummy_X = pd.DataFrame(
        {
            "route": ["SP->SP", "SP->RJ"],
        }
    )
    eta_m = GlobalMedianBaseline().fit(dummy_X, np.array([median_eta, median_eta]))
    late_m = RouteLateRateBaseline(min_samples=100).fit(dummy_X, np.array([0, 1]))
    late_m.global_rate_ = base_late_rate
    return DeliveryModelBundle(
        eta_model=eta_m,
        late_model=late_m,
        alert_threshold=alert_threshold,
        geo_lookup=geo_lookup or {},
        metadata={
            "model_version": version,
            "eta_model_name": "GlobalMedianBaseline",
            "late_model_name": "RouteLateRateBaseline",
            "git_commit": "bootstrap",
            "dvc_version": "none",
        },
    )
