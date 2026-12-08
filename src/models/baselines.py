"""Reference baselines matching README Section 3 (Olist promised date, global/route median, route late rate)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


class PromisedDateBaseline(BaseEstimator, RegressorMixin):
    """Uses Olist promised_days directly as ETA prediction."""

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "PromisedDateBaseline":
        self.fallback_ = float(np.nanmedian(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        vals = pd.to_numeric(X["promised_days"], errors="coerce").fillna(self.fallback_)
        return vals.to_numpy(dtype=float)


class GlobalMedianBaseline(BaseEstimator, RegressorMixin):
    """Predicts exact global training median ETA (keeps .5 if present)."""

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "GlobalMedianBaseline":
        self.global_median_ = float(np.median(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.global_median_, dtype=float)


class RouteMedianETABaseline(BaseEstimator, RegressorMixin):
    """Route-level (seller_state->customer_state) median ETA with global fallback for rare routes (< min_samples)."""

    def __init__(self, min_samples: int = 30) -> None:
        self.min_samples = min_samples

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "RouteMedianETABaseline":
        df = pd.DataFrame({"route": X["route"].astype(str).values, "y": np.asarray(y, dtype=float)})
        self.global_median_ = float(np.median(df["y"]))
        stats = df.groupby("route")["y"].agg(["count", "median"])
        valid = stats[stats["count"] >= self.min_samples]
        self.route_medians_: dict[str, float] = valid["median"].astype(float).to_dict()
        self.route_counts_: dict[str, int] = stats["count"].astype(int).to_dict()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        routes = X["route"].astype(str)
        return np.array(
            [self.route_medians_.get(r, self.global_median_) for r in routes],
            dtype=float,
        )


class RouteLateRateBaseline(BaseEstimator, ClassifierMixin):
    """Route-level historical late rate with global fallback for rare routes (< min_samples)."""

    def __init__(self, min_samples: int = 30) -> None:
        self.min_samples = min_samples

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "RouteLateRateBaseline":
        df = pd.DataFrame({"route": X["route"].astype(str).values, "y": np.asarray(y, dtype=float)})
        self.classes_ = np.array([0, 1])
        self.global_rate_ = float(np.mean(df["y"]))
        stats = df.groupby("route")["y"].agg(["count", "mean"])
        valid = stats[stats["count"] >= self.min_samples]
        self.route_rates_: dict[str, float] = valid["mean"].astype(float).to_dict()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        routes = X["route"].astype(str)
        p1 = np.array(
            [self.route_rates_.get(r, self.global_rate_) for r in routes],
            dtype=float,
        )
        p1 = np.clip(p1, 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
