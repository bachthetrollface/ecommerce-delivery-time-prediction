"""Centralized configuration for the delivery time prediction MLOps project."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Paths
    data_raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    data_processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    data_sample_dir: Path = PROJECT_ROOT / "data" / "sample"
    reports_dir: Path = PROJECT_ROOT / "reports"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"

    # Databases & tracking
    sqlite_db_path: Path = PROJECT_ROOT / "artifacts" / "predictions.db"
    mlflow_tracking_uri: str = f"sqlite:///{(PROJECT_ROOT / 'artifacts' / 'mlflow.db').as_posix()}"
    mlflow_experiment_name: str = "olist-delivery-time-prediction"
    registered_model_name: str = "delivery-time-predictor"
    model_alias: str = "champion"
    model_version_override: str | None = None

    # Local fallback bundle path (used before MLflow model is registered or for offline tests)
    local_bundle_path: Path = PROJECT_ROOT / "artifacts" / "champion_bundle.joblib"

    # API & UI
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_base_url: str = "http://localhost:8000"

    # Business & evaluation parameters (from README sections 3 & 4)
    route_min_samples: int = 30
    alert_budget_rate: float = 0.10
    eta_improvement_threshold: float = 0.05

    # Temporal split boundaries (Olist standard from README sections 3 & 4)
    train_start: str = "2017-01-01"
    train_end: str = "2018-01-01"
    train_label_cutoff: str = "2018-01-01"

    val_start: str = "2018-01-01"
    val_end: str = "2018-03-01"
    val_label_cutoff: str = "2018-04-01"

    test_start: str = "2018-04-01"
    test_end: str = "2018-06-01"
    test_label_cutoff: str = "2018-07-01"

    replay_start: str = "2018-07-01"
    replay_end: str = "2018-08-01"

    def ensure_dirs(self) -> None:
        for path in (
            self.data_raw_dir,
            self.data_processed_dir,
            self.data_sample_dir,
            self.reports_dir,
            self.artifacts_dir,
            self.sqlite_db_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    settings = Settings()
    if env_uri := os.getenv("MLFLOW_TRACKING_URI"):
        settings.mlflow_tracking_uri = env_uri
    return settings
