"""Load active DeliveryModelBundle from MLflow Model Registry (by alias/version) or local fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

from src.config import Settings, get_settings
from src.models.bundle import DeliveryModelBundle

try:
    import mlflow
    from mlflow.tracking import MlflowClient

    HAS_MLFLOW = True
except Exception:
    HAS_MLFLOW = False


def load_active_bundle(settings: Settings | None = None) -> Tuple[DeliveryModelBundle, str]:
    """Load model bundle from MLflow Registry (alias/version) with clean local bundle fallback.

    Returns:
        (bundle, source_description)
    """
    cfg = settings or get_settings()

    if HAS_MLFLOW:
        try:
            mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
            client = MlflowClient(tracking_uri=cfg.mlflow_tracking_uri)
            if cfg.model_version_override:
                mv = client.get_model_version(cfg.registered_model_name, cfg.model_version_override)
                source_label = f"mlflow:{cfg.registered_model_name}/v{mv.version}"
            else:
                mv = client.get_model_version_by_alias(cfg.registered_model_name, cfg.model_alias)
                source_label = f"mlflow:{cfg.registered_model_name}@{cfg.model_alias}(v{mv.version})"

            local_dir = Path(
                mlflow.artifacts.download_artifacts(
                    run_id=mv.run_id,
                    artifact_path="bundle",
                    tracking_uri=cfg.mlflow_tracking_uri,
                )
            )
            bundle_files = sorted(local_dir.glob("*.joblib"))
            if bundle_files:
                bundle = DeliveryModelBundle.load(bundle_files[0])
                bundle.metadata["model_version"] = f"v{mv.version}"
                bundle.metadata["mlflow_run_id"] = mv.run_id
                return bundle, source_label
        except Exception:
            pass

    if cfg.local_bundle_path.exists():
        bundle = DeliveryModelBundle.load(cfg.local_bundle_path)
        return bundle, f"local:{cfg.local_bundle_path.name}"

    raise FileNotFoundError(
        f"No model found in MLflow ({cfg.mlflow_tracking_uri}) or local path ({cfg.local_bundle_path}). "
        "Run `python -m src.pipelines.training_flow` first."
    )
