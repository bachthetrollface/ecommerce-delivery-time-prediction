"""Prefect training pipeline: validate schema -> prepare -> split -> train -> register candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict

from src.config import Settings, get_settings
from src.data.olist_prep import (
    SchemaValidationError,
    build_order_level_dataset,
    save_prepared_artifacts,
    split_temporal_datasets,
)
from src.data.sample_generator import generate_synthetic_olist
from src.models.train import get_dvc_version, get_git_commit, train_and_select_models

try:
    from prefect import flow, get_run_logger, task

    HAS_PREFECT = True
except Exception:
    HAS_PREFECT = False

    def task(*args, **kwargs):
        def decorator(fn):
            return fn
        return decorator

    def flow(*args, **kwargs):
        def decorator(fn):
            return fn
        return decorator

    def get_run_logger():
        import logging
        return logging.getLogger("training_flow")


def _compute_run_fingerprint(
    data_dir: Path,
    dvc_version: str,
    git_commit: str,
    train_cutoff: str,
    val_cutoff: str,
) -> str:
    payload = f"{data_dir.resolve()}|{dvc_version}|{git_commit}|{train_cutoff}|{val_cutoff}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@task(
    name="prepare-olist-data",
    retries=2,
    retry_delay_seconds=3,
    retry_condition_fn=lambda task, state, exc: not isinstance(exc, SchemaValidationError),
)
def prepare_data_task(raw_dir: Path, processed_dir: Path) -> Dict[str, Any]:
    """Validate schema (fails fast without retry on SchemaValidationError) and build order-level tables."""
    features_df, outcomes_df, geo_lookup, metadata = build_order_level_dataset(raw_dir)
    save_prepared_artifacts(processed_dir, features_df, outcomes_df, geo_lookup, metadata)
    return {
        "features_df": features_df,
        "outcomes_df": outcomes_df,
        "geo_lookup": geo_lookup,
        "metadata": metadata,
    }


@task(name="split-temporal-data")
def split_data_task(
    prepared: Dict[str, Any],
    settings: Settings,
) -> Dict[str, Any]:
    return split_temporal_datasets(prepared["features_df"], prepared["outcomes_df"], settings=settings)


@task(name="train-and-register-candidate")
def train_and_register_task(
    splits: Dict[str, Any],
    geo_lookup: Dict[str, Any],
    data_metadata: Dict[str, Any],
    settings: Settings,
    promote_to_champion: bool = False,
    log_to_mlflow: bool = True,
) -> Dict[str, Any]:
    _, summary = train_and_select_models(
        splits=splits,
        geo_lookup=geo_lookup,
        data_metadata=data_metadata,
        settings=settings,
        promote_to_champion=promote_to_champion,
        log_to_mlflow=log_to_mlflow,
    )
    return summary


@flow(name="olist-delivery-training-flow")
def training_flow(
    data_dir: str | None = None,
    use_sample_if_missing: bool = True,
    train_label_cutoff: str | None = None,
    val_label_cutoff: str | None = None,
    promote_to_champion: bool = False,
    force: bool = False,
    log_to_mlflow: bool = True,
) -> Dict[str, Any]:
    """End-to-end training flow with schema validation and idempotent release protection."""
    cfg = get_settings()
    cfg.ensure_dirs()

    if train_label_cutoff:
        cfg.train_label_cutoff = train_label_cutoff
    if val_label_cutoff:
        cfg.val_label_cutoff = val_label_cutoff

    if data_dir is not None:
        raw_dir = Path(data_dir)
    elif (cfg.data_raw_dir / "olist_orders_dataset.csv").exists():
        raw_dir = cfg.data_raw_dir
    elif use_sample_if_missing:
        if not (cfg.data_sample_dir / "olist_orders_dataset.csv").exists():
            generate_synthetic_olist(cfg.data_sample_dir)
        raw_dir = cfg.data_sample_dir
    else:
        raw_dir = cfg.data_raw_dir

    git_commit = get_git_commit()
    dvc_version = get_dvc_version(raw_dir)
    fingerprint = _compute_run_fingerprint(
        raw_dir, dvc_version, git_commit, cfg.train_label_cutoff, cfg.val_label_cutoff
    )

    state_file = cfg.artifacts_dir / "last_run_fingerprint.json"
    if not force and state_file.exists():
        prev = json.loads(state_file.read_text(encoding="utf-8"))
        if prev.get("fingerprint") == fingerprint and cfg.local_bundle_path.exists():
            return {
                "skipped": True,
                "reason": "Identical input fingerprint already registered (idempotent guard).",
                "fingerprint": fingerprint,
                "previous_summary": prev.get("summary", {}),
            }

    prepared = prepare_data_task(raw_dir, cfg.data_processed_dir)
    splits = split_data_task(prepared, cfg)
    summary = train_and_register_task(
        splits=splits,
        geo_lookup=prepared["geo_lookup"],
        data_metadata=prepared["metadata"],
        settings=cfg,
        promote_to_champion=promote_to_champion,
        log_to_mlflow=log_to_mlflow,
    )
    summary["skipped"] = False
    summary["fingerprint"] = fingerprint

    state_file.write_text(
        json.dumps({"fingerprint": fingerprint, "summary": summary}, indent=2, default=str),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Olist delivery time Prefect training flow.")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing Olist CSVs.")
    parser.add_argument("--train-cutoff", type=str, default=None, help="Train label cutoff YYYY-MM-DD.")
    parser.add_argument("--val-cutoff", type=str, default=None, help="Val label cutoff YYYY-MM-DD.")
    parser.add_argument("--promote", action="store_true", help="Also set alias champion on registered model.")
    parser.add_argument("--force", action="store_true", help="Ignore idempotency guard and re-run.")
    parser.add_argument("--no-mlflow", action="store_true", help="Skip MLflow logging.")
    args = parser.parse_args()

    result = training_flow(
        data_dir=args.data_dir,
        train_label_cutoff=args.train_cutoff,
        val_label_cutoff=args.val_cutoff,
        promote_to_champion=args.promote,
        force=args.force,
        log_to_mlflow=not args.no_mlflow,
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
