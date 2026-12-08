"""Champion promotion and rollback manager using MLflow Model Registry aliases (README Sections 5 & 6)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from src.config import Settings, get_settings

try:
    from mlflow.tracking import MlflowClient

    HAS_MLFLOW = True
except Exception:
    HAS_MLFLOW = False


def _load_history(history_path: Path) -> List[Dict[str, Any]]:
    if history_path.exists():
        return json.loads(history_path.read_text(encoding="utf-8"))
    return []


def _save_history(history_path: Path, history: List[Dict[str, Any]]) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")


def promote_model_version(
    version: str,
    reason: str,
    image_tag: str = "local",
    api_base_url: Optional[str] = None,
    settings: Settings | None = None,
) -> Dict[str, Any]:
    """Point MLflow 'champion' alias to target version, record release pair, and reload API."""
    cfg = settings or get_settings()
    if not HAS_MLFLOW:
        raise RuntimeError("MLflow is required for alias promotion.")

    client = MlflowClient(tracking_uri=cfg.mlflow_tracking_uri)
    mv = client.get_model_version(cfg.registered_model_name, str(version))
    client.set_registered_model_alias(cfg.registered_model_name, "champion", str(version))

    entry = {
        "action": "promote",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": str(mv.version),
        "mlflow_run_id": mv.run_id,
        "image_tag": image_tag,
        "reason": reason,
    }
    history_path = cfg.artifacts_dir / "release_history.json"
    history = _load_history(history_path)
    history.append(entry)
    _save_history(history_path, history)

    if api_base_url:
        resp = requests.post(f"{api_base_url}/v1/reload", timeout=10)
        resp.raise_for_status()
        entry["api_reload"] = resp.json()

    return entry


def rollback_to_previous(
    reason: str = "Rollback to previous champion release",
    api_base_url: Optional[str] = None,
    settings: Settings | None = None,
) -> Dict[str, Any]:
    """Restore the previous distinct champion version in MLflow Registry and reload API."""
    cfg = settings or get_settings()
    if not HAS_MLFLOW:
        raise RuntimeError("MLflow is required for rollback.")

    history_path = cfg.artifacts_dir / "release_history.json"
    history = _load_history(history_path)

    client = MlflowClient(tracking_uri=cfg.mlflow_tracking_uri)
    current_champ = client.get_model_version_by_alias(cfg.registered_model_name, "champion")
    current_ver = str(current_champ.version)

    previous_ver: Optional[str] = None
    previous_image = "local"
    for item in reversed(history):
        if str(item.get("model_version")) != current_ver:
            previous_ver = str(item["model_version"])
            previous_image = str(item.get("image_tag", "local"))
            break

    if previous_ver is None:
        # Fallback: look up all registered versions and pick the highest version != current_ver
        versions = client.search_model_versions(f"name='{cfg.registered_model_name}'")
        others = sorted(
            [int(v.version) for v in versions if str(v.version) != current_ver],
            reverse=True,
        )
        if not others:
            raise ValueError(f"No previous model version available to rollback from v{current_ver}.")
        previous_ver = str(others[0])

    client.set_registered_model_alias(cfg.registered_model_name, "champion", previous_ver)
    mv = client.get_model_version(cfg.registered_model_name, previous_ver)

    entry = {
        "action": "rollback",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "from_version": current_ver,
        "model_version": previous_ver,
        "mlflow_run_id": mv.run_id,
        "image_tag": previous_image,
        "reason": reason,
    }
    history.append(entry)
    _save_history(history_path, history)

    if api_base_url:
        resp = requests.post(f"{api_base_url}/v1/reload", timeout=10)
        resp.raise_for_status()
        entry["api_reload"] = resp.json()

    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description="Promote or rollback champion model version.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prom = sub.add_parser("promote")
    p_prom.add_argument("--version", required=True)
    p_prom.add_argument("--reason", required=True)
    p_prom.add_argument("--image-tag", default="local")
    p_prom.add_argument("--api-url", default=None)

    p_rb = sub.add_parser("rollback")
    p_rb.add_argument("--reason", default="Rollback rehearsal")
    p_rb.add_argument("--api-url", default=None)

    args = parser.parse_args()
    if args.cmd == "promote":
        res = promote_model_version(
            version=args.version,
            reason=args.reason,
            image_tag=args.image_tag,
            api_base_url=args.api_url,
        )
    else:
        res = rollback_to_previous(reason=args.reason, api_base_url=args.api_url)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
