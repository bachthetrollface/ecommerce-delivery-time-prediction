"""End-to-end acceptance rehearsal (README final scenario):
1. Verify MLflow champion v1 lineage via /v1/predict
2. Replay real July 2018 Olist orders (partial clock -> full clock -> idempotency check)
3. Generate Drift HTML report & weekly metrics
4. Register candidate v2, promote to v2, then rollback to v1 and confirm API serves v1
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from src.config import get_settings
from src.monitoring.drift import run_drift_and_performance_check
from src.monitoring.replay import replay_orders
from src.pipelines.training_flow import training_flow
from src.serving.app import create_app
from src.serving.release_manager import promote_model_version, rollback_to_previous


def main() -> None:
    cfg = get_settings()
    cfg.ensure_dirs()

    # Ensure we have at least v1 and v2 registered in MLflow for rollback rehearsal
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=cfg.mlflow_tracking_uri)
    versions = client.search_model_versions(f"name='{cfg.registered_model_name}'")
    if len(versions) < 2:
        print("Registering candidate v2 for promote/rollback rehearsal...")
        training_flow(force=True, promote_to_champion=False, log_to_mlflow=True)

    # Clear old SQLite DB so rehearsal metrics are clean
    if cfg.sqlite_db_path.exists():
        cfg.sqlite_db_path.unlink()

    app = create_app(settings=cfg)
    with TestClient(app) as http:
        health = http.get("/health").json()
        print("1. Health check:", json.dumps(health))

        # Hand-calculable sample order
        sample_order = {
            "order_id": "sample_order_0001",
            "order_purchase_timestamp": "2018-02-10T22:00:00",
            "order_estimated_delivery_date": "2018-02-20T00:00:00",
            "customer_state": "RJ",
            "customer_zip_code_prefix": "20040",
            "items": [
                {
                    "seller_id": "seller_sp_01",
                    "seller_state": "SP",
                    "seller_zip_code_prefix": "01310",
                    "price": 120.0,
                    "freight_value": 25.5,
                    "product_weight_g": 800.0,
                }
            ],
        }
        pred_resp = http.post("/v1/predict", json=sample_order).json()
        trace = http.get("/v1/predictions/sample_order_0001").json()
        print("2. Sample prediction:", json.dumps(pred_resp))
        print(
            "   Lineage:",
            json.dumps(
                {
                    "model_version": trace["prediction"]["model_version"],
                    "mlflow_run_id": trace["prediction"]["mlflow_run_id"],
                    "dvc_version": trace["prediction"]["dvc_version"],
                    "git_commit": trace["prediction"]["git_commit"],
                }
            ),
        )

        # Replay real July 2018 Olist orders (300 orders for fast demo)
        r_partial = replay_orders(
            cfg.data_raw_dir, api_base_url="", as_of="2018-07-15", max_orders=300, http_client=http
        )
        print("3a. Replay July (as_of=2018-07-15, partial labels):", json.dumps(r_partial))

        r_full = replay_orders(
            cfg.data_raw_dir, api_base_url="", as_of="2018-09-01", max_orders=300, http_client=http
        )
        print("3b. Replay July (as_of=2018-09-01, full labels):", json.dumps(r_full))

        r_dup = replay_orders(
            cfg.data_raw_dir, api_base_url="", as_of="2018-09-01", max_orders=300, http_client=http
        )
        print("3c. Replay July again (idempotency check, inserted_new must be 0):", json.dumps(r_dup))
        assert r_dup["actual_events_inserted_new"] == 0

        # Drift & weekly metrics report
        drift = run_drift_and_performance_check(settings=cfg, min_window_samples=30)
        print(
            "4. Drift report generated:",
            json.dumps(
                {
                    "html_report": drift["html_report"],
                    "dataset_drift": drift["drift"]["dataset_drift"],
                    "share_of_drifted_columns": drift["drift"]["share_of_drifted_columns"],
                    "retrain_recommended": drift["retrain_recommended"],
                    "reason": drift["reason"],
                }
            ),
        )

        # Promote v2 -> verify API returns v2 -> Rollback to v1 -> verify API returns v1
        prom = promote_model_version(
            version="2",
            reason="Rehearsal promotion of candidate v2",
            image_tag="local-rehearsal",
            settings=cfg,
        )
        reload_v2 = http.post("/v1/reload").json()
        pred_v2 = http.post("/v1/predict", json={**sample_order, "order_id": "rehearsal_v2"}).json()
        print("5a. Promoted to v2:", json.dumps({"promote": prom["model_version"], "api": reload_v2["model_version"], "pred": pred_v2["model_version"]}))
        assert pred_v2["model_version"] == "v2"

        rb = rollback_to_previous(reason="Rehearsal rollback to previous champion v1", settings=cfg)
        reload_v1 = http.post("/v1/reload").json()
        pred_v1 = http.post("/v1/predict", json={**sample_order, "order_id": "rehearsal_v1"}).json()
        print("5b. Rolled back to v1:", json.dumps({"rollback": rb["model_version"], "api": reload_v1["model_version"], "pred": pred_v1["model_version"]}))
        assert pred_v1["model_version"] == "v1"

    print("ALL ACCEPTANCE REHEARSAL CHECKS PASSED!")


if __name__ == "__main__":
    main()
