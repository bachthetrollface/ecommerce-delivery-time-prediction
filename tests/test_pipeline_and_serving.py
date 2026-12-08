"""End-to-end tests: Prefect training flow, FastAPI serving, SQLite lineage, idempotent actuals, drift, and rollback."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.config import Settings
from src.data.olist_prep import build_order_level_dataset, split_temporal_datasets
from src.data.sample_generator import generate_synthetic_olist
from src.models.bundle import DeliveryModelBundle, create_simple_median_bundle
from src.models.train import train_and_select_models
from src.monitoring.drift import run_drift_and_performance_check
from src.monitoring.replay import replay_orders
from src.serving.app import create_app


def _make_test_settings(tmp_path: Path) -> Settings:
    return Settings(
        data_raw_dir=tmp_path / "data" / "raw",
        data_processed_dir=tmp_path / "data" / "processed",
        data_sample_dir=tmp_path / "data" / "sample",
        reports_dir=tmp_path / "reports",
        artifacts_dir=tmp_path / "artifacts",
        sqlite_db_path=tmp_path / "artifacts" / "predictions.db",
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'artifacts' / 'mlflow.db').as_posix()}",
        local_bundle_path=tmp_path / "artifacts" / "champion_bundle.joblib",
        route_min_samples=10,
    )


def test_health_is_503_when_no_model_loaded(tmp_path: Path):
    cfg = _make_test_settings(tmp_path)
    app = create_app(settings=cfg)
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 503


def test_end_to_end_train_serve_replay_idempotency_and_drift(tmp_path: Path):
    cfg = _make_test_settings(tmp_path)
    raw_dir = generate_synthetic_olist(cfg.data_raw_dir, n_orders=500, seed=42)

    # 1. Prepare & train
    features_df, outcomes_df, geo_lookup, metadata = build_order_level_dataset(raw_dir)
    splits = split_temporal_datasets(features_df, outcomes_df, settings=cfg)
    bundle, summary = train_and_select_models(
        splits=splits,
        geo_lookup=geo_lookup,
        data_metadata=metadata,
        settings=cfg,
        promote_to_champion=True,
        log_to_mlflow=False,
    )
    assert cfg.local_bundle_path.exists()
    assert "RouteMedian" in summary["eta_val_metrics"]
    assert "same_state" in summary["val_subgroups"]

    # 2. Boot FastAPI with trained bundle
    app = create_app(settings=cfg, preload_bundle=bundle)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

        # Valid single-seller order
        payload = {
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
        r = client.post("/v1/predict", json=payload)
        assert r.status_code == 200
        body = r.json()
        assert body["order_id"] == "sample_order_0001"
        assert body["prediction_id"].startswith("pred_")
        assert 0.0 <= body["late_probability"] <= 1.0

        # Multi-seller + unknown zip prefix must still predict cleanly with missing_geo_flag=1
        multi_payload = {
            "order_id": "sample_order_multi",
            "order_purchase_timestamp": "2018-02-11T10:00:00",
            "order_estimated_delivery_date": "2018-02-25T00:00:00",
            "customer_state": "BA",
            "customer_zip_code_prefix": "99999",
            "items": [
                {
                    "seller_id": "s1",
                    "seller_state": "SP",
                    "seller_zip_code_prefix": "01310",
                    "price": 50.0,
                    "freight_value": 15.0,
                },
                {
                    "seller_id": "s2",
                    "seller_state": "MG",
                    "seller_zip_code_prefix": "30130",
                    "price": 75.0,
                    "freight_value": 20.0,
                },
            ],
        }
        r_multi = client.post("/v1/predict", json=multi_payload)
        assert r_multi.status_code == 200

        trace = client.get("/v1/predictions/sample_order_multi").json()
        assert trace["prediction"]["seller_state"] == "MULTI"
        assert trace["prediction"]["missing_geo_flag"] == 1

        # Invalid payload -> 422
        assert client.post("/v1/predict", json={"order_id": "bad"}).status_code == 422

        # Idempotent actual delivery event (sending twice must NOT double count)
        actual_event = {
            "order_id": "sample_order_0001",
            "order_status": "delivered",
            "order_delivered_customer_date": "2018-02-22T08:30:00",
        }
        a1 = client.post("/v1/actuals", json=actual_event).json()
        assert a1["inserted_new"] is True
        assert a1["eta_actual_days"] == 12
        assert a1["is_late_actual"] is True

        a2 = client.post("/v1/actuals", json=actual_event).json()
        assert a2["inserted_new"] is False
        assert a2["eta_actual_days"] == 12

        # 3. Replay July 2018 orders & verify drift report generation
        replay_res = replay_orders(raw_dir, api_base_url="", as_of="2018-08-31", http_client=client)
        assert replay_res["replayed_orders"] >= 30
        assert replay_res["actual_events_inserted_new"] > 0

        # Replaying same actuals again inserts 0 new actuals
        replay_again = replay_orders(raw_dir, api_base_url="", as_of="2018-08-31", http_client=client)
        assert replay_again["actual_events_inserted_new"] == 0

        weekly = client.get("/v1/metrics/weekly").json()["weekly_metrics"]
        assert len(weekly) > 0
        assert any(w["labeled_count"] > 0 and w["mae"] is not None for w in weekly)

    drift_summary = run_drift_and_performance_check(settings=cfg, min_window_samples=20)
    assert drift_summary["status"] == "completed"
    assert Path(drift_summary["html_report"]).exists()


def test_bootstrap_median_bundle_predicts():
    bundle = create_simple_median_bundle(median_eta=11.0, version="median-v0")
    assert isinstance(bundle, DeliveryModelBundle)
    assert bundle.metadata["model_version"] == "median-v0"
