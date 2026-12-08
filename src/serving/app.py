"""FastAPI service exposing /v1/predict, /v1/actuals, /v1/predictions/{order_id}, /v1/metrics/weekly, /health."""

from __future__ import annotations

import json
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, status

from src.config import Settings, get_settings
from src.features import build_feature_row_from_request, round_eta_to_date
from src.models.bundle import DeliveryModelBundle
from src.schemas import (
    ActualDeliveryEvent,
    ActualDeliveryResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)
from src.serving.model_loader import load_active_bundle
from src.serving.storage import PredictionStore


class AppState:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = PredictionStore(settings.sqlite_db_path)
        self.bundle: Optional[DeliveryModelBundle] = None
        self.model_source: Optional[str] = None

    def reload_model(self) -> None:
        self.bundle, self.model_source = load_active_bundle(self.settings)


def create_app(
    settings: Settings | None = None,
    preload_bundle: DeliveryModelBundle | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    cfg.ensure_dirs()
    state = AppState(cfg)
    if preload_bundle is not None:
        state.bundle = preload_bundle
        state.model_source = "preloaded"

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state.bundle is None:
            try:
                state.reload_model()
            except FileNotFoundError:
                # Service stays unhealthy (503 on /health) until a model is loaded
                state.bundle = None
        yield

    app = FastAPI(
        title="Olist E-Commerce Delivery Time & Late Alert API",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.delivery_state = state

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        if state.bundle is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model is not loaded yet.",
            )
        return HealthResponse(
            status="ready",
            model_loaded=True,
            model_version=str(state.bundle.metadata.get("model_version", "unknown")),
            model_source=state.model_source,
        )

    @app.post("/v1/reload", response_model=HealthResponse)
    def reload_model(model_version: Optional[str] = None) -> HealthResponse:
        state.settings.model_version_override = model_version
        try:
            state.reload_model()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to reload model: {exc}") from exc
        return HealthResponse(
            status="reloaded",
            model_loaded=True,
            model_version=str(state.bundle.metadata.get("model_version", "unknown")),
            model_source=state.model_source,
        )

    @app.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        if state.bundle is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded. Train or register a model before calling /v1/predict.",
            )

        t0 = time.perf_counter()
        feat_df = build_feature_row_from_request(req, geo_lookup=state.bundle.geo_lookup)
        preds = state.bundle.predict_df(feat_df)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        eta_days = round(float(preds["eta_days"].iloc[0]), 2)
        late_prob = round(float(preds["late_probability"].iloc[0]), 4)
        late_alert = bool(preds["late_alert"].iloc[0])
        est_date = round_eta_to_date(req.order_purchase_timestamp.date(), eta_days)
        prediction_id = f"pred_{uuid.uuid4().hex[:12]}"
        model_version = str(state.bundle.metadata.get("model_version", "unknown"))

        row0 = feat_df.iloc[0].to_dict()
        clean_row0 = {k: (None if pd.isna(v) else v) for k, v in row0.items()}

        state.store.record_prediction(
            {
                "prediction_id": prediction_id,
                "order_id": req.order_id,
                "predicted_at": datetime.now(timezone.utc).isoformat(),
                "order_purchase_timestamp": req.order_purchase_timestamp.isoformat(),
                "order_estimated_delivery_date": req.order_estimated_delivery_date.isoformat(),
                "customer_state": str(clean_row0["customer_state"]),
                "seller_state": str(clean_row0["seller_state"]),
                "route": str(clean_row0["route"]),
                "promised_days": clean_row0["promised_days"],
                "max_distance_km": clean_row0["max_distance_km"],
                "missing_geo_flag": int(clean_row0["missing_geo_flag"]),
                "eta_days": eta_days,
                "estimated_delivery_date": est_date.isoformat(),
                "late_probability": late_prob,
                "late_alert": int(late_alert),
                "model_version": model_version,
                "mlflow_run_id": state.bundle.metadata.get("mlflow_run_id"),
                "dvc_version": state.bundle.metadata.get("dvc_version"),
                "git_commit": state.bundle.metadata.get("git_commit"),
                "latency_ms": round(latency_ms, 3),
                "features_json": json.dumps(clean_row0),
            }
        )

        return PredictResponse(
            prediction_id=prediction_id,
            order_id=req.order_id,
            eta_days=eta_days,
            estimated_delivery_date=est_date,
            late_probability=late_prob,
            late_alert=late_alert,
            model_version=model_version,
        )

    @app.post("/v1/actuals", response_model=ActualDeliveryResponse)
    def ingest_actual(event: ActualDeliveryEvent) -> ActualDeliveryResponse:
        inserted_new, eta_actual, is_late_actual, abs_error = state.store.record_actual_delivery(
            order_id=event.order_id,
            order_status=event.order_status,
            delivered_ts=event.order_delivered_customer_date,
        )
        return ActualDeliveryResponse(
            order_id=event.order_id,
            status=event.order_status,
            inserted_new=inserted_new,
            eta_actual_days=eta_actual,
            is_late_actual=is_late_actual,
            abs_error_days=round(abs_error, 2) if abs_error is not None else None,
        )

    @app.get("/v1/predictions/{order_id}")
    def get_prediction_lineage(order_id: str) -> Dict[str, Any]:
        pred = state.store.get_latest_prediction_for_order(order_id)
        if pred is None:
            raise HTTPException(status_code=404, detail=f"No prediction found for order_id={order_id}")
        actual = state.store.get_actual_for_order(order_id)
        return {"prediction": pred, "actual": actual}

    @app.get("/v1/metrics/weekly")
    def weekly_metrics() -> Dict[str, Any]:
        return {"weekly_metrics": state.store.compute_weekly_metrics()}

    return app


app = create_app()
