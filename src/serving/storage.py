"""SQLite persistence for predictions, lineage metadata, and idempotent actual delivery events."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class PredictionStore:
    """Thread-safe lightweight SQLite store for predictions and delayed actual outcomes."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL,
                    predicted_at TEXT NOT NULL,
                    order_purchase_timestamp TEXT NOT NULL,
                    order_estimated_delivery_date TEXT NOT NULL,
                    customer_state TEXT NOT NULL,
                    seller_state TEXT NOT NULL,
                    route TEXT NOT NULL,
                    promised_days REAL,
                    max_distance_km REAL,
                    missing_geo_flag INTEGER NOT NULL,
                    eta_days REAL NOT NULL,
                    estimated_delivery_date TEXT NOT NULL,
                    late_probability REAL NOT NULL,
                    late_alert INTEGER NOT NULL,
                    model_version TEXT NOT NULL,
                    mlflow_run_id TEXT,
                    dvc_version TEXT,
                    git_commit TEXT,
                    latency_ms REAL NOT NULL,
                    features_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_predictions_order_id ON predictions(order_id);

                CREATE TABLE IF NOT EXISTS actual_deliveries (
                    order_id TEXT PRIMARY KEY,
                    order_status TEXT NOT NULL,
                    order_delivered_customer_date TEXT,
                    received_at TEXT NOT NULL,
                    eta_actual_days INTEGER,
                    is_late_actual INTEGER
                );
                """
            )

    def record_prediction(self, record: Dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO predictions (
                    prediction_id, order_id, predicted_at,
                    order_purchase_timestamp, order_estimated_delivery_date,
                    customer_state, seller_state, route,
                    promised_days, max_distance_km, missing_geo_flag,
                    eta_days, estimated_delivery_date, late_probability, late_alert,
                    model_version, mlflow_run_id, dvc_version, git_commit,
                    latency_ms, features_json
                ) VALUES (
                    :prediction_id, :order_id, :predicted_at,
                    :order_purchase_timestamp, :order_estimated_delivery_date,
                    :customer_state, :seller_state, :route,
                    :promised_days, :max_distance_km, :missing_geo_flag,
                    :eta_days, :estimated_delivery_date, :late_probability, :late_alert,
                    :model_version, :mlflow_run_id, :dvc_version, :git_commit,
                    :latency_ms, :features_json
                )
                """,
                record,
            )

    def get_latest_prediction_for_order(self, order_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM predictions
                WHERE order_id = ?
                ORDER BY predicted_at DESC
                LIMIT 1
                """,
                (order_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def get_actual_for_order(self, order_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM actual_deliveries WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def record_actual_delivery(
        self,
        order_id: str,
        order_status: str,
        delivered_ts: Optional[datetime],
    ) -> Tuple[bool, Optional[int], Optional[bool], Optional[float]]:
        """Idempotently store an actual delivery event keyed by order_id.

        Re-sending the same order_id does NOT create duplicate scored records.
        """
        existing = self.get_actual_for_order(order_id)
        pred = self.get_latest_prediction_for_order(order_id)

        eta_actual: Optional[int] = None
        is_late_actual: Optional[bool] = None
        abs_error: Optional[float] = None

        if existing is not None:
            eta_actual = existing["eta_actual_days"]
            is_late_actual = bool(existing["is_late_actual"]) if existing["is_late_actual"] is not None else None
            if pred is not None and eta_actual is not None:
                abs_error = abs(float(eta_actual) - float(pred["eta_days"]))
            return False, eta_actual, is_late_actual, abs_error

        if order_status == "delivered" and delivered_ts is not None and pred is not None:
            purchase_dt = datetime.fromisoformat(pred["order_purchase_timestamp"])
            estimated_dt = datetime.fromisoformat(pred["order_estimated_delivery_date"])
            if delivered_ts.replace(tzinfo=None) >= purchase_dt.replace(tzinfo=None):
                eta_actual = (delivered_ts.date() - purchase_dt.date()).days
                is_late_actual = delivered_ts.date() > estimated_dt.date()
                abs_error = abs(float(eta_actual) - float(pred["eta_days"]))

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO actual_deliveries (
                    order_id, order_status, order_delivered_customer_date,
                    received_at, eta_actual_days, is_late_actual
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    order_id,
                    order_status,
                    delivered_ts.isoformat() if delivered_ts is not None else None,
                    now_iso,
                    eta_actual,
                    int(is_late_actual) if is_late_actual is not None else None,
                ),
            )
        return True, eta_actual, is_late_actual, abs_error

    def load_joined_dataframe(self) -> pd.DataFrame:
        """Join latest predictions per order with actual delivery events."""
        with self._connect() as conn:
            df = pd.read_sql_query(
                """
                SELECT
                    p.*,
                    a.order_status AS actual_status,
                    a.order_delivered_customer_date AS actual_delivered_at,
                    a.eta_actual_days,
                    a.is_late_actual
                FROM predictions p
                LEFT JOIN actual_deliveries a ON p.order_id = a.order_id
                ORDER BY p.order_purchase_timestamp ASC
                """,
                conn,
            )
        return df

    def compute_weekly_metrics(self) -> List[Dict[str, Any]]:
        """Group by purchase week and model_version, reporting label coverage before MAE/precision/recall."""
        df = self.load_joined_dataframe()
        if df.empty:
            return []

        df["purchase_dt"] = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce")
        df["purchase_week"] = df["purchase_dt"].dt.to_period("W").astype(str)

        rows: List[Dict[str, Any]] = []
        for (week, version), grp in df.groupby(["purchase_week", "model_version"], sort=True):
            total_pred = int(len(grp))
            labeled = grp[grp["eta_actual_days"].notna()]
            labeled_count = int(len(labeled))
            canceled_count = int((grp["actual_status"] == "canceled").sum())
            pending_count = int(grp["actual_status"].isna().sum() + (grp["actual_status"].isin(["shipped", "processing", "invoiced"])).sum())

            mae: Optional[float] = None
            precision: Optional[float] = None
            recall: Optional[float] = None
            if labeled_count > 0:
                mae = float(np.mean(np.abs(labeled["eta_actual_days"] - labeled["eta_days"])))
                y_true = labeled["is_late_actual"].astype(int).to_numpy()
                y_pred = labeled["late_alert"].astype(int).to_numpy()
                tp = int(np.sum((y_pred == 1) & (y_true == 1)))
                fp = int(np.sum((y_pred == 1) & (y_true == 0)))
                fn = int(np.sum((y_pred == 0) & (y_true == 1)))
                precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
                recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

            rows.append(
                {
                    "purchase_week": week,
                    "model_version": version,
                    "total_predicted": total_pred,
                    "labeled_count": labeled_count,
                    "label_coverage": round(labeled_count / total_pred, 4) if total_pred else 0.0,
                    "canceled_count": canceled_count,
                    "pending_count": pending_count,
                    "alert_rate": round(float(grp["late_alert"].mean()), 4),
                    "missing_geo_rate": round(float(grp["missing_geo_flag"].mean()), 4),
                    "p95_latency_ms": round(float(np.quantile(grp["latency_ms"], 0.95)), 2),
                    "mae": round(mae, 3) if mae is not None else None,
                    "precision": round(precision, 4) if precision is not None else None,
                    "recall": round(recall, 4) if recall is not None else None,
                }
            )
        return rows
