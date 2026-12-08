"""Olist data validation, 1-row-per-order aggregation, feature construction, and temporal splits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.config import Settings, get_settings
from src.features import haversine_km, make_route, resolve_seller_state
from src.schemas import ALLOWED_FEATURE_COLUMNS

REQUIRED_TABLES: dict[str, set[str]] = {
    "olist_orders_dataset.csv": {
        "order_id",
        "customer_id",
        "order_status",
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    },
    "olist_order_items_dataset.csv": {
        "order_id",
        "order_item_id",
        "product_id",
        "seller_id",
        "price",
        "freight_value",
    },
    "olist_customers_dataset.csv": {
        "customer_id",
        "customer_zip_code_prefix",
        "customer_state",
    },
    "olist_sellers_dataset.csv": {
        "seller_id",
        "seller_zip_code_prefix",
        "seller_state",
    },
    "olist_products_dataset.csv": {
        "product_id",
        "product_weight_g",
    },
    "olist_geolocation_dataset.csv": {
        "geolocation_zip_code_prefix",
        "geolocation_lat",
        "geolocation_lng",
    },
}


class SchemaValidationError(ValueError):
    """Raised when an input table is missing required files or columns."""


def validate_raw_tables(raw_dir: Path) -> Dict[str, pd.DataFrame]:
    """Load and validate schemas of all required Olist CSV tables."""
    tables: dict[str, pd.DataFrame] = {}
    for filename, required_cols in REQUIRED_TABLES.items():
        path = raw_dir / filename
        if not path.exists():
            raise SchemaValidationError(f"Missing required table file: {path}")
        df = pd.read_csv(path, dtype={"customer_zip_code_prefix": str, "seller_zip_code_prefix": str, "geolocation_zip_code_prefix": str})
        missing_cols = sorted(required_cols - set(df.columns))
        if missing_cols:
            raise SchemaValidationError(
                f"Schema mismatch in {filename}: missing columns {missing_cols}"
            )
        tables[filename] = df
    return tables


def build_geo_lookup(geo_df: pd.DataFrame) -> Dict[str, Tuple[float, float]]:
    """Collapse multiple coordinates per zip prefix into one representative median coordinate."""
    geo = geo_df[["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"]].dropna().copy()
    geo["zip_prefix"] = geo["geolocation_zip_code_prefix"].astype(str).str.strip().str.zfill(5)
    rep = geo.groupby("zip_prefix", as_index=False).agg(
        lat=("geolocation_lat", "median"),
        lng=("geolocation_lng", "median"),
    )
    return {
        row.zip_prefix: (float(row.lat), float(row.lng))
        for row in rep.itertuples(index=False)
    }


def build_order_level_dataset(
    raw_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Tuple[float, float]], Dict[str, Any]]:
    """Join Olist tables cleanly to 1 row per order_id, separating order-time features and delivery outcomes.

    Returns:
        features_df: 1 row per order_id with order_id, purchase/estimated timestamps, and ALLOWED_FEATURE_COLUMNS.
        outcomes_df: 1 row per order_id with order_status, delivered_ts, eta_days, is_late, label_status.
        geo_lookup: representative zip_prefix -> (lat, lng).
        metadata: checksums, row counts, and label denominator breakdown.
    """
    tables = validate_raw_tables(raw_dir)
    orders = tables["olist_orders_dataset.csv"].copy()
    items = tables["olist_order_items_dataset.csv"].copy()
    customers = tables["olist_customers_dataset.csv"].copy()
    sellers = tables["olist_sellers_dataset.csv"].copy()
    products = tables["olist_products_dataset.csv"].copy()
    geolocation = tables["olist_geolocation_dataset.csv"].copy()

    if orders["order_id"].duplicated().any():
        raise SchemaValidationError("olist_orders_dataset.csv contains duplicate order_id rows.")

    geo_lookup = build_geo_lookup(geolocation)
    geo_df = pd.DataFrame(
        [(k, v[0], v[1]) for k, v in geo_lookup.items()],
        columns=["zip_prefix", "lat", "lng"],
    )

    # Normalize customer join (1 row per order)
    customers["customer_zip_code_prefix"] = (
        customers["customer_zip_code_prefix"].astype(str).str.strip().str.zfill(5)
    )
    customers["customer_state"] = customers["customer_state"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
    cust_geo = customers[["customer_id", "customer_zip_code_prefix", "customer_state"]].merge(
        geo_df.rename(columns={"zip_prefix": "customer_zip_code_prefix", "lat": "cust_lat", "lng": "cust_lng"}),
        on="customer_zip_code_prefix",
        how="left",
    )

    orders_base = orders.merge(cust_geo, on="customer_id", how="left")

    # Join items with sellers, products, and seller coordinates
    sellers["seller_zip_code_prefix"] = sellers["seller_zip_code_prefix"].astype(str).str.strip().str.zfill(5)
    sellers["seller_state"] = sellers["seller_state"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
    seller_geo = sellers[["seller_id", "seller_zip_code_prefix", "seller_state"]].merge(
        geo_df.rename(columns={"zip_prefix": "seller_zip_code_prefix", "lat": "seller_lat", "lng": "seller_lng"}),
        on="seller_zip_code_prefix",
        how="left",
    )

    items_enriched = (
        items.merge(seller_geo, on="seller_id", how="left")
        .merge(products[["product_id", "product_weight_g"]], on="product_id", how="left")
        .merge(orders_base[["order_id", "cust_lat", "cust_lng"]], on="order_id", how="left")
    )

    valid_coords = (
        items_enriched["cust_lat"].notna()
        & items_enriched["cust_lng"].notna()
        & items_enriched["seller_lat"].notna()
        & items_enriched["seller_lng"].notna()
    )
    items_enriched["item_distance_km"] = np.nan
    if valid_coords.any():
        items_enriched.loc[valid_coords, "item_distance_km"] = haversine_km(
            items_enriched.loc[valid_coords, "seller_lat"].to_numpy(),
            items_enriched.loc[valid_coords, "seller_lng"].to_numpy(),
            items_enriched.loc[valid_coords, "cust_lat"].to_numpy(),
            items_enriched.loc[valid_coords, "cust_lng"].to_numpy(),
        )
    items_enriched["item_missing_geo"] = (~valid_coords).astype(int)

    # Aggregate strictly to 1 row per order_id BEFORE joining back to orders
    item_agg = items_enriched.groupby("order_id", as_index=False).agg(
        n_items=("order_item_id", "count"),
        n_sellers=("seller_id", "nunique"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        total_weight_g=("product_weight_g", lambda s: float(s.sum()) if s.notna().any() else np.nan),
        seller_state=("seller_state", resolve_seller_state),
        max_distance_km=("item_distance_km", "max"),
        missing_geo_flag=("item_missing_geo", "max"),
    )

    merged = orders_base.merge(item_agg, on="order_id", how="left")
    if len(merged) != len(orders):
        raise RuntimeError(
            f"Row multiplication detected! orders={len(orders)}, merged={len(merged)}"
        )

    # Fill orders with zero matched items safely
    merged["customer_state"] = merged["customer_state"].fillna("UNKNOWN").astype(str)
    merged["seller_state"] = merged["seller_state"].fillna("UNKNOWN").astype(str)
    merged["n_items"] = merged["n_items"].fillna(0).astype(int)
    merged["n_sellers"] = merged["n_sellers"].fillna(0).astype(int)
    merged["total_price"] = merged["total_price"].fillna(0.0).astype(float)
    merged["total_freight"] = merged["total_freight"].fillna(0.0).astype(float)
    merged["missing_geo_flag"] = merged["missing_geo_flag"].fillna(1).astype(int)

    # Parse timestamps
    purchase_ts = pd.to_datetime(merged["order_purchase_timestamp"], errors="coerce")
    estimated_ts = pd.to_datetime(merged["order_estimated_delivery_date"], errors="coerce")
    delivered_ts = pd.to_datetime(merged["order_delivered_customer_date"], errors="coerce")

    merged["order_purchase_timestamp"] = purchase_ts
    merged["order_estimated_delivery_date"] = estimated_ts
    merged["order_delivered_customer_date"] = delivered_ts

    # Order-time features
    merged["purchase_dayofweek"] = purchase_ts.dt.day_of_week.fillna(0).astype(int)
    merged["purchase_month"] = purchase_ts.dt.month.fillna(1).astype(int)
    merged["promised_days"] = (estimated_ts.dt.normalize() - purchase_ts.dt.normalize()).dt.days.astype(float)
    merged["route"] = [
        make_route(s, c) for s, c in zip(merged["seller_state"], merged["customer_state"])
    ]
    merged["is_same_state"] = (
        (merged["seller_state"] == merged["customer_state"])
        & (~merged["seller_state"].isin(["MULTI", "UNKNOWN"]))
    ).astype(int)

    # Outcome & label status accounting (README Section 1)
    is_delivered = merged["order_status"] == "delivered"
    has_dates = purchase_ts.notna() & estimated_ts.notna() & delivered_ts.notna()
    valid_order_time = delivered_ts >= purchase_ts
    valid_label = is_delivered & has_dates & valid_order_time

    label_status = np.full(len(merged), "pending_or_other", dtype=object)
    label_status[merged["order_status"] == "canceled"] = "canceled"
    label_status[is_delivered & (~has_dates)] = "missing_label"
    label_status[is_delivered & has_dates & (~valid_order_time)] = "invalid_timestamp"
    label_status[valid_label] = "valid"

    eta_days = pd.Series(np.nan, index=merged.index, dtype=float)
    is_late = pd.Series(np.nan, index=merged.index, dtype=float)
    if valid_label.any():
        eta_days.loc[valid_label] = (
            delivered_ts.loc[valid_label].dt.normalize() - purchase_ts.loc[valid_label].dt.normalize()
        ).dt.days.astype(float)
        is_late.loc[valid_label] = (
            delivered_ts.loc[valid_label].dt.normalize() > estimated_ts.loc[valid_label].dt.normalize()
        ).astype(float)

    features_df = merged[
        [
            "order_id",
            "order_purchase_timestamp",
            "order_estimated_delivery_date",
            "customer_zip_code_prefix",
            *ALLOWED_FEATURE_COLUMNS,
        ]
    ].copy()

    outcomes_df = pd.DataFrame(
        {
            "order_id": merged["order_id"],
            "order_status": merged["order_status"],
            "order_purchase_timestamp": purchase_ts,
            "order_estimated_delivery_date": estimated_ts,
            "order_delivered_customer_date": delivered_ts,
            "label_status": label_status,
            "eta_days": eta_days,
            "is_late": is_late,
        }
    )

    # Compute source checksums for lineage
    checksums = {}
    for fname in REQUIRED_TABLES:
        h = hashlib.sha256((raw_dir / fname).read_bytes()).hexdigest()[:16]
        checksums[fname] = h

    status_counts = pd.Series(label_status).value_counts().to_dict()
    metadata = {
        "source_dir": str(raw_dir),
        "total_unique_orders": int(len(merged)),
        "label_status_counts": {k: int(v) for k, v in status_counts.items()},
        "file_checksums_sha256_prefix": checksums,
    }
    return features_df, outcomes_df, geo_lookup, metadata


def split_temporal_datasets(
    features_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    settings: Settings | None = None,
) -> Dict[str, pd.DataFrame]:
    """Create temporal splits (train, val, test, replay) strictly respecting label cutoffs."""
    cfg = settings or get_settings()
    full = features_df.merge(
        outcomes_df[
            [
                "order_id",
                "order_status",
                "order_delivered_customer_date",
                "label_status",
                "eta_days",
                "is_late",
            ]
        ],
        on="order_id",
        how="inner",
    )

    def _window(start: str, end: str, label_cutoff: str | None) -> pd.DataFrame:
        mask = (full["order_purchase_timestamp"] >= pd.Timestamp(start)) & (
            full["order_purchase_timestamp"] < pd.Timestamp(end)
        )
        sub = full.loc[mask].copy()
        if label_cutoff is not None:
            sub = sub[
                (sub["label_status"] == "valid")
                & (sub["order_delivered_customer_date"] < pd.Timestamp(label_cutoff))
            ].copy()
        return sub

    return {
        "train": _window(cfg.train_start, cfg.train_end, cfg.train_label_cutoff),
        "val": _window(cfg.val_start, cfg.val_end, cfg.val_label_cutoff),
        "val_all": _window(cfg.val_start, cfg.val_end, None),
        "test": _window(cfg.test_start, cfg.test_end, cfg.test_label_cutoff),
        "replay": _window(cfg.replay_start, cfg.replay_end, None),
    }


def save_prepared_artifacts(
    output_dir: Path,
    features_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    geo_lookup: Dict[str, Tuple[float, float]],
    metadata: Dict[str, Any],
) -> None:
    """Persist separated order-time features, outcomes, geo lookup, and metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    features_df.to_parquet(output_dir / "order_features.parquet", index=False)
    outcomes_df.to_parquet(output_dir / "order_outcomes.parquet", index=False)
    (output_dir / "geo_lookup.json").write_text(json.dumps(geo_lookup, indent=2), encoding="utf-8")
    (output_dir / "data_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
