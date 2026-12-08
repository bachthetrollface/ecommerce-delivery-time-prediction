"""Tests for label rules, 1-row-per-order aggregation, schema errors, and train/serve parity."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.olist_prep import SchemaValidationError, build_order_level_dataset
from src.data.sample_generator import generate_synthetic_olist
from src.features import (
    build_feature_row_from_request,
    compute_calendar_eta_days,
    compute_is_late,
    resolve_seller_state,
)
from src.schemas import ALLOWED_FEATURE_COLUMNS, OrderItemInput, PredictRequest


def test_hand_calculable_sample_order_labels():
    purchase = pd.Timestamp("2018-02-10 22:00:00")
    estimated = pd.Timestamp("2018-02-20 00:00:00")

    # Delivered next morning at 08:00 -> calendar ETA = 1 day
    next_morning = pd.Timestamp("2018-02-11 08:00:00")
    assert compute_calendar_eta_days(purchase, next_morning) == 1
    assert compute_is_late(next_morning, estimated) is False

    # Delivered on exact promised date afternoon -> still on time (False)
    on_promised_day = pd.Timestamp("2018-02-20 18:30:00")
    assert compute_is_late(on_promised_day, estimated) is False

    # Delivered 2 days after promised date -> ETA = 12 days, late = True
    late_delivery = pd.Timestamp("2018-02-22 08:30:00")
    assert compute_calendar_eta_days(purchase, late_delivery) == 12
    assert compute_is_late(late_delivery, estimated) is True


def test_seller_state_grouping_rules():
    assert resolve_seller_state(["sp", "SP"]) == "SP"
    assert resolve_seller_state(["SP", "RJ"]) == "MULTI"
    assert resolve_seller_state([]) == "UNKNOWN"


def test_multi_item_order_and_duplicate_zip_do_not_multiply_rows(tmp_path: Path):
    raw_dir = generate_synthetic_olist(tmp_path / "raw", n_orders=120, seed=7)
    orders_raw = pd.read_csv(raw_dir / "olist_orders_dataset.csv")
    items_raw = pd.read_csv(raw_dir / "olist_order_items_dataset.csv")

    # Ensure synthetic fixture actually has multi-item orders
    assert (items_raw.groupby("order_id").size() >= 2).any()

    features_df, outcomes_df, geo_lookup, metadata = build_order_level_dataset(raw_dir)
    assert len(features_df) == len(orders_raw)
    assert len(outcomes_df) == len(orders_raw)
    assert not features_df["order_id"].duplicated().any()
    assert metadata["total_unique_orders"] == len(orders_raw)
    assert len(geo_lookup) > 0


def test_schema_validation_error_names_missing_column(tmp_path: Path):
    raw_dir = generate_synthetic_olist(tmp_path / "raw", n_orders=30, seed=1)
    orders_path = raw_dir / "olist_orders_dataset.csv"
    df = pd.read_csv(orders_path).drop(columns=["order_estimated_delivery_date"])
    df.to_csv(orders_path, index=False)

    with pytest.raises(SchemaValidationError, match="order_estimated_delivery_date"):
        build_order_level_dataset(raw_dir)


def test_train_serve_feature_parity(tmp_path: Path):
    """Exact same order must produce identical features in batch prep and live FastAPI serving."""
    raw_dir = generate_synthetic_olist(tmp_path / "raw", n_orders=60, seed=11)
    features_df, _, geo_lookup, _ = build_order_level_dataset(raw_dir)

    items_df = pd.read_csv(raw_dir / "olist_order_items_dataset.csv")
    sellers_df = pd.read_csv(raw_dir / "olist_sellers_dataset.csv", dtype={"seller_zip_code_prefix": str})
    products_df = pd.read_csv(raw_dir / "olist_products_dataset.csv")

    # Pick a multi-item order to stress-test aggregation parity
    counts = items_df.groupby("order_id").size()
    target_order_id = counts[counts >= 2].index[0]

    batch_row = features_df[features_df["order_id"] == target_order_id].iloc[0]
    order_items = (
        items_df[items_df["order_id"] == target_order_id]
        .merge(sellers_df, on="seller_id", how="left")
        .merge(products_df, on="product_id", how="left")
    )

    req = PredictRequest(
        order_id=str(target_order_id),
        order_purchase_timestamp=datetime.fromisoformat(str(batch_row["order_purchase_timestamp"])),
        order_estimated_delivery_date=datetime.fromisoformat(str(batch_row["order_estimated_delivery_date"])),
        customer_state=str(batch_row["customer_state"]),
        customer_zip_code_prefix=str(batch_row["customer_zip_code_prefix"]),
        items=[
            OrderItemInput(
                seller_id=str(it.seller_id),
                seller_state=str(it.seller_state),
                seller_zip_code_prefix=str(it.seller_zip_code_prefix),
                price=float(it.price),
                freight_value=float(it.freight_value),
                product_weight_g=float(it.product_weight_g) if pd.notna(it.product_weight_g) else None,
            )
            for it in order_items.itertuples(index=False)
        ],
    )
    serve_row = build_feature_row_from_request(req, geo_lookup=geo_lookup).iloc[0]

    for col in ALLOWED_FEATURE_COLUMNS:
        b_val, s_val = batch_row[col], serve_row[col]
        if isinstance(b_val, (float, np.floating)) and np.isnan(b_val):
            assert np.isnan(s_val), f"Mismatch NaN on {col}"
        elif isinstance(b_val, (int, float, np.integer, np.floating)):
            assert np.isclose(float(b_val), float(s_val), atol=1e-5), f"Mismatch on {col}: {b_val} vs {s_val}"
        else:
            assert str(b_val) == str(s_val), f"Mismatch on {col}: {b_val} vs {s_val}"
