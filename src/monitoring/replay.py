"""Chronological order replay & delayed delivery event simulator (README Section 6.1)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import requests

from src.config import get_settings
from src.data.olist_prep import build_order_level_dataset, split_temporal_datasets


def replay_orders(
    raw_dir: Path,
    api_base_url: str,
    as_of: Optional[str] = None,
    max_orders: Optional[int] = None,
    http_client: Any = None,
) -> Dict[str, Any]:
    """Replay July 2018 orders chronologically to /v1/predict, then publish arrived actuals to /v1/actuals.

    Args:
        raw_dir: Directory containing Olist CSV tables.
        api_base_url: Base URL of FastAPI service (e.g. http://localhost:8000).
        as_of: Simulated clock timestamp (ISO string). Only delivery events with
               delivered_ts <= as_of are published to /v1/actuals.
        max_orders: Optional cap on number of replayed orders.
        http_client: Optional requests-compatible client (e.g. FastAPI TestClient).
    """
    cfg = get_settings()
    features_df, outcomes_df, _, _ = build_order_level_dataset(raw_dir)
    splits = split_temporal_datasets(features_df, outcomes_df, settings=cfg)
    replay_df = splits["replay"].sort_values("order_purchase_timestamp").copy()

    if max_orders is not None:
        replay_df = replay_df.head(max_orders).copy()

    # Load items & sellers to reconstruct exact API request payloads
    items_df = pd.read_csv(raw_dir / "olist_order_items_dataset.csv")
    sellers_df = pd.read_csv(raw_dir / "olist_sellers_dataset.csv", dtype={"seller_zip_code_prefix": str})
    products_df = pd.read_csv(raw_dir / "olist_products_dataset.csv")
    items_full = items_df.merge(sellers_df, on="seller_id", how="left").merge(
        products_df[["product_id", "product_weight_g"]], on="product_id", how="left"
    )
    items_by_order = {oid: grp for oid, grp in items_full.groupby("order_id")}

    client = http_client or requests
    as_of_ts = pd.Timestamp(as_of) if as_of else None

    predicted_count = 0
    actuals_sent = 0
    actuals_new = 0

    for row in replay_df.itertuples(index=False):
        order_items_df = items_by_order.get(row.order_id)
        if order_items_df is None or order_items_df.empty:
            continue

        items_payload = []
        for it in order_items_df.itertuples(index=False):
            items_payload.append(
                {
                    "seller_id": str(it.seller_id),
                    "seller_state": str(it.seller_state) if pd.notna(it.seller_state) else "UNKNOWN",
                    "seller_zip_code_prefix": str(it.seller_zip_code_prefix).zfill(5)
                    if pd.notna(it.seller_zip_code_prefix)
                    else "00000",
                    "price": float(it.price),
                    "freight_value": float(it.freight_value),
                    "product_weight_g": float(it.product_weight_g) if pd.notna(it.product_weight_g) else None,
                }
            )

        pred_payload = {
            "order_id": str(row.order_id),
            "order_purchase_timestamp": pd.Timestamp(row.order_purchase_timestamp).isoformat(),
            "order_estimated_delivery_date": pd.Timestamp(row.order_estimated_delivery_date).isoformat(),
            "customer_state": str(row.customer_state),
            "customer_zip_code_prefix": str(row.customer_zip_code_prefix).zfill(5),
            "items": items_payload,
        }
        resp = client.post(f"{api_base_url}/v1/predict", json=pred_payload)
        if resp.status_code == 200:
            predicted_count += 1

        # Publish delivery event only if simulated clock has reached delivered timestamp
        delivered_ts = row.order_delivered_customer_date
        should_publish = False
        if row.order_status == "canceled":
            should_publish = True
        elif pd.notna(delivered_ts):
            if as_of_ts is None or pd.Timestamp(delivered_ts) <= as_of_ts:
                should_publish = True

        if should_publish:
            act_payload = {
                "order_id": str(row.order_id),
                "order_status": str(row.order_status),
                "order_delivered_customer_date": (
                    pd.Timestamp(delivered_ts).isoformat() if pd.notna(delivered_ts) else None
                ),
            }
            act_resp = client.post(f"{api_base_url}/v1/actuals", json=act_payload)
            if act_resp.status_code == 200:
                actuals_sent += 1
                if act_resp.json().get("inserted_new"):
                    actuals_new += 1

    return {
        "replayed_orders": predicted_count,
        "actual_events_sent": actuals_sent,
        "actual_events_inserted_new": actuals_new,
        "as_of": as_of,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay held-out July 2018 orders against FastAPI.")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--api-url", type=str, default="http://localhost:8000")
    parser.add_argument("--as-of", type=str, default=None, help="Simulated clock ISO timestamp.")
    parser.add_argument("--max-orders", type=int, default=None)
    args = parser.parse_args()

    cfg = get_settings()
    raw_dir = Path(args.data_dir) if args.data_dir else (
        cfg.data_raw_dir if (cfg.data_raw_dir / "olist_orders_dataset.csv").exists() else cfg.data_sample_dir
    )
    res = replay_orders(raw_dir, args.api_url, as_of=args.as_of, max_orders=args.max_orders)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
