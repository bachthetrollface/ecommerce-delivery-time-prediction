"""Generate a realistic synthetic Olist-schema dataset for local dev, CI, and offline demos."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# Representative Brazilian state hubs (state -> (zip_prefix, lat, lng))
STATE_HUBS: dict[str, tuple[str, float, float]] = {
    "SP": ("01310", -23.5505, -46.6333),
    "RJ": ("20040", -22.9068, -43.1729),
    "MG": ("30130", -19.9167, -43.9345),
    "RS": ("90010", -30.0346, -51.2177),
    "PR": ("80010", -25.4284, -49.2733),
    "BA": ("40010", -12.9714, -38.5014),
    "SC": ("88010", -27.5954, -48.5480),
    "PE": ("50010", -8.0476, -34.8770),
}
STATES = list(STATE_HUBS.keys())
STATE_PROBS = [0.42, 0.14, 0.12, 0.08, 0.08, 0.06, 0.05, 0.05]


def generate_synthetic_olist(output_dir: Path, n_orders: int = 1800, seed: int = 42) -> Path:
    """Create all 6 Olist CSV tables spanning 2017-01 through 2018-07.

    Includes multi-item orders, multi-seller orders, duplicate zip prefixes,
    missing coordinates, canceled/pending orders, and mild drift in July 2018.
    """
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Geolocation table (intentionally multiple rows per zip prefix)
    geo_rows = []
    for state, (zip_prefix, lat, lng) in STATE_HUBS.items():
        for _ in range(4):
            geo_rows.append(
                {
                    "geolocation_zip_code_prefix": zip_prefix,
                    "geolocation_lat": lat + rng.normal(0, 0.02),
                    "geolocation_lng": lng + rng.normal(0, 0.02),
                    "geolocation_city": f"city_{state.lower()}",
                    "geolocation_state": state,
                }
            )
    geo_df = pd.DataFrame(geo_rows)

    # 2. Sellers & Products
    n_sellers = 60
    seller_states = rng.choice(STATES, size=n_sellers, p=[0.55, 0.10, 0.10, 0.06, 0.07, 0.04, 0.04, 0.04])
    sellers_df = pd.DataFrame(
        {
            "seller_id": [f"seller_{i:03d}" for i in range(n_sellers)],
            "seller_zip_code_prefix": [STATE_HUBS[s][0] for s in seller_states],
            "seller_state": seller_states,
        }
    )

    n_products = 100
    products_df = pd.DataFrame(
        {
            "product_id": [f"prod_{i:03d}" for i in range(n_products)],
            "product_weight_g": np.round(rng.lognormal(mean=6.5, sigma=0.8, size=n_products), 1),
        }
    )

    # 3. Orders across 4 periods: train (2017), val (Jan-Feb 2018), test (Apr-May 2018), replay (Jul 2018)
    period_specs = [
        ("train", datetime(2017, 1, 5), datetime(2017, 12, 10), int(n_orders * 0.50), 0.0),
        ("val", datetime(2018, 1, 2), datetime(2018, 2, 26), int(n_orders * 0.20), 0.0),
        ("test", datetime(2018, 4, 2), datetime(2018, 5, 26), int(n_orders * 0.18), 0.5),
        ("replay", datetime(2018, 7, 1), datetime(2018, 7, 28), n_orders - int(n_orders * 0.88), 3.5),
    ]

    orders_rows = []
    customers_rows = []
    items_rows = []

    order_idx = 0
    for period_name, start_dt, end_dt, count, drift_days in period_specs:
        span_seconds = int((end_dt - start_dt).total_seconds())
        for _ in range(count):
            order_idx += 1
            order_id = f"ord_{order_idx:06d}"
            customer_id = f"cust_{order_idx:06d}"

            # Shift customer state mix slightly in replay to make drift observable
            probs = STATE_PROBS if period_name != "replay" else [0.22, 0.14, 0.12, 0.10, 0.10, 0.12, 0.08, 0.12]
            c_state = str(rng.choice(STATES, p=probs))
            c_zip = "99999" if rng.random() < 0.03 else STATE_HUBS[c_state][0]

            purchase_dt = start_dt + timedelta(seconds=int(rng.integers(0, max(1, span_seconds))))
            n_items = int(rng.choice([1, 2, 3], p=[0.78, 0.16, 0.06]))
            chosen_sellers = rng.choice(n_sellers, size=n_items, replace=True)

            max_dist = 0.0
            for item_num, s_idx in enumerate(chosen_sellers, start=1):
                s_row = sellers_df.iloc[int(s_idx)]
                p_idx = int(rng.integers(0, n_products))
                p_weight = float(products_df.iloc[p_idx]["product_weight_g"])
                s_lat, s_lng = STATE_HUBS[s_row["seller_state"]][1], STATE_HUBS[s_row["seller_state"]][2]
                c_lat, c_lng = STATE_HUBS[c_state][1], STATE_HUBS[c_state][2]
                dist_approx = np.hypot(s_lat - c_lat, s_lng - c_lng) * 111.0
                max_dist = max(max_dist, dist_approx)

                items_rows.append(
                    {
                        "order_id": order_id,
                        "order_item_id": item_num,
                        "product_id": products_df.iloc[p_idx]["product_id"],
                        "seller_id": s_row["seller_id"],
                        "price": round(float(rng.uniform(25.0, 450.0)), 2),
                        "freight_value": round(float(12.0 + dist_approx * 0.015 + p_weight * 0.002), 2),
                    }
                )

            # Promised days: Olist-style generous buffer (~16 to 28 days)
            base_transit = 5.0 + max_dist / 170.0 + (n_items - 1) * 1.2 + drift_days
            promised_days = int(max(10, round(base_transit + rng.uniform(7.0, 14.0))))
            estimated_dt = (purchase_dt + timedelta(days=promised_days)).replace(hour=0, minute=0, second=0)

            # Actual delivery time with ~7-10% late tail
            is_tail_delay = rng.random() < (0.075 if period_name != "replay" else 0.18)
            extra_delay = float(rng.uniform(8.0, 18.0)) if is_tail_delay else 0.0
            actual_days = max(1, int(round(base_transit + rng.normal(0.0, 2.2) + extra_delay)))
            delivered_dt = purchase_dt + timedelta(days=actual_days, hours=int(rng.integers(0, 18)))

            # Status distribution (~96% delivered, ~2% canceled, ~2% pending/missing)
            status_roll = rng.random()
            if status_roll < 0.02:
                status = "canceled"
                delivered_str = ""
            elif status_roll < 0.035:
                status = "shipped"
                delivered_str = ""
            else:
                status = "delivered"
                delivered_str = delivered_dt.strftime("%Y-%m-%d %H:%M:%S")

            orders_rows.append(
                {
                    "order_id": order_id,
                    "customer_id": customer_id,
                    "order_status": status,
                    "order_purchase_timestamp": purchase_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "order_delivered_customer_date": delivered_str,
                    "order_estimated_delivery_date": estimated_dt.strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
            customers_rows.append(
                {
                    "customer_id": customer_id,
                    "customer_zip_code_prefix": c_zip,
                    "customer_state": c_state,
                }
            )

    pd.DataFrame(orders_rows).to_csv(output_dir / "olist_orders_dataset.csv", index=False)
    pd.DataFrame(items_rows).to_csv(output_dir / "olist_order_items_dataset.csv", index=False)
    pd.DataFrame(customers_rows).to_csv(output_dir / "olist_customers_dataset.csv", index=False)
    sellers_df.to_csv(output_dir / "olist_sellers_dataset.csv", index=False)
    products_df.to_csv(output_dir / "olist_products_dataset.csv", index=False)
    geo_df.to_csv(output_dir / "olist_geolocation_dataset.csv", index=False)
    return output_dir


if __name__ == "__main__":
    from src.config import get_settings

    cfg = get_settings()
    generate_synthetic_olist(cfg.data_sample_dir)
    print(f"Generated synthetic Olist sample dataset at {cfg.data_sample_dir}")
