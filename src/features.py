"""Shared feature engineering used identically by training pipelines and FastAPI serving."""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from src.schemas import ALLOWED_FEATURE_COLUMNS, PredictRequest

EARTH_RADIUS_KM = 6371.0088


def haversine_km(
    lat1: float | np.ndarray,
    lon1: float | np.ndarray,
    lat2: float | np.ndarray,
    lon2: float | np.ndarray,
) -> float | np.ndarray:
    """Compute straight-line Haversine distance in km (explicit approximation)."""
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return EARTH_RADIUS_KM * c


def resolve_seller_state(states: Iterable[str]) -> str:
    """Apply README Section 3 seller-state grouping rule.

    - Common state if all sellers belong to the same state
    - 'MULTI' if sellers span multiple states
    - 'UNKNOWN' if no valid seller state exists
    """
    cleaned = {str(s).strip().upper() for s in states if pd.notna(s) and str(s).strip()}
    if not cleaned:
        return "UNKNOWN"
    if len(cleaned) == 1:
        return next(iter(cleaned))
    return "MULTI"


def make_route(seller_state: str, customer_state: str) -> str:
    s_state = str(seller_state).strip().upper() if pd.notna(seller_state) and str(seller_state).strip() else "UNKNOWN"
    c_state = str(customer_state).strip().upper() if pd.notna(customer_state) and str(customer_state).strip() else "UNKNOWN"
    return f"{s_state}->{c_state}"


def compute_calendar_eta_days(purchase_ts: pd.Timestamp, delivered_ts: pd.Timestamp) -> int:
    """Calendar-day difference: date(delivered) - date(purchase)."""
    return (delivered_ts.date() - purchase_ts.date()).days


def compute_is_late(delivered_ts: pd.Timestamp, estimated_ts: pd.Timestamp) -> bool:
    """Late if calendar delivery date is strictly after calendar estimated date."""
    return delivered_ts.date() > estimated_ts.date()


def round_eta_to_date(purchase_date: date, eta_days: float) -> date:
    """Consistent rounding rule for displaying predicted delivery date."""
    rounded_days = max(0, int(math.floor(eta_days + 0.5)))
    return purchase_date + timedelta(days=rounded_days)


def build_feature_row_from_request(
    req: PredictRequest,
    geo_lookup: Optional[Dict[str, Tuple[float, float]]] = None,
) -> pd.DataFrame:
    """Convert a live PredictRequest into the exact 1-row feature DataFrame used in training."""
    geo = geo_lookup or {}

    purchase_date = req.order_purchase_timestamp.date()
    estimated_date = req.order_estimated_delivery_date.date()
    promised_days = float((estimated_date - purchase_date).days)

    seller_states = [item.seller_state for item in req.items]
    seller_state = resolve_seller_state(seller_states)
    customer_state = req.customer_state.strip().upper()
    route = make_route(seller_state, customer_state)
    is_same_state = 1 if (seller_state == customer_state and seller_state not in {"MULTI", "UNKNOWN"}) else 0

    n_items = len(req.items)
    n_sellers = len({item.seller_id for item in req.items})
    total_price = float(sum(item.price for item in req.items))
    total_freight = float(sum(item.freight_value for item in req.items))
    weights = [item.product_weight_g for item in req.items if item.product_weight_g is not None]
    total_weight_g = float(sum(weights)) if weights else np.nan

    cust_coords = geo.get(req.customer_zip_code_prefix)
    distances: list[float] = []
    missing_geo_flag = 0
    if cust_coords is None:
        missing_geo_flag = 1
    else:
        for item in req.items:
            seller_coords = geo.get(item.seller_zip_code_prefix)
            if seller_coords is None:
                missing_geo_flag = 1
            else:
                dist = float(haversine_km(seller_coords[0], seller_coords[1], cust_coords[0], cust_coords[1]))
                distances.append(dist)

    max_distance_km = float(max(distances)) if distances else np.nan

    row = {
        "customer_state": customer_state,
        "seller_state": seller_state,
        "route": route,
        "purchase_dayofweek": int(req.order_purchase_timestamp.weekday()),
        "purchase_month": int(req.order_purchase_timestamp.month),
        "promised_days": promised_days,
        "n_items": int(n_items),
        "n_sellers": int(n_sellers),
        "total_price": total_price,
        "total_freight": total_freight,
        "total_weight_g": total_weight_g,
        "max_distance_km": max_distance_km,
        "missing_geo_flag": int(missing_geo_flag),
        "is_same_state": int(is_same_state),
    }
    return pd.DataFrame([row], columns=ALLOWED_FEATURE_COLUMNS)


def ensure_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean copy containing strictly ALLOWED_FEATURE_COLUMNS in canonical order."""
    missing = [c for c in ALLOWED_FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    out = df[ALLOWED_FEATURE_COLUMNS].copy()
    for col in ("customer_state", "seller_state", "route"):
        out[col] = out[col].fillna("UNKNOWN").astype(str)
    return out
