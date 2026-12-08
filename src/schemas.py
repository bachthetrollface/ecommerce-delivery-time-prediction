"""Pydantic schemas and strict feature contracts to prevent train/serve skew and leakage."""

from __future__ import annotations

from datetime import date, datetime
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

# Strict allowlist of features known at order placement time (README Section 2.4).
# Post-order columns (approved_at, delivered_carrier_date, delivered_customer_date,
# order_status, review_score) are explicitly forbidden.
CATEGORICAL_FEATURES: list[str] = [
    "customer_state",
    "seller_state",
    "route",
]

NUMERIC_FEATURES: list[str] = [
    "purchase_dayofweek",
    "purchase_month",
    "promised_days",
    "n_items",
    "n_sellers",
    "total_price",
    "total_freight",
    "total_weight_g",
    "max_distance_km",
    "missing_geo_flag",
    "is_same_state",
]

ALLOWED_FEATURE_COLUMNS: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES

FORBIDDEN_LEAKAGE_COLUMNS: set[str] = {
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_status",
    "review_score",
    "eta_days",
    "is_late",
}


class OrderItemInput(BaseModel):
    seller_id: str = Field(..., min_length=1, examples=["seller_sp_01"])
    seller_state: str = Field(..., min_length=2, max_length=10, examples=["SP"])
    seller_zip_code_prefix: str = Field(..., min_length=1, max_length=10, examples=["01310"])
    price: float = Field(..., ge=0.0, examples=[120.0])
    freight_value: float = Field(..., ge=0.0, examples=[25.5])
    product_weight_g: Optional[float] = Field(default=None, ge=0.0, examples=[800.0])

    @field_validator("seller_state")
    @classmethod
    def normalize_seller_state(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("seller_zip_code_prefix")
    @classmethod
    def normalize_seller_zip(cls, value: str) -> str:
        return value.strip().zfill(5)


class PredictRequest(BaseModel):
    order_id: str = Field(..., min_length=1, examples=["sample_order_0001"])
    order_purchase_timestamp: datetime = Field(..., examples=["2018-02-10T22:00:00"])
    order_estimated_delivery_date: datetime = Field(..., examples=["2018-02-20T00:00:00"])
    customer_state: str = Field(..., min_length=2, max_length=10, examples=["RJ"])
    customer_zip_code_prefix: str = Field(..., min_length=1, max_length=10, examples=["20040"])
    items: List[OrderItemInput] = Field(..., min_length=1)

    @field_validator("customer_state")
    @classmethod
    def normalize_customer_state(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("customer_zip_code_prefix")
    @classmethod
    def normalize_customer_zip(cls, value: str) -> str:
        return value.strip().zfill(5)


class PredictResponse(BaseModel):
    prediction_id: str
    order_id: str
    eta_days: float
    estimated_delivery_date: date
    late_probability: float = Field(..., ge=0.0, le=1.0)
    late_alert: bool
    model_version: str


class ActualDeliveryEvent(BaseModel):
    order_id: str = Field(..., min_length=1)
    order_status: str = Field(default="delivered")
    order_delivered_customer_date: Optional[datetime] = None


class ActualDeliveryResponse(BaseModel):
    order_id: str
    status: str
    inserted_new: bool
    eta_actual_days: Optional[int] = None
    is_late_actual: Optional[bool] = None
    abs_error_days: Optional[float] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str] = None
    model_source: Optional[str] = None
