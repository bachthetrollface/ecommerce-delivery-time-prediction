"""Streamlit demo UI for order ETA & late alert prediction, lineage trace, and weekly monitoring."""

from __future__ import annotations

import json
import os
from datetime import datetime, time
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", "reports"))
STATES = ["SP", "RJ", "MG", "RS", "PR", "BA", "SC", "PE", "DF", "CE", "GO", "ES"]

st.set_page_config(page_title="Olist Delivery ETA & Late Alert", layout="wide")
st.title("Dự đoán thời gian giao hàng & Cảnh báo trễ hẹn (Olist MLOps)")

# Sidebar health status
with st.sidebar:
    st.header("Trạng thái API")
    try:
        health_resp = requests.get(f"{API_BASE_URL}/health", timeout=3)
        if health_resp.status_code == 200:
            h = health_resp.json()
            st.success(f"Sẵn sàng | Model: `{h.get('model_version')}`")
            st.caption(f"Nguồn: `{h.get('model_source')}`")
        else:
            st.error(f"API chưa sẵn sàng ({health_resp.status_code})")
    except Exception as exc:
        st.error(f"Không kết nối được API ({API_BASE_URL}): {exc}")

tab_predict, tab_trace, tab_monitor = st.tabs(
    ["1. Dự đoán đơn mới", "2. Truy vết & Sự kiện giao", "3. Giám sát theo tuần"]
)

with tab_predict:
    st.subheader("Nhập thông tin đơn hàng lúc đặt")
    col1, col2 = st.columns(2)
    with col1:
        order_id = st.text_input("Mã đơn hàng (order_id)", value="sample_order_0001")
        purchase_date = st.date_input("Ngày đặt hàng", value=datetime(2018, 2, 10).date())
        purchase_time = st.time_input("Giờ đặt hàng", value=time(22, 0))
        estimated_date = st.date_input("Ngày hẹn Olist", value=datetime(2018, 2, 20).date())
    with col2:
        customer_state = st.selectbox("Bang khách hàng", STATES, index=1)
        customer_zip = st.text_input("Tiền tố mã bưu chính khách (5 số)", value="20040")
        seller_state = st.selectbox("Bang người bán", STATES, index=0)
        seller_zip = st.text_input("Tiền tố mã bưu chính người bán (5 số)", value="01310")

    col3, col4, col5 = st.columns(3)
    with col3:
        price = st.number_input("Giá sản phẩm (BRL)", min_value=0.0, value=120.0, step=10.0)
    with col4:
        freight_value = st.number_input("Phí vận chuyển (BRL)", min_value=0.0, value=25.5, step=5.0)
    with col5:
        weight_g = st.number_input("Khối lượng (gram)", min_value=0.0, value=800.0, step=100.0)

    multi_seller = st.checkbox("Thêm món thứ 2 từ người bán khác (test đơn nhiều người bán)")

    if st.button("Dự đoán ETA & Nguy cơ trễ", type="primary"):
        purchase_dt = datetime.combine(purchase_date, purchase_time)
        estimated_dt = datetime.combine(estimated_date, time(0, 0))
        items = [
            {
                "seller_id": f"seller_{seller_state.lower()}_01",
                "seller_state": seller_state,
                "seller_zip_code_prefix": seller_zip,
                "price": price,
                "freight_value": freight_value,
                "product_weight_g": weight_g,
            }
        ]
        if multi_seller:
            items.append(
                {
                    "seller_id": "seller_mg_02",
                    "seller_state": "MG",
                    "seller_zip_code_prefix": "30130",
                    "price": 85.0,
                    "freight_value": 19.0,
                    "product_weight_g": 450.0,
                }
            )

        payload = {
            "order_id": order_id,
            "order_purchase_timestamp": purchase_dt.isoformat(),
            "order_estimated_delivery_date": estimated_dt.isoformat(),
            "customer_state": customer_state,
            "customer_zip_code_prefix": customer_zip,
            "items": items,
        }
        try:
            resp = requests.post(f"{API_BASE_URL}/v1/predict", json=payload, timeout=10)
            resp.raise_for_status()
            res = resp.json()

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("ETA dự kiến", f"{res['eta_days']} ngày")
            m2.metric("Ngày nhận dự kiến", res["estimated_delivery_date"], delta=f"Ngày hẹn: {estimated_date.isoformat()}")
            m3.metric("Xác suất giao trễ", f"{res['late_probability'] * 100:.1f}%")
            m4.metric("Cảnh báo vận hành", "CẦN KIỂM TRA" if res["late_alert"] else "Bình thường")

            st.info(
                f"Prediction ID: `{res['prediction_id']}` | Order ID: `{res['order_id']}` | Model Version: `{res['model_version']}`"
            )
        except Exception as exc:
            st.error(f"Lỗi khi gọi API: {exc}")

with tab_trace:
    st.subheader("Truy vết dự đoán & Gửi sự kiện giao thực tế")
    lookup_order_id = st.text_input("Nhập order_id để truy vết", value="sample_order_0001")
    if st.button("Tra cứu bản ghi dự đoán"):
        try:
            resp = requests.get(f"{API_BASE_URL}/v1/predictions/{lookup_order_id}", timeout=5)
            if resp.status_code == 200:
                st.json(resp.json())
            else:
                st.warning(resp.text)
        except Exception as exc:
            st.error(f"Lỗi tra cứu: {exc}")

    st.divider()
    st.markdown("**Mô phỏng sự kiện giao hàng thực tế (`POST /v1/actuals`)**")
    actual_status = st.selectbox("Trạng thái giao", ["delivered", "canceled"])
    delivered_date = st.date_input("Ngày giao thực tế", value=datetime(2018, 2, 22).date())
    if st.button("Gửi sự kiện giao thực tế"):
        payload = {
            "order_id": lookup_order_id,
            "order_status": actual_status,
            "order_delivered_customer_date": (
                datetime.combine(delivered_date, time(10, 0)).isoformat()
                if actual_status == "delivered"
                else None
            ),
        }
        try:
            resp = requests.post(f"{API_BASE_URL}/v1/actuals", json=payload, timeout=5)
            resp.raise_for_status()
            st.success("Đã ghi nhận sự kiện giao thực tế:")
            st.json(resp.json())
        except Exception as exc:
            st.error(f"Lỗi gửi sự kiện: {exc}")

with tab_monitor:
    st.subheader("Chất lượng dự đoán & Độ phủ nhãn theo tuần đặt hàng")
    if st.button("Tải lại chỉ số theo tuần"):
        try:
            resp = requests.get(f"{API_BASE_URL}/v1/metrics/weekly", timeout=5)
            resp.raise_for_status()
            rows = resp.json().get("weekly_metrics", [])
            if rows:
                st.dataframe(pd.DataFrame(rows), width="stretch")
            else:
                st.info("Chưa có dữ liệu dự đoán trong SQLite.")
        except Exception as exc:
            st.error(f"Lỗi tải chỉ số: {exc}")

    drift_summary_path = REPORTS_DIR / "drift_summary.json"
    drift_html = REPORTS_DIR / "evidently_drift_report.html"

    summary_data = None
    if drift_summary_path.exists():
        try:
            summary_data = json.loads(drift_summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary_data = None

    drift_info = (summary_data or {}).get("drift") or {}
    column_details = drift_info.get("column_details")

    if summary_data and drift_info.get("engine") == "scipy-fallback" and isinstance(column_details, dict):
        st.divider()
        st.subheader("Data & Prediction Drift Report")
        if drift_html.exists():
            st.caption(f"Nguồn báo cáo: `{drift_html}`")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Reference rows", summary_data.get("reference_samples", 0))
        m2.metric("Current rows", summary_data.get("current_samples", 0))
        m3.metric(
            "Drifted columns",
            f"{drift_info.get('number_of_drifted_columns', 0)} / {len(column_details)}",
        )
        m4.metric("Dataset Drift", "True" if drift_info.get("dataset_drift") else "False")

        drift_rows = [
            {
                "Column": col,
                "Test": info.get("test", ""),
                "Statistic": f"{float(info['stat']):.4f}" if info.get("stat") is not None else "—",
                "p-value": f"{float(info['p_value']):.6f}" if "p_value" in info else "—",
                "Status": "DRIFT" if info.get("drifted") else "OK",
            }
            for col, info in column_details.items()
        ]
        st.dataframe(pd.DataFrame(drift_rows), width="stretch", hide_index=True)

        reason = summary_data.get("reason")
        if reason:
            if summary_data.get("retrain_recommended") or summary_data.get("geo_pipeline_alert"):
                st.warning(reason)
            else:
                st.info(reason)
    elif drift_html.exists():
        st.divider()
        st.subheader("Data & Prediction Drift Report")
        st.caption(f"Nguồn báo cáo: `{drift_html}`")
        html_text = drift_html.read_text(encoding="utf-8")
        frame_height = 420 if 'data-report-kind="fallback"' in html_text else 650
        st.components.v1.html(html_text, height=frame_height, scrolling=True)
