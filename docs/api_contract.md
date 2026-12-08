# Hợp đồng bài toán và API (API Contract)

Tài liệu này chốt quy tắc tính nhãn, danh sách trường biết tại thời điểm đặt hàng, và ví dụ đơn mẫu có thể tính bằng tay (Mục 1 trong `README.md`).

## 1. Quy tắc tính nhãn (dùng ngày lịch theo timestamp nguồn)

| Đầu ra | Công thức | Ghi chú |
|---|---|---|
| `eta_days` (nhãn thật) | `(date(order_delivered_customer_date) - date(order_purchase_timestamp)).days` | Đơn đặt lúc 22:00 hôm nay, giao lúc 08:00 hôm sau = `1` ngày. |
| `is_late` (nhãn thật) | `date(order_delivered_customer_date) > date(order_estimated_delivery_date)` | Đơn hẹn ngày 12, giao chiều ngày 12 vẫn đúng hẹn (`False`). |

### Điều kiện hợp lệ của mẫu có nhãn
- `order_status == "delivered"`
- Có đầy đủ `order_purchase_timestamp`, `order_estimated_delivery_date`, `order_delivered_customer_date`
- `order_delivered_customer_date >= order_purchase_timestamp`
- Các đơn còn lại (đang chờ, bị hủy, thiếu nhãn, hoặc thời điểm bất hợp lý) được đếm và lưu thống kê riêng để minh bạch mẫu số.

## 2. Danh sách trường biết lúc đặt hàng (`POST /v1/predict`)

Không sử dụng các cột phát sinh sau lúc đặt hàng (`order_approved_at`, `order_delivered_carrier_date`, `order_delivered_customer_date`, `order_status`, đánh giá khách hàng).

```json
{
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
      "product_weight_g": 800.0
    }
  ]
}
```

### Ví dụ đơn mẫu tính bằng tay
- **Đặt hàng:** `2018-02-10 22:00:00` → ngày đặt: `2018-02-10`
- **Ngày hẹn Olist:** `2018-02-20 00:00:00` → số ngày đến hạn (`promised_days`): `(2018-02-20 - 2018-02-10) = 10` ngày
- **Giả sử giao thực tế:** `2018-02-22 08:30:00` → ngày giao: `2018-02-22`
- **Nhãn ETA tính bằng tay:** `(2018-02-22 - 2018-02-10) = 12` ngày
- **Nhãn trễ hẹn tính bằng tay:** `2018-02-22 > 2018-02-20` → `True` (trễ 2 ngày)

## 3. Phản hồi API (`POST /v1/predict`)

```json
{
  "prediction_id": "pred_8f1c2e3a...",
  "order_id": "sample_order_0001",
  "eta_days": 11.0,
  "estimated_delivery_date": "2018-02-21",
  "late_probability": 0.24,
  "late_alert": true,
  "model_version": "champion-v1"
}
```
