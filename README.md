# ecommerce-delivery-time-prediction

Khi khách vừa đặt hàng, dịch vụ ước tính ngày khách nhận được hàng và đánh dấu đơn có nguy cơ giao sau ngày hẹn. Nhân viên vận hành dùng danh sách cảnh báo để ưu tiên kiểm tra đơn. Mục tiêu thực hành là truy được một dự đoán về dữ liệu và lần huấn luyện đã tạo ra nó, đối chiếu với kết quả giao thực tế, rồi quyết định có thay mô hình hay không.

Hệ thống demo chạy trên một máy bằng Docker Compose. Dữ liệu Olist được phát lại theo thứ tự thời gian để mô phỏng hai sự kiện riêng biệt của mỗi đơn hàng, từ lúc khách đặt đơn đến lúc có xác nhận đã giao.

## Sơ đồ quy trình dự án và luồng vận hành hệ thống

```mermaid
flowchart TB
    subgraph project["Quy trình dự án · Từ dữ liệu đến bản phát hành"]
        direction LR
        scope["Định nghĩa nhãn<br/>và schema API"] --> data["Kiểm tra và tạo phiên bản<br/>dữ liệu Olist bằng DVC"]
        data --> train["Prefect chạy baseline,<br/>huấn luyện và đánh giá"]
        train --> registry["MLflow lưu ứng viên<br/>và so với bản đang dùng"]
        registry -->|"Đạt tiêu chí"| release["GitHub Actions kiểm thử<br/>và đóng gói bản phát hành"]
    end

    subgraph system["Luồng hệ thống · Dự đoán và theo dõi từng đơn"]
        direction LR
        order["Đơn vừa đặt<br/>Streamlit hoặc dữ liệu phát lại"] --> api["FastAPI tạo đặc trưng<br/>và chạy mô hình"]
        api --> result["Trả ETA, nguy cơ trễ<br/>và cờ cảnh báo"]
        api --> log[("SQLite lưu dự đoán<br/>và phiên bản mô hình")]
        log --> drift["Evidently theo dõi<br/>drift đầu vào và dự đoán"]
        log --> score["Ghép theo mã đơn<br/>Tính MAE, precision, recall"]
        actual["Sự kiện giao thực tế<br/>đến sau khi đặt hàng"] --> score
    end

    project -->|"Compose triển khai API với phiên bản đã chọn"| system
    system -.->|"Nếu sai số tăng qua hai kỳ đủ nhãn và dữ liệu hợp lệ, kích hoạt lại luồng huấn luyện"| project
```

Một đơn mới đi thẳng từ Streamlit đến FastAPI bằng mô hình đã nạp. Có thể kiểm tra drift ngay khi ghi dự đoán. Để biết mô hình sai bao nhiêu ngày hoặc cảnh báo đúng bao nhiêu đơn, cần đợi sự kiện giao và ghép lại với dự đoán ban đầu.

## Danh sách đầu việc theo thứ tự triển khai

- [ ] **Chốt bài toán và hợp đồng API.** Viết quy tắc tính ETA và trễ hẹn, liệt kê các trường biết được lúc đặt hàng. Tạo một đơn mẫu có ngày hẹn, kết quả giao và hai nhãn có thể tính bằng tay.
- [ ] **Chạy một dự đoán xuyên suốt.** Nối Streamlit với FastAPI bằng bộ dự đoán trung vị đơn giản. Một lần nhập đơn phải trả được kết quả và tạo một bản ghi chứa mã dự đoán, mã đơn và phiên bản mô hình.
- [ ] **Tạo và kiểm tra phiên bản dữ liệu.** Lưu nguồn qua DVC, ghép bảng về một dòng mỗi đơn và chia theo thời gian. Tái lập được mốc MAE 5,91 ngày và giải thích được mẫu số của tỷ lệ trễ ở mục 3.
- [ ] **Huấn luyện và chọn mô hình.** So sánh các ứng viên cho ETA và cảnh báo. Chốt ngưỡng cảnh báo trên validation, đánh giá một lần trên test và lưu kết quả từng nhóm đơn vào MLflow.
- [ ] **Tự động hóa bằng Prefect.** Chạy từ phiên bản dữ liệu đến đăng ký ứng viên bằng một lệnh. Thử chạy lại với cùng đầu vào và thử một tệp sai schema để kiểm tra hành vi khi lỗi.
- [ ] **Phát hành bằng GitHub Actions và Docker Compose.** Chạy test trên pull request, đóng gói image và nạp phiên bản mô hình đã chọn. Từ môi trường sạch, gửi một đơn qua API và truy ngược kết quả về đúng Git commit, MLflow run và phiên bản DVC.
- [ ] **Phát lại đơn và đo chất lượng khi nhãn về.** Dùng kỳ dữ liệu giữ riêng để tạo báo cáo drift, sau đó cập nhật MAE, precision, recall và độ phủ nhãn khi các đơn được giao. Kiểm tra rằng gửi lại một sự kiện giao không làm tăng số đơn đã chấm.
- [ ] **Diễn tập thay mô hình và khôi phục.** So ứng viên mới với bản đang chạy trên cùng kỳ đánh giá. Ghi lý do giữ hoặc thay phiên bản, sau đó thử rollback và xác nhận API trả lại phiên bản trước.

## 1. Chọn dữ liệu và định nghĩa hai đầu ra

| Lựa chọn | Dự đoán khi nào và dự đoán điều gì | Phù hợp khi nào |
|---|---|---|
| **Olist, Brazil** | Khi khách đặt đơn. Dự đoán số ngày đến lúc khách nhận hàng, so với ngày hẹn đã thông báo khi mua. Các bảng đơn hàng, mặt hàng, người bán, khách và vị trí cho phép dựng lại đầu vào. | **Chọn cho dự án này.** Một bộ dữ liệu hỗ trợ cả ETA và cảnh báo trễ. [Dữ liệu gốc của Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) |
| **LaDe-D, Cainiao** | Khi tài xế nhận nhiệm vụ. Dự đoán số phút từ `accept_time` đến `delivery_time`. Có thể bắt đầu bằng dữ liệu một thành phố. | Chọn nếu mục tiêu là giao chặng cuối. Để đánh giá trễ hẹn, nhóm cần bổ sung hạn giao hoặc định nghĩa rõ một hạn mô phỏng. [Các trường dữ liệu của LaDe-D](https://huggingface.co/datasets/Cainiao-AI/LaDe-D) |

Với Olist, **một hàng là một đơn, một dự đoán được tạo lúc đặt hàng**. Dùng ngày lịch theo timestamp trong nguồn để việc huấn luyện, hiển thị và chấm điểm thống nhất. Đơn đặt lúc 22 giờ, nhận lúc 8 giờ sáng hôm sau có nhãn là 1 ngày.

| Đầu ra | Nhãn dùng để huấn luyện | Cách dùng |
|---|---|---|
| ETA | `date(order_delivered_customer_date) - date(order_purchase_timestamp)`, tính theo ngày | API trả số ngày dự kiến và ngày nhận tương ứng. Giao diện hiển thị ngày, theo một quy tắc làm tròn thống nhất. |
| Nguy cơ giao trễ | `date(order_delivered_customer_date) > date(order_estimated_delivery_date)` | API trả điểm xác suất và cờ cảnh báo theo ngưỡng đã chọn. Đơn hẹn ngày 12, giao chiều ngày 12 vẫn đúng hẹn. |

Nhãn hiệu năng áp dụng cho đơn đã giao, có ngày hẹn và thời điểm nhận hợp lệ. Lưu riêng số đơn đang chờ, bị hủy, thiếu nhãn hoặc có thời điểm bất hợp lý. Nhờ vậy, khi báo cáo “7% đơn trễ”, người đọc biết mẫu số là tập đơn nào. Ngày hẹn của Olist vừa là mốc nghiệp vụ để chấm trễ, vừa tạo được một đối chứng ETA sẵn có. [Bộ dữ liệu Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

## 2. Chuẩn bị dữ liệu dùng được cả khi train và khi phục vụ

1. **Chốt phiên bản nguồn.** Lưu bản dữ liệu gốc bằng DVC, đưa tệp con trỏ vào Git và đẩy dữ liệu lên một DVC remote cả nhóm đọc được. Ghi nguồn, giấy phép theo trang phát hành, checksum, số dòng và quy tắc tạo nhãn. Tách bảng đầu vào tại lúc đặt hàng khỏi bảng kết quả giao có dấu thời gian. [DVC và quản lý phiên bản dữ liệu](https://doc.dvc.org/start)
2. **Ghép bảng về đúng cấp đơn.** Nối từng mặt hàng với người bán và sản phẩm, sau đó tổng hợp số món, số người bán, tổng giá, tổng phí vận chuyển và khối lượng trước khi nối vào bảng đơn. Với mã bưu chính có nhiều tọa độ, lấy một tọa độ đại diện cho mỗi tiền tố rồi mới nối. Test phải phát hiện trường hợp một đơn có hai món bị nhân thành hai mẫu.
3. **Tạo đặc trưng có thể biết tại thời điểm dự đoán.** Dùng thứ trong tuần, tháng, bang khách, bang người bán, số món, phí vận chuyển và số ngày từ lúc đặt đến ngày hẹn. Với đơn nhiều người bán, dùng số người bán và khoảng cách xa nhất từ người bán đến khách. Tính khoảng cách đường chim bay bằng Haversine, ghi rõ đây là xấp xỉ. Thiếu tọa độ thì giữ cờ thiếu, vẫn cho phép dự đoán từ các trường còn lại.
4. **Chặn rò rỉ dữ liệu.** Dùng danh sách cột đầu vào được phép. Thời điểm thanh toán được duyệt, giao hãng vận chuyển, giao khách, trạng thái cuối và đánh giá của khách đều phát sinh sau lúc đặt. Nếu bổ sung lịch sử theo tuyến, chỉ tổng hợp các đơn đã giao trước thời điểm đang dự đoán. Với thời tiết, giao thông và loại xe, Olist không cung cấp các biến này. Chỉ thêm khi có nguồn có thể truy xuất đúng thông tin đã biết lúc đặt hàng.
5. **Đóng gói cùng phép biến đổi.** Pipeline huấn luyện và FastAPI dùng chung mã tạo đặc trưng, bảng tra vị trí có phiên bản và quy tắc xử lý giá trị lạ. Dùng một đơn mẫu để kiểm tra hai đường chạy tạo cùng bộ đặc trưng và cùng kết quả dự đoán.

## 3. Mốc đối chứng đã đo trên Olist

Bản phát hành được kiểm tra có **99.441 mã đơn duy nhất**. Phép đo dưới đây dùng đơn đặt trong năm 2017 và đã giao trước 01/01/2018 để lập bảng tra. Tập validation gồm đơn đặt trong tháng 1–2/2018, đã giao trước 01/04/2018. Cả hai tập yêu cầu trạng thái cuối là `delivered`, có ngày hẹn và thời điểm giao từ lúc đặt trở đi. Có 40.930 đơn train và 13.278 đơn validation đủ điều kiện. [Dữ liệu để tái lập phép đo](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

| Dự đoán ETA cho mỗi đơn validation | Sai số tuyệt đối trung bình (MAE) |
|---|---:|
| Lấy ngày hẹn Olist làm ngày nhận dự kiến | 12,77 ngày |
| Lấy trung vị toàn bộ tập train, bằng 11 ngày | 6,77 ngày |
| Lấy trung vị theo cặp bang gửi và bang nhận | **5,91 ngày** |

Để tái lập dòng cuối, dùng bang gửi chung nếu tất cả người bán thuộc cùng một bang, dùng nhóm `MULTI` nếu có nhiều bang gửi và `UNKNOWN` khi thiếu người bán. Tuyến có dưới 30 đơn train dùng trung vị toàn bộ tập train. Giữ nguyên trung vị khi tính MAE, kể cả khi có phần lẻ. Ngày hẹn có mục đích chừa thời gian dự phòng, nên MAE của ngày hẹn chỉ cho biết độ chính xác khi dùng nó làm ETA.

Trong 13.997 đơn đặt ở kỳ validation, **991/13.278 đơn đủ nhãn giao trễ, tương đương 7,46%**. Nếu luôn dự đoán “đúng hẹn”, accuracy vẫn đạt 92,54% nhưng bỏ sót cả 991 đơn. Đây là lý do nhóm cần đánh giá riêng chất lượng cảnh báo.

## 4. Huấn luyện, đánh giá và chọn mô hình

| Bài toán | Mốc đối chứng | Mô hình nên thử | Cách quyết định |
|---|---|---|---|
| ETA | Trung vị theo tuyến, có dự phòng như trên | Ridge với one-hot cho biến phân loại, rồi CatBoostRegressor với hàm mất mát MAE. Ridge cho biết mô hình tuyến tính làm được đến đâu. CatBoost có thể học tương tác giữa khoảng cách, tuyến và đặc điểm đơn. | MAE theo ngày là chỉ số chính. Báo thêm phân vị 90 của sai số tuyệt đối để thấy nhóm đơn dự đoán sai nhiều. [Biến phân loại trong CatBoost](https://catboost.ai/docs/en/features/categorical-features) |
| Giao trễ | Tỷ lệ giao trễ lịch sử của tuyến, dùng tỷ lệ chung khi tuyến ít mẫu | Logistic Regression với số ngày còn đến hạn, khoảng cách và thông tin đơn. Thử CatBoostClassifier khi logistic bỏ sót nhiều đơn ở các tuyến quan trọng. | Báo average precision (AP), precision, recall, tỷ lệ đơn bị cảnh báo và số đơn trễ bắt được tại ngưỡng vận hành. Kiểm tra độ tin cậy của xác suất theo nhóm điểm. |

**Chia theo thời gian.** Dùng các mốc train và validation ở trên. Giữ riêng đơn đặt tháng 4–5/2018 để test mô hình đã chọn, tháng 7/2018 để phát lại như đơn mới. Tháng 3 và tháng 6 tạo thời gian chờ nhãn giữa các kỳ. Tại mỗi mốc, chỉ sử dụng kết quả giao đã xuất hiện. Báo độ phủ nhãn theo tháng đặt, đặc biệt ở cuối bộ dữ liệu. Bộ mã hóa, phép điền khuyết, trung vị và tỷ lệ lịch sử đều được fit trong tập train.

**Chọn ngưỡng theo sức xử lý của nhân viên.** Giả định nhóm vận hành có thể kiểm tra khoảng 10 trong 100 đơn. Trên validation, chọn ngưỡng xác suất phù hợp ngân sách đó, ghi lại số cảnh báo đúng, cảnh báo nhầm và đơn trễ bỏ sót. Khóa ngưỡng trước khi mở test. Khi chạy API, mỗi đơn dùng ngưỡng cố định này. Tỷ lệ cảnh báo thực tế sẽ thay đổi khi tập khách thay đổi.

**Điều kiện đưa vào phục vụ.** Mục tiêu thử nghiệm ban đầu là giảm MAE ít nhất 5% so với trung vị theo tuyến, tương đương khoảng **5,62 ngày** trên kỳ validation đã đo. Với cảnh báo, yêu cầu bắt được nhiều đơn trễ hơn cách xếp theo tỷ lệ trễ lịch sử ở cùng số lượt kiểm tra. So sánh thêm đơn nội bang, liên bang và tuyến ít mẫu, ghi số đơn của từng nhóm. Chốt các điều kiện trước kỳ test và báo kết quả một lần trên test. Nếu một đầu ra chỉ đạt chất lượng đối chứng, nhóm có thể phục vụ đối chứng cho đầu ra đó và ghi lại quyết định trong MLflow. Ngưỡng 5% và ngân sách 10% là lựa chọn cho bài tập.

## 5. Pipeline, API và phát hành

| Thành phần | Việc cần xây | Bằng chứng nghiệm thu |
|---|---|---|
| **DVC và Prefect** | Một flow nhận phiên bản dữ liệu và mốc chốt nhãn, sau đó kiểm tra schema, tạo đặc trưng, chia tập, train, đánh giá và đăng ký ứng viên. Retry cho lỗi đọc kho dữ liệu. Dừng và chỉ rõ cột lỗi nếu schema sai. | Từ cùng Git commit và phiên bản DVC, tái lập được số mẫu và kết quả đối chứng trong môi trường sạch. Chạy lại cùng đầu vào không tạo hai lần phát hành. [Prefect flows](https://docs.prefect.io/v3/concepts/flows) |
| **MLflow** | Ghi Git commit, phiên bản DVC, mốc chia tập, tham số, metrics và kết quả từng nhóm. Đóng gói hai bộ dự đoán, ngưỡng cảnh báo, phép biến đổi và schema thành một phiên bản phục vụ. Dùng alias `candidate` và `champion`. MLflow đã ngừng khuyến nghị các stage cũ như `Production`. | Từ một phản hồi API tìm được phiên bản cụ thể, run và dữ liệu gốc. Dùng SQLite cho metadata MLflow và volume cho artifacts ở bản demo một máy. [MLflow Model Registry](https://mlflow.org/docs/latest/ml/model-registry/workflow/) |
| **FastAPI và Streamlit** | `POST /v1/predict` nhận mã đơn, thời điểm đặt, ngày hẹn, địa chỉ ở cấp bang/tiền tố bưu chính và danh sách mặt hàng/người bán. Trả `eta_days`, `estimated_delivery_date`, `late_probability`, `late_alert`, `prediction_id`, `model_version`. Streamlit gọi API này và hiển thị ngày hẹn cạnh ETA. | Kiểm tra đơn hợp lệ, đơn nhiều người bán, mã bưu chính lạ và request sai kiểu. API chỉ báo sẵn sàng sau khi tải được phiên bản mô hình. Ghi khóa đơn, thời điểm, đặc trưng cần giám sát, đầu ra, độ trễ và phiên bản vào SQLite có volume riêng. |
| **Docker Compose và GitHub Actions** | Compose chạy API, UI, MLflow cùng các job train/monitor khi cần. Cung cấp một lệnh khởi tạo từ máy mới sau khi cấu hình DVC remote, bao gồm tạo hoặc tải mô hình đầu tiên. Trên pull request, Actions chạy pytest với dữ liệu mẫu, kiểm tra train/serve nhất quán và gọi thử API từ image vừa build. Khi tạo release, đẩy image gắn Git SHA để máy demo triển khai đúng bản. | Khởi động được bản demo từ máy sạch theo README. Khi phát hành, lưu cặp image và phiên bản model, nạp model, gọi thử một đơn và kiểm tra phiên bản trả về. Khi lỗi, khôi phục cặp trước, nạp lại dịch vụ và gọi lại đúng đơn đó. |

## 6. Giám sát, nhận nhãn và huấn luyện lại

1. **Phát lại đơn theo đồng hồ mô phỏng.** Với tháng 7 đã giữ riêng, gửi request theo thứ tự đặt hàng. Chỉ công bố sự kiện giao thực tế khi đồng hồ đi đến lúc giao. Nối sự kiện với dự đoán bằng mã đơn và lưu phiên bản mô hình đã phục vụ. Gửi lại cùng sự kiện phải cho cùng một bản ghi kết quả.
2. **Khi vừa có dự đoán**, theo dõi số request, tỷ lệ lỗi, độ trễ p95, tỷ lệ thiếu tọa độ và tỷ lệ cảnh báo. Dùng Evidently so sánh cửa sổ đơn mới với tập tham chiếu của mô hình đang chạy, tập trung vào bang nhận, khoảng cách, số ngày đến hạn và phân phối dự đoán. Xuất HTML và ghi kỳ so sánh, cỡ mẫu. Nếu ít đơn, gộp sang kỳ kế tiếp. [Evidently Data Drift](https://docs.evidentlyai.com/metrics/preset_data_drift)
3. **Khi nhãn về**, nhóm theo tuần đặt hàng và phiên bản model, hiển thị số đã có nhãn trên tổng đơn dự đoán rồi mới diễn giải MAE, precision và recall. Đơn giao nhanh có nhãn trước, nên một tuần mới có thể trông chính xác hơn thực tế. Theo dõi riêng đơn hủy và đơn quá hạn còn chờ kết quả.
4. **Khi có cảnh báo**, kiểm tra đường dữ liệu trước. Chẳng hạn, khoảng cách bỗng thiếu hàng loạt sau khi cập nhật bảng mã bưu chính thì sửa bảng tra và phát lại kiểm thử. Khi dữ liệu hợp lệ và sai số tăng qua hai cửa sổ đủ nhãn, chạy flow tạo ứng viên bằng dữ liệu mới đã chốt. So với bản đang phục vụ trên một kỳ thời gian mới dành riêng để đánh giá. Chỉ đổi alias và triển khai nếu ứng viên đạt tiêu chí chất lượng và vượt bài test API. Lưu lý do giữ hoặc thay phiên bản.

## Kịch bản nghiệm thu cuối

Khởi động hệ thống từ máy sạch và nhập một đơn qua Streamlit. Đối chiếu ETA, ngày hẹn và cờ cảnh báo trên giao diện với bản ghi dự đoán. Từ bản ghi đó, tìm đúng MLflow run và phiên bản dữ liệu DVC. Phát lại sự kiện giao để thấy sai số của chính đơn vừa nhập, sau đó diễn tập khôi phục bản phát hành trước và xác nhận phiên bản qua phản hồi API.
