# Big Data Streaming ABSA with Automated Model Retraining in Airflow

## Phát biểu bài toán

1. Xây dựng hệ thống ABSA trong môi trường Big Data Streaming, sử dụng Kafka – Spark Structured Streaming – Airflow – PostgreSQL – Streamlit.

2. Hệ thống phải có khả năng:

- Xử lý dữ liệu bình luận theo thời gian thực thông qua Kafka và Spark Structured Streaming.
- Áp dụng mô hình ABSA đã huấn luyện sẵn (best_absa_hardshare.pt) để gán nhãn cảm xúc cho từng bình luận và lưu kết quả vào cơ sở dữ liệu PostgreSQL.
- Hiển thị kết quả phân tích trên dashboard (Streamlit/Flask/...)
- Bổ sung pipeline tự động huấn luyện và cập nhật mô hình định kỳ, được điều phối bởi Apache Airflow.
- Pipeline huấn luyện phải có bước đánh giá mô hình mới và chỉ cập nhật mô hình đang sử dụng nếu kết quả tốt hơn.
- Đảm bảo pipeline streaming và retraining hoạt động đồng bộ, mô hình mới được áp dụng tự động trong pipeline streaming sau khi cập nhật.

## Tổng quan hệ thống

Hệ thống được chia thành 2 luồng xử lý chính, được container hóa toàn bộ bằng Docker:

1. **Streaming Pipeline (Xử lý thời gian thực):**
   - **Data Source:** `Producer` đọc dữ liệu review và đẩy vào **Kafka**.
   - **Processing:** **Spark Structured Streaming** đọc từ Kafka, sử dụng mô hình Deep Learning (XLM-RoBERTa) để phân tích cảm xúc (ABSA).
   - **Storage:** Kết quả được ghi xuống **PostgreSQL**.
   - **Dashboard:** **Streamlit** truy vấn DB và hiển thị biểu đồ thời gian thực.

2. **MLOps Pipeline (Tự động huấn luyện):**
   - **Orchestrator:** **Apache Airflow** điều phối các tác vụ.
   - **Retraining:** Định kỳ lấy dữ liệu từ DB để huấn luyện lại mô hình.
   - **Deployment:** Tự động đánh giá và cập nhật mô hình nóng (hot-swap) cho Spark Consumer nếu hiệu suất tốt hơn.

## Các bước triển khai

1. Khởi động hệ thống

`docker compose build --no-cache && docker compose up -d`

2. Kiểm tra hệ thống

`docker compose ps`

3. Access hệ thống

- Airflow: <http://localhost:8080> (User/Pass: admin/admin)
- Streamlit Dashboard: <http://localhost:8501>

4. Vận hành

- Truy cập giao diện Airflow.
- Kích hoạt và chạy DAG `absa_streaming_lifecycle_demo`.
- Thao tác này sẽ tự động khởi động Producer (gửi dữ liệu) và Consumer (xử lý & lưu vào DB).
- Theo dõi dashboard Streamlit để xem kết quả theo thời gian thực!

## Kết quả

### Yêu cầu: Xử lý dữ liệu bình luận theo thời gian thực thông qua Kafka và Spark Structured Streaming

**Triển khai:**

- **Kafka Producer**: Đọc dữ liệu từ file CSV (`test_data.csv`) và gửi từng dòng dưới dạng JSON message vào topic `absa-reviews` với độ trễ giả lập.
- **Spark Structured Streaming**: Consumer (`consumer_postgres_streaming.py`) đăng ký lắng nghe topic `absa-reviews`, đọc dữ liệu theo micro-batch.
- **Cấu hình**: Sử dụng `spark-sql-kafka-0-10` để tích hợp, hỗ trợ checkpointing để đảm bảo tính chịu lỗi (fault-tolerance).

**Bằng chứng:**

- Producer gửi thành công các bản ghi (log: `Sent → {"id": ..., "review": ...}`).
- Spark Consumer nhận diện schema JSON, giải mã dữ liệu tiếng Việt (UTF-8) và hiển thị log xử lý từng batch (`[Batch X] Nhận Y dòng...`).
- Hệ thống hoạt động ổn định với dữ liệu streaming liên tục.

![Minh hoạ cho Airflow pipeline](image-1.png)

### Yêu cầu: Áp dụng mô hình ABSA đã huấn luyện sẵn (best_absa_hardshare.pt) để gán nhãn cảm xúc cho từng bình luận và lưu kết quả vào cơ sở dữ liệu PostgreSQL

**Triển khai:**

- **Mô hình**: Sử dụng mô hình Deep Learning `XLM-RoBERTa` đã được fine-tune cho bài toán ABSA (Aspect-Based Sentiment Analysis).
- **Inference**: Tích hợp mô hình vào Spark thông qua **Pandas UDF** (`absa_infer_udf`) để tận dụng khả năng xử lý song song của Spark.
- **Lưu trữ**: Kết quả dự đoán (8 khía cạnh x 3 nhãn cảm xúc) được ghi vào bảng `absa_results` trong PostgreSQL thông qua JDBC driver.

**Bằng chứng:**

- Log Consumer hiển thị quá trình load model thành công: `✅ Model loaded successfully!`.
- Dữ liệu trong PostgreSQL chứa đầy đủ các trường thông tin: `ReviewText` và các cột khía cạnh (`Price`, `Quality`, `Service`...) với nhãn cảm xúc (`POS`, `NEG`, `NEU`).
- Xử lý thành công các trường hợp ngoại lệ và lỗi kết nối DB.

### Yêu cầu: Hiển thị kết quả phân tích trên dashboard (Streamlit/Flask/...)

**Triển khai:**

- **Công nghệ**: Sử dụng **Streamlit** để xây dựng dashboard tương tác thời gian thực.
- **Kết nối**: Dashboard kết nối trực tiếp đến PostgreSQL để truy vấn dữ liệu mới nhất.
- **Tính năng**:
  - Tự động làm mới (Auto-refresh) mỗi 5 giây.
  - Hiển thị bảng dữ liệu chi tiết (`st.dataframe`).
  - Biểu đồ trực quan hóa: Biểu đồ cột (Bar Chart) thống kê cảm xúc theo khía cạnh và Biểu đồ tròn (Pie Chart) tổng quan tỉ lệ cảm xúc.

**Bằng chứng:**

- Dashboard truy cập được tại `http://localhost:8501`.
- Dữ liệu trên dashboard cập nhật đồng bộ với quá trình xử lý của Spark Consumer.
- Biểu đồ hiển thị rõ ràng xu hướng cảm xúc của khách hàng.

![Minh hoạ cho Dashboard](image.png)

### Yêu cầu: Bổ sung pipeline tự động huấn luyện và cập nhật mô hình định kỳ, được điều phối bởi Apache Airflow

**Triển khai:**

- **DAG**: `absa_model_retraining` được thiết lập để chạy định kỳ (ví dụ: hàng tuần).
- **Quy trình**:
    1. **Check Data**: Kiểm tra số lượng dữ liệu mới trong DB có đủ điều kiện huấn luyện không.
    2. **Train**: Kích hoạt script `train_absa_model.py` để huấn luyện lại mô hình trên dữ liệu mới.
    3. **Evaluate**: Đánh giá hiệu năng mô hình mới so với mô hình hiện tại.
    4. **Promote**: Nếu tốt hơn, thay thế mô hình production.

**Bằng chứng:**

- DAG hiển thị đầy đủ các task trên Airflow UI.
- Task `check_training_data` hoạt động chính xác, query số lượng bản ghi từ PostgreSQL.
- Quá trình huấn luyện diễn ra tự động và tạo ra file model mới (`absa_model_new.pt`).

### Yêu cầu: Pipeline huấn luyện phải có bước đánh giá mô hình mới và chỉ cập nhật mô hình đang sử dụng nếu kết quả tốt hơn

**Triển khai:**

- **Script**: `evaluate_model.py` thực hiện so sánh hai mô hình dựa trên metrics (Accuracy, F1-Score) trên tập validation set.
- **Logic**: Chỉ khi mô hình mới có chỉ số vượt trội (ví dụ: F1-score tăng > 0.5%), script mới trả về mã thành công (exit code 0) để Airflow tiếp tục task `promote_model`.
- **An toàn**: Nếu mô hình mới kém hơn, quy trình dừng lại, giữ nguyên mô hình cũ để đảm bảo chất lượng hệ thống.

**Bằng chứng:**

- Log của task `evaluate_and_compare` hiển thị bảng so sánh chi tiết giữa "Current Model" và "New Model".
- Quyết định "Promote" hoặc "Keep" được đưa ra dựa trên số liệu thực tế.

### Yêu cầu: Đảm bảo pipeline streaming và retraining hoạt động đồng bộ, mô hình mới được áp dụng tự động trong pipeline streaming sau khi cập nhật

**Triển khai:**

- **Cơ chế Hot-Swap**: Sử dụng file tín hiệu (signal file) `.model_updated`.
- **Retraining Pipeline**: Khi promote model thành công, tạo file `.model_updated` đánh dấu thời điểm cập nhật.
- **Streaming Pipeline**: Trong mỗi micro-batch, Consumer kiểm tra sự tồn tại của file này. Nếu phát hiện, Consumer tự động reload weights của mô hình mới vào bộ nhớ mà không cần khởi động lại Spark job.

**Bằng chứng:**

- Log Consumer ghi nhận sự kiện: `🔄 Detected model update signal. Reloading model...` sau khi pipeline retraining hoàn tất.
- Mô hình mới được áp dụng ngay lập tức cho các batch dữ liệu tiếp theo.
