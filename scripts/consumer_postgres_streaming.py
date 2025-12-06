# SE363 – Phát triển ứng dụng trên nền tảng dữ liệu lớn
# Khoa Công nghệ Phần mềm – Trường Đại học Công nghệ Thông tin, ĐHQG-HCM
# HopDT – Faculty of Software Engineering, University of Information Technology (FSE-UIT)

# consumer_postgres_streaming.py
# ======================================
# Consumer đọc dữ liệu từ Kafka topic "absa-reviews"
# → chạy inference mô hình ABSA (.pt)
# → ghi kết quả vào PostgreSQL
# → Airflow sẽ giám sát và khởi động lại khi job bị dừng.

from pyspark.sql import SparkSession, functions as F, types as T
from pyspark.sql.functions import pandas_udf, from_json, col
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as tF
from transformers import AutoTokenizer, AutoModel
import random
import time
import os
import sys
import json

# === 1. Spark session với Kafka connector ===
scala_version = "2.12"
spark_version = "3.5.1"

spark = (
    SparkSession.builder
    .appName("Kafka_ABSA_Postgres")
    .config("spark.jars.packages",
            f"org.apache.spark:spark-sql-kafka-0-10_{scala_version}:{spark_version},"
            "org.postgresql:postgresql:42.6.0,"
            "org.apache.kafka:kafka-clients:3.6.1")
    .config("spark.sql.streaming.checkpointLocation", "/opt/airflow/checkpoints/absa_streaming_checkpoint")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

# === 2. Đọc dữ liệu streaming từ Kafka ===
df_stream = (
    spark.readStream
    .format("kafka")
    .option("kafka.bootstrap.servers", "kafka:9092")
    .option("subscribe", "absa-reviews")
    .option("startingOffsets", "earliest")
    .option("maxOffsetsPerTrigger", 10)
    .load()
)

df_text = df_stream.selectExpr("CAST(value AS STRING) as Review")

# === 3. Định nghĩa mô hình ABSA ===
ASPECTS = ["Price", "Shipping", "Outlook", "Quality",
           "Size", "Shop_Service", "General", "Others"]
MODEL_NAME = "xlm-roberta-base"
MODEL_PATH = "/opt/airflow/models/best_absa_hardshare.pt"
MODEL_UPDATE_SIGNAL = "/opt/airflow/models/.model_updated"
MAX_LEN = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_model, _tokenizer = None, None
_last_model_load_time = 0


class ABSAModel(nn.Module):
    def __init__(self, model_name=MODEL_NAME, num_aspects=len(ASPECTS)):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        H = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.head_m = nn.Linear(H, num_aspects)
        self.head_s = nn.Linear(H, num_aspects * 3)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        h_cls = self.dropout(out.last_hidden_state[:, 0, :])
        return self.head_m(h_cls), self.head_s(h_cls).view(-1, len(ASPECTS), 3)


@pandas_udf(T.ArrayType(T.FloatType()))
def absa_infer_udf(texts: pd.Series) -> pd.Series:
    import torch
    import torch.nn as nn
    import torch.nn.functional as tF
    from transformers import AutoTokenizer, AutoModel
    import os
    import time
    
    global _model, _tokenizer, _last_model_load_time

    # Check if model needs to be reloaded
    current_time = time.time()
    should_reload = False

    if _model is None:
        should_reload = True
    elif os.path.exists(MODEL_UPDATE_SIGNAL):
        # Check if signal file is newer than last load
        signal_time = os.path.getmtime(MODEL_UPDATE_SIGNAL)
        if signal_time > _last_model_load_time:
            should_reload = True
            print(f"🔄 Detected model update signal. Reloading model...")

    if should_reload:
        print(f"📥 Loading model from {MODEL_PATH}")
        try:
            # Force CPU to avoid potential CUDA initialization crashes in Docker
            device_to_use = "cpu" 
            print(f"   - Device: {device_to_use}")
            
            print(f"   - Loading tokenizer: {MODEL_NAME}")
            _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
            
            print(f"   - Initializing model structure")
            _model = ABSAModel()
            
            print(f"   - Loading state dict from {MODEL_PATH}")
            state_dict = torch.load(MODEL_PATH, map_location=device_to_use)
            _model.load_state_dict(state_dict)
            
            print(f"   - Moving to device and eval mode")
            _model.to(device_to_use).eval()
            
            _last_model_load_time = current_time
            print(f"✅ Model loaded successfully!")

            # Remove signal file
            if os.path.exists(MODEL_UPDATE_SIGNAL):
                os.remove(MODEL_UPDATE_SIGNAL)
                print(f"✅ Signal file removed.")
                
        except Exception as e:
            print(f"❌ CRITICAL ERROR during model loading: {e}")
            import traceback
            traceback.print_exc()
            # We re-raise to ensure Spark knows it failed, 
            # but printing above helps capture it in logs before worker death.
            raise e

    results = []
    for t in texts:
        enc = _tokenizer(t, truncation=True, padding="max_length",
                         max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            logits_m, logits_s = _model(
                enc["input_ids"], enc["attention_mask"])
            p_m = torch.sigmoid(logits_m)[0].cpu().numpy().tolist()
            p_s = tF.softmax(
                logits_s, dim=-1)[0].cpu().numpy().flatten().tolist()
        results.append(p_m + p_s)
    return pd.Series(results)


df_pred = df_text.withColumn("predictions", absa_infer_udf(F.col("Review")))

# === 4. Giải mã kết quả ra nhãn POS/NEG/NEU ===


@pandas_udf("string")
def decode_sentiment(preds: pd.Series) -> pd.Series:
    SENTIMENTS = ["POS", "NEU", "NEG"]
    res = []
    for p in preds:
        if not p:
            res.append("?")
            continue
        p = list(p)
        p_m, p_s = p[:len(ASPECTS)], p[len(ASPECTS):]
        decoded = []
        for i, asp in enumerate(ASPECTS):
            triplet = p_s[i*3:(i+1)*3]
            s = SENTIMENTS[int(max(range(3), key=lambda j: triplet[j]))]
            decoded.append(f"{asp}:{s}")
        res.append(", ".join(decoded))
    return pd.Series(res)


df_final = df_pred.withColumn(
    "decoded", decode_sentiment(F.col("predictions")))
for asp in ASPECTS:
    df_final = df_final.withColumn(
        asp, F.regexp_extract("decoded", f"{asp}:(\\w+)", 1))

# === Giải mã Review JSON thành text tiếng Việt trước khi stream ===
review_schema = T.StructType([
    T.StructField("id", T.StringType()),
    T.StructField("review", T.StringType())
])
df_final = df_final.withColumn("ReviewText", from_json(
    col("Review"), review_schema).getField("review"))

# === 5. Ghi kết quả vào PostgreSQL (chuẩn UTF-8, log đầy đủ, xử lý lỗi an toàn) ===

# === 5. Ghi kết quả vào PostgreSQL (chuẩn UTF-8, log đầy đủ) ===

# Counter to track total processed records
total_processed = 0
MAX_RECORDS = 30
should_stop = False

def write_to_postgres(batch_df, batch_id):
    global total_processed, should_stop
    
    sys.stdout.reconfigure(encoding='utf-8')
    total_rows = batch_df.count()

    if total_rows == 0:
        print(f"[Batch {batch_id}] ⚠️ Không có dữ liệu mới.")
        return

    preview = batch_df.select(
        "ReviewText", *ASPECTS).limit(5).toPandas().to_dict(orient="records")
    print(f"\n[Batch {batch_id}] Nhận {total_rows} dòng, hiển thị 5 dòng đầu:")
    print(json.dumps(preview, ensure_ascii=False, indent=2))
    
    # Check if we've already processed enough records
    if total_processed >= MAX_RECORDS:
        print(f"\n✅ Đã xử lý đủ {MAX_RECORDS} bản ghi. Bỏ qua batch này.")
        should_stop = True
        return

    try:
        (batch_df
            .select("ReviewText", *ASPECTS)
            .write
            .format("jdbc")
            .option("url", "jdbc:postgresql://postgres:5432/airflow")
            .option("dbtable", "absa_results")
            .option("user", "airflow")
            .option("password", "airflow")
            .option("driver", "org.postgresql.Driver")
            .option("charset", "utf8")
            .mode("append")
            .save()
         )
        print(
            f"[Batch {batch_id}] ✅ Ghi PostgreSQL thành công ({total_rows} dòng).")
        subset = batch_df.select(
            "ReviewText", *ASPECTS).limit(3).toPandas().to_dict(orient="records")
        print(f"[Batch {batch_id}] Dữ liệu đã ghi (mẫu):")
        print(json.dumps(subset, ensure_ascii=False, indent=2))
        
        total_processed += total_rows
        if total_processed >= MAX_RECORDS:
            should_stop = True

    except Exception as e:
        print(
            f"[Batch {batch_id}] ⚠️ Không thể ghi vào PostgreSQL, ghi log ra console thay thế.")
        print(f"Lỗi: {str(e)}")
        subset = batch_df.select(
            "ReviewText", *ASPECTS).limit(5).toPandas().to_dict(orient="records")
        print(json.dumps(subset, ensure_ascii=False, indent=2))


# === 6. Bắt đầu stream ===
query = (
    df_final.writeStream
    .foreachBatch(write_to_postgres)
    .outputMode("append")
    .trigger(processingTime="5 seconds")
    .start()
)

print("🚀 Streaming job started — đang lắng nghe dữ liệu từ Kafka...")

try:
    while not should_stop:
        time.sleep(1)
        if query.lastProgress:
             pass # Optional: print progress
    
    print(f"\n🛑 Đã xử lý đủ {MAX_RECORDS} bản ghi. Dừng streaming job...")
    query.stop()
except KeyboardInterrupt:
    print("\n⚠️ Nhận tín hiệu dừng (Ctrl+C)...")
    query.stop()
