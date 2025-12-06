# ================================
# Stage 1: Builder
# ================================
FROM apache/airflow:2.9.0 AS builder

USER root

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    make \
    libpq-dev \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

USER airflow

# Install Python dependencies
COPY base/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# ================================
# Stage 2: Runtime
# ================================
FROM apache/airflow:2.9.0

USER root

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-17-jre-headless \
    procps \
    libpq5 \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Java environment
ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PATH="${JAVA_HOME}/bin:${PATH}"

USER airflow

# Copy installed packages from builder
COPY --chown=airflow:0 --from=builder /home/airflow/.local /home/airflow/.local

# Fix Kafka vendor compatibility
RUN sed -i "s|from kafka.vendor.six.moves import range|from six.moves import range|" \
    /home/airflow/.local/lib/python3.*/site-packages/kafka/codec.py 2>/dev/null || true

# Prepare directories
RUN mkdir -p /opt/airflow/hf_cache /opt/airflow/checkpoints /opt/airflow/models

# Copy project code
COPY --chown=airflow:0 . /opt/airflow/projects/absa_streaming
COPY --chown=airflow:0 dags /opt/airflow/dags

# Ensure PATH includes user site-packages
ENV PATH="/home/airflow/.local/bin:${PATH}"
