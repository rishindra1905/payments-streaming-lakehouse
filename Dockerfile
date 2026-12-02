# One image for the producer, the Spark streaming job and the gold job.
FROM python:3.12-slim-bookworm

# Spark runs on the JVM.
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-spark.txt ./
RUN pip install --no-cache-dir -r requirements-spark.txt

COPY lakehouse/ lakehouse/
COPY config/ config/
COPY models/ models/

# Download the Delta Lake and Kafka connector jars at build time, not on every start.
RUN python -m lakehouse spark-warmup

ENV LAKEHOUSE_DATA_DIR=/app/data
