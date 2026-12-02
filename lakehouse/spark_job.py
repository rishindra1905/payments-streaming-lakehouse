"""The Spark engine: Kafka -> Delta bronze -> silver (validated, deduped, scored) -> gold.

Four streaming queries, each with its own checkpoint:

    kafka payments     --append-->      bronze/payments      (raw records, exactly-once via checkpoint)
    kafka chargebacks  --append-->      bronze/chargebacks
    bronze/payments    --foreachBatch-> silver/payments      (+ quarantine/payments)
    bronze/chargebacks --foreachBatch-> silver/chargebacks   (+ quarantine/chargebacks)

Bronze keeps every record exactly as it arrived, so silver can always be rebuilt by replaying
bronze. Silver uses foreachBatch so each micro-batch can run the shared SQL (lakehouse/sql.py)
and MERGE on the business key; if Spark retries a batch, the MERGE makes the retry a no-op.

Gold is a separate batch job (`spark-gold`) that rebuilds the gold tables from silver on a timer.

The source can also be the file-based topics (`--source files`), which is how this job is tested
without a Kafka broker.
"""

from __future__ import annotations

import time
from pathlib import Path

from lakehouse import sql
from lakehouse.config import CHARGEBACKS_TOPIC, PAYMENTS_TOPIC, Settings
from lakehouse.model import FraudModel
from lakehouse.reference import currencies, merchants
from lakehouse.topics import SEGMENT_STRIDE

SPARK_KAFKA_PACKAGE = "org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.1"

PAYMENT_JSON_SCHEMA = (
    "event_id STRING, event_ts STRING, card_id STRING, card_country STRING, merchant_id STRING, mcc STRING, "
    "amount DOUBLE, currency STRING, country STRING, channel STRING, _corrupt_record STRING"
)
CHARGEBACK_JSON_SCHEMA = (
    "chargeback_id STRING, event_id STRING, card_id STRING, amount DOUBLE, currency STRING, "
    "reason_code STRING, chargeback_ts STRING, _corrupt_record STRING"
)


def build_spark(app_name: str = "payments-lakehouse", master: str | None = None):
    from delta import configure_spark_with_delta_pip
    from pyspark.sql import SparkSession

    builder = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "4")  # small data; the default 200 just adds overhead
        .config("spark.ui.showConsoleProgress", "false")
    )
    if master:
        builder = builder.master(master)
    spark = configure_spark_with_delta_pip(builder, extra_packages=[SPARK_KAFKA_PACKAGE]).getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def register_reference(spark) -> None:
    spark.createDataFrame(currencies()).createOrReplaceTempView("ref_currencies")
    spark.createDataFrame(merchants()).createOrReplaceTempView("ref_merchants")


def is_delta(spark, path: Path) -> bool:
    from delta.tables import DeltaTable

    return DeltaTable.isDeltaTable(spark, str(path))


def merge_insert_new(spark, df, path: Path, predicate: str, partition_by: str) -> None:
    """Insert rows whose key is not in the table yet. Re-running the same batch is a no-op."""
    from delta.tables import DeltaTable

    if not is_delta(spark, path):
        df.write.format("delta").partitionBy(partition_by).mode("append").save(str(path))
        return
    DeltaTable.forPath(spark, str(path)).alias("t").merge(df.alias("s"), predicate).whenNotMatchedInsertAll().execute()


class SparkPipeline:
    def __init__(self, settings: Settings, model: FraudModel, spark=None):
        self.s = settings
        self.model = model
        self.spark = spark or build_spark()
        self.scored_sql = sql.scored_payments(model.score_expression(), model.threshold, model.model_version)
        self.chk = settings.checkpoints_dir / "spark"

    # ---- sources -> bronze ---------------------------------------------------------------------

    def _source(self, topic: str, source: str):
        from pyspark.sql import functions as F

        if source == "kafka":
            raw = (
                self.spark.readStream.format("kafka")
                .option("kafka.bootstrap.servers", self.s.kafka_bootstrap)
                .option("subscribe", topic)
                .option("startingOffsets", "earliest")
                .option("maxOffsetsPerTrigger", self.s.max_records_per_batch)
                .load()
            )
            return raw.select(
                F.col("topic"),
                F.col("partition").cast("string").alias("source_partition"),
                F.col("offset").alias("source_offset"),
                F.col("timestamp").alias("kafka_ts"),
                F.col("value").cast("string").alias("raw_value"),
            )
        # File-based topics: one JSON record per line in data/topics/<topic>/segment-*.jsonl.
        # A file source has no per-line offsets; the segment number keeps files in order.
        raw = (
            self.spark.readStream.format("text")
            .option("maxFilesPerTrigger", 1)
            .option("pathGlobFilter", "segment-*.jsonl")
            .load(str(self.s.topics_dir / topic))
        )
        return raw.select(
            F.lit(topic).alias("topic"),
            F.col("_metadata.file_name").alias("source_partition"),
            (F.regexp_extract("_metadata.file_name", r"segment-(\d+)", 1).cast("long") * SEGMENT_STRIDE).alias("source_offset"),
            F.lit(None).cast("timestamp").alias("kafka_ts"),
            F.col("value").alias("raw_value"),
        )

    def start_bronze(self, topic: str, source: str, available_now: bool):
        from pyspark.sql import functions as F

        stream = self._source(topic, source).withColumn("ingested_at", F.current_timestamp())
        stream = stream.withColumn("ingest_date", F.to_date("ingested_at"))
        writer = (
            stream.writeStream.format("delta")
            .queryName(f"bronze_{topic}")
            .option("checkpointLocation", str(self.chk / f"bronze_{topic}"))
            .partitionBy("ingest_date")
        )
        writer = writer.trigger(availableNow=True) if available_now else writer.trigger(processingTime="10 seconds")
        return writer.start(str(self.s.table("bronze", topic)))

    # ---- bronze -> silver ----------------------------------------------------------------------

    def process_payments_batch(self, batch, batch_id: int) -> None:
        from pyspark.sql import functions as F

        spark = batch.sparkSession
        register_reference(spark)
        parsed = batch.select(
            "source_offset", "raw_value", F.from_json("raw_value", PAYMENT_JSON_SCHEMA).alias("j")
        ).select(
            "source_offset",
            "raw_value",
            (F.col("j").isNotNull() & F.col("j._corrupt_record").isNull()).alias("parse_ok"),
            *[F.col(f"j.{c}").alias(c) for c in ("event_id", "card_id", "card_country", "merchant_id", "mcc",
                                                 "amount", "currency", "country", "channel")],
            F.try_to_timestamp(F.col("j.event_ts")).alias("event_ts"),
        ).withColumn("event_epoch", F.unix_seconds("event_ts"))  # fmt: skip
        parsed.createOrReplaceTempView("parsed_payments")
        validated = spark.sql(sql.VALIDATE_PAYMENTS).persist()
        validated.createOrReplaceTempView("validated_payments")

        rejected = spark.sql(sql.REJECTED_PAYMENTS)
        rejected.write.format("delta").mode("append").save(str(self.s.table("quarantine", PAYMENTS_TOPIC)))

        silver = self.s.table("silver", PAYMENTS_TOPIC)
        batch_ids = validated.select("event_id").where("event_id IS NOT NULL").distinct()
        if is_delta(spark, silver):
            existing = spark.read.format("delta").load(str(silver)).select("event_id").join(batch_ids, "event_id", "left_semi")
        else:
            existing = spark.createDataFrame([], "event_id STRING")
        existing.createOrReplaceTempView("existing_ids")
        new = spark.sql(sql.NEW_PAYMENTS).persist()
        new.createOrReplaceTempView("new_payments")

        if new.limit(1).count():
            min_epoch = new.agg(F.min("event_epoch")).first()[0]
            if is_delta(spark, silver):
                history = (
                    spark.read.format("delta").load(str(silver))
                    .where(F.col("event_epoch") >= min_epoch - sql.LOOKBACK_SECONDS)
                    .select("event_id", "card_id", "amount_usd", "event_epoch")
                    .join(new.select("card_id").distinct(), "card_id", "left_semi")
                )  # fmt: skip
            else:
                history = spark.createDataFrame([], "event_id STRING, card_id STRING, amount_usd DOUBLE, event_epoch BIGINT")
            history.createOrReplaceTempView("history")
            spark.sql(sql.PAYMENT_FEATURES).createOrReplaceTempView("payment_features")
            spark.sql(sql.MODEL_INPUTS).createOrReplaceTempView("model_inputs")
            scored = spark.sql(self.scored_sql)
            merge_insert_new(spark, scored, silver, "t.event_id = s.event_id AND t.event_date = s.event_date", "event_date")
        new.unpersist()
        validated.unpersist()

    def process_chargebacks_batch(self, batch, batch_id: int) -> None:
        from pyspark.sql import functions as F

        spark = batch.sparkSession
        register_reference(spark)
        parsed = batch.select(
            "source_offset", "raw_value", F.from_json("raw_value", CHARGEBACK_JSON_SCHEMA).alias("j")
        ).select(
            "source_offset",
            "raw_value",
            (F.col("j").isNotNull() & F.col("j._corrupt_record").isNull()).alias("parse_ok"),
            *[F.col(f"j.{c}").alias(c) for c in ("chargeback_id", "event_id", "card_id", "amount", "currency",
                                                 "reason_code")],
            F.try_to_timestamp(F.col("j.chargeback_ts")).alias("chargeback_ts"),
        )  # fmt: skip
        parsed.createOrReplaceTempView("parsed_chargebacks")
        validated = spark.sql(sql.VALIDATE_CHARGEBACKS).persist()
        validated.createOrReplaceTempView("validated_chargebacks")
        spark.sql(sql.REJECTED_CHARGEBACKS).write.format("delta").mode("append").save(
            str(self.s.table("quarantine", CHARGEBACKS_TOPIC))
        )
        silver = self.s.table("silver", CHARGEBACKS_TOPIC)
        if is_delta(spark, silver):
            existing = spark.read.format("delta").load(str(silver)).select("chargeback_id")
        else:
            existing = spark.createDataFrame([], "chargeback_id STRING")
        existing.createOrReplaceTempView("existing_ids")
        merge_insert_new(spark, spark.sql(sql.NEW_CHARGEBACKS), silver, "t.chargeback_id = s.chargeback_id", "chargeback_date")
        validated.unpersist()

    def start_silver(self, topic: str, available_now: bool):
        handler = self.process_payments_batch if topic == PAYMENTS_TOPIC else self.process_chargebacks_batch
        writer = (
            self.spark.readStream.format("delta")
            .option("maxFilesPerTrigger", 50)
            .load(str(self.s.table("bronze", topic)))
            .writeStream.queryName(f"silver_{topic}")
            .foreachBatch(handler)
            .option("checkpointLocation", str(self.chk / f"silver_{topic}"))
        )
        writer = writer.trigger(availableNow=True) if available_now else writer.trigger(processingTime="10 seconds")
        return writer.start()

    # ---- run -----------------------------------------------------------------------------------

    def run(self, source: str = "kafka", available_now: bool = False) -> None:
        topics = [PAYMENTS_TOPIC, CHARGEBACKS_TOPIC]
        if available_now:
            # Process everything there is, then stop: bronze first, then silver from bronze.
            for query in [self.start_bronze(t, source, True) for t in topics]:
                query.awaitTermination()
            for query in [self.start_silver(t, True) for t in topics if is_delta(self.spark, self.s.table("bronze", t))]:
                query.awaitTermination()
            return
        bronze = [self.start_bronze(topic, source, False) for topic in topics]
        # Silver reads bronze, so start each silver query once its bronze table has a first commit
        # (chargebacks arrive days after payments, so their bronze table appears later).
        waiting = list(topics)
        while waiting:
            for topic in [t for t in waiting if is_delta(self.spark, self.s.table("bronze", t))]:
                self.start_silver(topic, False)
                waiting.remove(topic)
            for query in bronze:
                if not query.isActive:  # fail fast instead of waiting forever
                    raise RuntimeError(f"{query.name} stopped: {query.exception()}")
            if waiting:
                time.sleep(5)
        self.spark.streams.awaitAnyTermination()

    def build_gold(self) -> dict[str, int]:
        spark = self.spark
        silver = self.s.table("silver", PAYMENTS_TOPIC)
        if not is_delta(spark, silver):
            return {}
        register_reference(spark)
        spark.read.format("delta").load(str(silver)).createOrReplaceTempView("silver_payments")
        cb = self.s.table("silver", CHARGEBACKS_TOPIC)
        if is_delta(spark, cb):
            spark.read.format("delta").load(str(cb)).createOrReplaceTempView("silver_chargebacks")
        else:
            spark.createDataFrame([], "event_id STRING, is_fraud_claim BOOLEAN").createOrReplaceTempView("silver_chargebacks")
        counts = {}
        for name, query in sql.gold_tables(self.s.cost_ratio).items():
            df = spark.sql(query)
            df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(str(self.s.table("gold", name)))
            counts[name] = spark.read.format("delta").load(str(self.s.table("gold", name))).count()
        return counts


def warmup() -> None:
    """Start and stop a Spark session so the Delta and Kafka jars are downloaded (used in the Docker build)."""
    spark = build_spark("warmup", master="local[1]")
    spark.range(1).count()
    spark.stop()
