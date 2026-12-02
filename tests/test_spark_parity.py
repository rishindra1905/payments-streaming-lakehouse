"""The Spark job and the light engine must produce the same lake from the same input.

Skipped unless pyspark, delta-spark and Java are installed (CI installs them in its own job).
"""

import shutil
from collections import Counter
from dataclasses import replace

import pytest

from lakehouse.config import CHARGEBACKS_TOPIC, PAYMENTS_TOPIC
from lakehouse.lite import LiteEngine, read_delta
from lakehouse.topics import FileTopic
from tests.conftest import payment

pytest.importorskip("pyspark")
pytest.importorskip("delta")
if not shutil.which("java"):
    pytest.skip("Java is not installed", allow_module_level=True)

pytestmark = pytest.mark.spark


@pytest.fixture(scope="module")
def spark():
    from lakehouse.spark_job import build_spark

    session = build_spark("tests", master="local[2]")
    yield session
    session.stop()


def write_topics(settings, dataset, extra_payments=()):
    # One segment per topic, so both engines see each topic as a single batch.
    FileTopic(settings.topics_dir, PAYMENTS_TOPIC).append(dataset.topic(PAYMENTS_TOPIC) + list(extra_payments))
    FileTopic(settings.topics_dir, CHARGEBACKS_TOPIC).append(dataset.topic(CHARGEBACKS_TOPIC))


def test_spark_and_lite_build_the_same_lake(spark, settings, model, small_dataset, tmp_path):
    from lakehouse.spark_job import SparkPipeline

    odd = [payment("odd_1", 0, channel="telepathy"), payment("odd_2", 1, event_ts="soon"), "[1, 2, 3]"]
    lite_settings = replace(settings, data_dir=tmp_path / "lite", max_records_per_batch=100_000)
    spark_settings = replace(settings, data_dir=tmp_path / "spark")
    for s in (lite_settings, spark_settings):
        write_topics(s, small_dataset, odd)

    LiteEngine(lite_settings, model).run(log=lambda _: None)
    pipeline = SparkPipeline(spark_settings, model, spark=spark)
    pipeline.run(source="files", available_now=True)
    pipeline.build_gold()

    def table(s, layer, name):
        return read_delta(s.table(layer, name))

    # Same rows rejected, for the same reasons.
    lite_q = Counter(table(lite_settings, "quarantine", PAYMENTS_TOPIC)["reject_reason"].to_pylist())
    spark_q = Counter(table(spark_settings, "quarantine", PAYMENTS_TOPIC)["reject_reason"].to_pylist())
    assert lite_q == spark_q and lite_q["unknown_channel"] >= 1 and lite_q["unparseable_json"] >= 1

    # Same silver rows, same columns, same features and scores.
    lite_rows = {r["event_id"]: r for r in table(lite_settings, "silver", PAYMENTS_TOPIC).to_pylist()}
    spark_silver = table(spark_settings, "silver", PAYMENTS_TOPIC)
    spark_rows = {r["event_id"]: r for r in spark_silver.to_pylist()}
    assert lite_rows.keys() == spark_rows.keys()
    assert spark_silver.column_names == table(lite_settings, "silver", PAYMENTS_TOPIC).column_names
    for event_id, lite in lite_rows.items():
        other = spark_rows[event_id]
        for column in ("event_ts", "event_date", "card_txn_count_10m", "secs_since_prev_txn", "is_flagged", "mcc"):
            assert lite[column] == other[column], (event_id, column)
        for column in ("amount_usd", "card_amount_usd_1h", "card_avg_amount_usd_7d"):
            if lite[column] is None:
                assert other[column] is None
            else:
                assert abs(lite[column] - other[column]) <= 0.011, (event_id, column)  # rounding mode
        assert abs(lite["fraud_score"] - other["fraud_score"]) < 2e-6

    # Same gold.
    for name, key in (("model_performance", "model_version"), ("payments_hourly", "event_hour")):
        lite_gold = sorted(table(lite_settings, "gold", name).to_pylist(), key=lambda r: r[key])
        spark_gold = sorted(table(spark_settings, "gold", name).to_pylist(), key=lambda r: r[key])
        assert len(lite_gold) == len(spark_gold)
        for a, b in zip(lite_gold, spark_gold, strict=True):
            assert a.keys() == b.keys()
            for column in a:
                if isinstance(a[column], float):
                    assert abs(a[column] - b[column]) < 0.05, (name, column)
                else:
                    assert a[column] == b[column], (name, column)


def test_spark_replay_does_not_duplicate_silver(spark, settings, model, small_dataset):
    from lakehouse.spark_job import SparkPipeline

    write_topics(settings, small_dataset)
    pipeline = SparkPipeline(settings, model, spark=spark)
    pipeline.run(source="files", available_now=True)
    first = read_delta(settings.table("silver", PAYMENTS_TOPIC)).num_rows
    # The same events arrive again (a producer replaying the topic).
    FileTopic(settings.topics_dir, PAYMENTS_TOPIC).append(small_dataset.topic(PAYMENTS_TOPIC))
    pipeline.run(source="files", available_now=True)
    assert read_delta(settings.table("silver", PAYMENTS_TOPIC)).num_rows == first
    assert read_delta(settings.table("bronze", PAYMENTS_TOPIC)).num_rows == 2 * len(small_dataset.topic(PAYMENTS_TOPIC))
