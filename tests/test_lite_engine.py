"""The light engine end to end: validation, dedupe, features, scoring, idempotency and gold."""

import pyarrow.compute as pc

from lakehouse.config import CHARGEBACKS_TOPIC, PAYMENTS_TOPIC
from lakehouse.lite import LiteEngine, read_delta
from lakehouse.topics import FileTopic
from tests.conftest import payment, records


def silver(settings, name=PAYMENTS_TOPIC):
    return read_delta(settings.table("silver", name))


def by_id(table):
    return {row["event_id"]: row for row in table.to_pylist()}


def test_card_features(settings, model):
    engine = LiteEngine(settings, model)
    engine.process_payments(
        records(
            [
                payment("p1", 0, amount=10),
                payment("p2", 100, amount=20),
                payment("p3", 200, amount=30),
                payment("p4", 5000, amount=300),  # an hour and a half later
                payment("other", 150, card="card_2"),
            ]
        )
    )
    rows = by_id(silver(settings))
    assert [rows[i]["card_txn_count_10m"] for i in ("p1", "p2", "p3", "p4")] == [1, 2, 3, 1]
    assert [rows[i]["secs_since_prev_txn"] for i in ("p1", "p2", "p3", "p4")] == [None, 100, 100, 4800]
    assert rows["p3"]["card_amount_usd_1h"] == 60
    assert rows["p1"]["card_avg_amount_usd_7d"] is None  # nothing before it
    assert rows["p4"]["card_avg_amount_usd_7d"] == 20  # average of the earlier three, not itself
    assert rows["other"]["card_txn_count_10m"] == 1  # other cards do not leak in


def test_features_use_history_across_batches(settings, model):
    engine = LiteEngine(settings, model)
    engine.process_payments(records([payment("p1", 0), payment("p2", 100)]))
    engine.process_payments(records([payment("p3", 200)], start=10))
    assert by_id(silver(settings))["p3"]["card_txn_count_10m"] == 3


def test_bad_records_are_quarantined_with_a_reason(settings, model):
    engine = LiteEngine(settings, model)
    stats = engine.process_payments(
        records(
            [
                payment("ok", 0),
                payment("no_amount", 1, amount=...),
                payment("negative", 2, amount=-5),
                payment("fx", 3, currency="XXX"),
                payment("when", 4, event_ts="yesterday"),
                payment("channel", 5, channel="telepathy"),
                '{"event_id": "cut off',
            ]
        )
    )
    assert stats["new"] == 1 and stats["rejected"] == 6
    reasons = sorted(read_delta(settings.table("quarantine", PAYMENTS_TOPIC))["reject_reason"].to_pylist())
    assert reasons == [
        "bad_timestamp", "missing_amount", "non_positive_amount", "unknown_channel", "unknown_currency", "unparseable_json",
    ]  # fmt: skip


def test_duplicates_and_replays_do_not_create_second_copies(settings, model):
    engine = LiteEngine(settings, model)
    batch = records([payment("p1", 0), payment("p1", 0), payment("p2", 10)])
    first = engine.process_payments(batch)
    assert first["new"] == 2 and first["duplicates"] == 1
    replay = engine.process_payments(batch)  # e.g. a crash before the offset commit
    assert replay["new"] == 0
    assert silver(settings).num_rows == 2
    assert read_delta(settings.table("bronze", PAYMENTS_TOPIC)).num_rows == 6  # bronze keeps everything


def test_score_matches_the_model(settings, model):
    engine = LiteEngine(settings, model)
    engine.process_payments(records([payment("p1", 0, amount=40), payment("p2", 30, amount=900, country="GB")]))
    engine.con.execute("SELECT 1").fetchall()
    inputs = engine.con.sql("SELECT * FROM model_inputs ORDER BY event_id").to_arrow_table().to_pylist()
    expected = model.score_rows(inputs)
    rows = by_id(silver(settings))
    for row, score in zip(inputs, expected, strict=True):
        assert abs(rows[row["event_id"]]["fraud_score"] - score) < 1e-6
        assert rows[row["event_id"]]["is_flagged"] == (score >= model.threshold)


def test_full_run_and_restart(settings, model, small_dataset):
    for name in (PAYMENTS_TOPIC, CHARGEBACKS_TOPIC):
        FileTopic(settings.topics_dir, name).append(small_dataset.topic(name))
    engine = LiteEngine(settings, model)
    totals = engine.run(log=lambda _: None)

    payments = small_dataset.topic(PAYMENTS_TOPIC)
    assert read_delta(settings.table("bronze", PAYMENTS_TOPIC)).num_rows == len(payments)
    silver_rows = silver(settings)
    assert silver_rows.num_rows == totals["payments.new"]
    assert len(set(silver_rows["event_id"].to_pylist())) == silver_rows.num_rows
    # every valid generated payment made it, exactly once
    assert set(silver_rows["event_id"].to_pylist()) <= set(small_dataset.truth)
    assert totals["payments.new"] + totals["payments.rejected"] + totals["payments.duplicates"] == len(payments)

    # Restart from scratch (offsets lost): bronze gets a second copy, silver does not change.
    for f in (settings.checkpoints_dir / "lite").glob("*.json"):
        f.unlink()
    again = LiteEngine(settings, model).run(log=lambda _: None)
    assert again["payments.new"] == 0
    assert silver(settings).num_rows == silver_rows.num_rows

    perf = read_delta(settings.table("gold", "model_performance")).to_pylist()[0]
    alerts = read_delta(settings.table("gold", "fraud_alerts"))
    assert perf["scored_txns"] == silver_rows.num_rows
    assert perf["flagged"] == alerts.num_rows == pc.sum(silver_rows["is_flagged"]).as_py()
    assert perf["true_positives"] + perf["false_negatives"] == perf["fraud_claims"]
    merchant_daily = read_delta(settings.table("gold", "merchant_daily"))
    assert pc.sum(merchant_daily["txn_count"]).as_py() == silver_rows.num_rows
