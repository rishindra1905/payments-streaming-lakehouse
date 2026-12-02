"""Build the training set with the pipeline's own SQL, then train and save the fraud model.

Training data comes from a separate generator run (different seed and a longer timeline than the
demo stream), so the demo scores payments the model has never seen. Labels are fraud chargebacks,
the same labels the gold layer uses to monitor the model, not the generator's ground truth.
"""

from __future__ import annotations

import duckdb
import pyarrow as pa

from lakehouse import sql
from lakehouse.config import CHARGEBACKS_TOPIC, PAYMENTS_TOPIC
from lakehouse.generator import generate
from lakehouse.lite import parse_chargebacks, parse_payments
from lakehouse.model import FraudModel, train
from lakehouse.reference import currencies, merchants


def training_frame(dataset):
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'").fetchall()
    con.register("ref_currencies", pa.Table.from_pylist(currencies()))
    con.register("ref_merchants", pa.Table.from_pylist(merchants()))
    con.register("parsed_payments", parse_payments([("", i, v) for i, v in enumerate(dataset.topic(PAYMENTS_TOPIC))]))
    con.register("parsed_chargebacks", parse_chargebacks([("", i, v) for i, v in enumerate(dataset.topic(CHARGEBACKS_TOPIC))]))
    con.register("existing_ids", pa.table({"event_id": pa.array([], pa.string())}))
    con.register(
        "history",
        pa.table({"event_id": pa.array([], pa.string()), "card_id": pa.array([], pa.string()),
                  "amount_usd": pa.array([], pa.float64()), "event_epoch": pa.array([], pa.int64())}),
    )  # fmt: skip
    for name, query in [
        ("validated_payments", sql.VALIDATE_PAYMENTS),
        ("new_payments", sql.NEW_PAYMENTS),
        ("payment_features", sql.PAYMENT_FEATURES),
        ("model_inputs", sql.MODEL_INPUTS),
        ("validated_chargebacks", sql.VALIDATE_CHARGEBACKS),
    ]:
        con.execute(f"CREATE TEMP TABLE {name} AS {query}").fetchall()
    return con.sql(
        """
        SELECT m.*, CASE WHEN f.event_id IS NOT NULL THEN 1 ELSE 0 END AS label
        FROM model_inputs m
        LEFT JOIN (
            SELECT DISTINCT event_id FROM validated_chargebacks
            WHERE reject_reason IS NULL AND reason_code LIKE '10.%'
        ) f ON m.event_id = f.event_id
        """
    ).df()


def train_and_save(path, seed: int = 1, n_payments: int = 80_000, n_cards: int = 6_000, days: int = 21,
                   cost_ratio: float = 10.0) -> FraudModel:  # fmt: skip
    dataset = generate(n_payments=n_payments, n_cards=n_cards, days=days, seed=seed)
    model = train(training_frame(dataset), cost_ratio=cost_ratio)
    model.metrics["training_data"] = {"generator_seed": seed, "payments": n_payments, "cards": n_cards, "days": days}
    model.save(path)
    return model
