"""The light engine: the same pipeline as the Spark job, on DuckDB and delta-rs.

No Java, no Docker, no cluster, so it runs on Windows, in CI and in a cloud sandbox. It reads the
file-based topics (lakehouse/topics.py) in micro-batches, runs the shared SQL (lakehouse/sql.py) on
DuckDB and writes real Delta tables with the `deltalake` package. Spark can read those tables.

Delivery guarantees, the same as the Spark job:
- bronze is append-only and at-least-once (a crash before the offset commit means the batch is
  appended again on restart);
- silver is effectively-once: rows are MERGEd on their key and duplicates are dropped, so replays,
  producer retries and restarts never create a second copy.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
from deltalake import DeltaTable, write_deltalake

from lakehouse import sql
from lakehouse.config import CHARGEBACKS_TOPIC, PAYMENTS_TOPIC, Settings
from lakehouse.model import FraudModel
from lakehouse.reference import currencies, merchants
from lakehouse.topics import CheckpointStore, FileTopic

BRONZE_SCHEMA = pa.schema(
    [
        ("topic", pa.string()),
        ("source_partition", pa.string()),
        ("source_offset", pa.int64()),
        ("kafka_ts", pa.timestamp("us", tz="UTC")),
        ("raw_value", pa.string()),
        ("ingested_at", pa.timestamp("us", tz="UTC")),
        ("ingest_date", pa.date32()),
    ]
)
TS = pa.timestamp("us", tz="UTC")
PAYMENT_FIELDS = {
    "event_id": str, "event_ts": str, "card_id": str, "card_country": str, "merchant_id": str,
    "mcc": str, "amount": float, "currency": str, "country": str, "channel": str,
}  # fmt: skip
CHARGEBACK_FIELDS = {
    "chargeback_id": str, "event_id": str, "card_id": str, "amount": float, "currency": str,
    "reason_code": str, "chargeback_ts": str,
}  # fmt: skip


def parse_ts(value) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)


def parse_json(raw: str, fields: dict[str, type]) -> tuple[bool, dict]:
    """Parse one record the way Spark's from_json does in PERMISSIVE mode: a record that is not a
    JSON object, or has a field of the wrong type, is marked as not parsed."""
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return False, {}
    if not isinstance(obj, dict):
        return False, {}
    out = {}
    for name, kind in fields.items():
        value = obj.get(name)
        if value is None:
            out[name] = None
        elif kind is float:
            if isinstance(value, bool) or not isinstance(value, int | float):
                return False, {}
            out[name] = float(value)
        else:
            out[name] = value if isinstance(value, str) else json.dumps(value)
    return True, out


def parse_payments(records: list[tuple[str, int, str]]) -> pa.Table:
    rows = []
    for _, offset, raw in records:
        ok, obj = parse_json(raw, PAYMENT_FIELDS)
        ts = parse_ts(obj.get("event_ts"))
        rows.append(
            {
                "source_offset": offset,
                "raw_value": raw,
                "parse_ok": ok,
                **{k: obj.get(k) for k in PAYMENT_FIELDS if k != "event_ts"},
                "event_ts": ts,
                "event_epoch": int(ts.timestamp() // 1) if ts else None,
            }
        )
    schema = pa.schema(
        [("source_offset", pa.int64()), ("raw_value", pa.string()), ("parse_ok", pa.bool_())]
        + [(k, pa.float64() if k == "amount" else pa.string()) for k in PAYMENT_FIELDS if k != "event_ts"]
        + [("event_ts", TS), ("event_epoch", pa.int64())]
    )
    return pa.Table.from_pylist(rows, schema=schema)


def parse_chargebacks(records: list[tuple[str, int, str]]) -> pa.Table:
    rows = []
    for _, offset, raw in records:
        ok, obj = parse_json(raw, CHARGEBACK_FIELDS)
        rows.append(
            {
                "source_offset": offset,
                "raw_value": raw,
                "parse_ok": ok,
                **{k: obj.get(k) for k in CHARGEBACK_FIELDS if k != "chargeback_ts"},
                "chargeback_ts": parse_ts(obj.get("chargeback_ts")),
            }
        )
    schema = pa.schema(
        [("source_offset", pa.int64()), ("raw_value", pa.string()), ("parse_ok", pa.bool_())]
        + [(k, pa.float64() if k == "amount" else pa.string()) for k in CHARGEBACK_FIELDS if k != "chargeback_ts"]
        + [("chargeback_ts", TS)]
    )
    return pa.Table.from_pylist(rows, schema=schema)


def read_delta(path: Path, columns: list[str] | None = None, filter_expr=None) -> pa.Table | None:
    if not DeltaTable.is_deltatable(str(path)):
        return None
    table = DeltaTable(str(path)).to_pyarrow_dataset().to_table(columns=columns)
    # Filter after reading rather than pushing the filter into the scan: delta-rs file statistics
    # can come back as string_view, which pyarrow cannot compare with plain strings.
    return table.filter(filter_expr) if filter_expr is not None else table


class LiteEngine:
    def __init__(self, settings: Settings, model: FraudModel):
        self.s = settings
        self.model = model
        self.con = duckdb.connect()
        self.con.execute("SET TimeZone = 'UTC'").fetchall()
        self.con.register("ref_currencies", pa.Table.from_pylist(currencies()))
        self.con.register("ref_merchants", pa.Table.from_pylist(merchants()))
        self.checkpoints = CheckpointStore(settings.checkpoints_dir / "lite")
        self.scored_sql = sql.scored_payments(model.score_expression(), model.threshold, model.model_version)

    # ---- helpers -------------------------------------------------------------------------------

    def _table(self, name: str, query: str) -> int:
        """Materialize a query as a temp table and return its row count."""
        self.con.execute(f"CREATE OR REPLACE TEMP TABLE {name} AS {query}").fetchall()
        return self._one(f"SELECT COUNT(*) FROM {name}")[0]

    def _one(self, query: str) -> tuple:
        """First row of a query (fetching everything, as DuckDB wants each result finished)."""
        return self.con.execute(query).fetchall()[0]

    def _arrow(self, name: str) -> pa.Table:
        return self.con.sql(f"SELECT * FROM {name}").to_arrow_table()

    def _write_bronze(self, topic: str, records: list[tuple[str, int, str]]) -> None:
        now = datetime.now(UTC)
        table = pa.Table.from_pylist(
            [
                {
                    "topic": topic,
                    "source_partition": segment,
                    "source_offset": offset,
                    "kafka_ts": None,
                    "raw_value": raw,
                    "ingested_at": now,
                    "ingest_date": now.date(),
                }
                for segment, offset, raw in records
            ],
            schema=BRONZE_SCHEMA,
        )
        write_deltalake(str(self.s.table("bronze", topic)), table, mode="append", partition_by=["ingest_date"])

    def _append(self, path: Path, table: pa.Table, partition_by: list[str] | None = None) -> None:
        if table.num_rows:
            write_deltalake(str(path), table, mode="append", partition_by=partition_by)

    def _merge(self, path: Path, table: pa.Table, predicate: str, partition_by: list[str]) -> None:
        """Insert rows whose key is not in the table yet. Re-running the same batch is a no-op."""
        if not table.num_rows:
            return
        if not DeltaTable.is_deltatable(str(path)):
            write_deltalake(str(path), table, mode="append", partition_by=partition_by)
            return
        (
            DeltaTable(str(path))
            .merge(source=table, predicate=predicate, source_alias="s", target_alias="t")
            .when_not_matched_insert_all()
            .execute()
        )

    # ---- payments ------------------------------------------------------------------------------

    def process_payments(self, records: list[tuple[str, int, str]]) -> dict:
        self._write_bronze(PAYMENTS_TOPIC, records)
        self.con.register("parsed_payments", parse_payments(records))
        self._table("validated_payments", sql.VALIDATE_PAYMENTS)
        self._table("rejected", sql.REJECTED_PAYMENTS)
        self._append(self.s.table("quarantine", PAYMENTS_TOPIC), self._arrow("rejected"))

        silver = self.s.table("silver", PAYMENTS_TOPIC)
        ids = self.con.sql("SELECT DISTINCT event_id FROM validated_payments WHERE event_id IS NOT NULL").to_arrow_table()
        existing = read_delta(silver, ["event_id"], pc.field("event_id").isin(ids["event_id"].cast(pa.string())))
        self.con.register("existing_ids", existing if existing is not None else pa.table({"event_id": pa.array([], pa.string())}))
        new = self._table("new_payments", sql.NEW_PAYMENTS)

        stats = {"records": len(records), "rejected": self._one("SELECT COUNT(*) FROM rejected")[0]}
        stats["duplicates"] = stats["records"] - stats["rejected"] - new
        if new:
            cards, min_epoch = self._one("SELECT LIST(DISTINCT card_id), MIN(event_epoch) FROM new_payments")
            history = read_delta(
                silver,
                ["event_id", "card_id", "amount_usd", "event_epoch"],
                pc.field("card_id").isin(cards) & (pc.field("event_epoch") >= min_epoch - sql.LOOKBACK_SECONDS),
            )
            if history is None:
                history = pa.table(
                    {
                        "event_id": pa.array([], pa.string()),
                        "card_id": pa.array([], pa.string()),
                        "amount_usd": pa.array([], pa.float64()),
                        "event_epoch": pa.array([], pa.int64()),
                    }
                )
            self.con.register("history", history)
            self._table("payment_features", sql.PAYMENT_FEATURES)
            self._table("model_inputs", sql.MODEL_INPUTS)
            self._table("scored", self.scored_sql)
            stats["flagged"] = self._one("SELECT COUNT(*) FROM scored WHERE is_flagged")[0]
            self._merge(silver, self._arrow("scored"), "t.event_id = s.event_id AND t.event_date = s.event_date", ["event_date"])
        stats["new"] = new
        return stats

    # ---- chargebacks ---------------------------------------------------------------------------

    def process_chargebacks(self, records: list[tuple[str, int, str]]) -> dict:
        self._write_bronze(CHARGEBACKS_TOPIC, records)
        self.con.register("parsed_chargebacks", parse_chargebacks(records))
        self._table("validated_chargebacks", sql.VALIDATE_CHARGEBACKS)
        self._table("rejected", sql.REJECTED_CHARGEBACKS)
        self._append(self.s.table("quarantine", CHARGEBACKS_TOPIC), self._arrow("rejected"))

        silver = self.s.table("silver", CHARGEBACKS_TOPIC)
        ids = self.con.sql(
            "SELECT DISTINCT chargeback_id FROM validated_chargebacks WHERE chargeback_id IS NOT NULL"
        ).to_arrow_table()
        existing = read_delta(silver, ["chargeback_id"], pc.field("chargeback_id").isin(ids["chargeback_id"].cast(pa.string())))
        self.con.register(
            "existing_ids", existing if existing is not None else pa.table({"chargeback_id": pa.array([], pa.string())})
        )
        new = self._table("new_chargebacks", sql.NEW_CHARGEBACKS)
        self._merge(silver, self._arrow("new_chargebacks"), "t.chargeback_id = s.chargeback_id", ["chargeback_date"])
        return {"records": len(records), "new": new}

    # ---- gold ----------------------------------------------------------------------------------

    def build_gold(self) -> dict[str, int]:
        payments = read_delta(self.s.table("silver", PAYMENTS_TOPIC))
        if payments is None:
            return {}
        self.con.register("silver_payments", payments)
        chargebacks = read_delta(self.s.table("silver", CHARGEBACKS_TOPIC), ["event_id", "is_fraud_claim"])
        if chargebacks is None:
            chargebacks = pa.table({"event_id": pa.array([], pa.string()), "is_fraud_claim": pa.array([], pa.bool_())})
        self.con.register("silver_chargebacks", chargebacks)
        counts = {}
        for name, query in sql.gold_tables(self.s.cost_ratio).items():
            counts[name] = self._table(f"gold_{name}", query)
            write_deltalake(
                str(self.s.table("gold", name)), self._arrow(f"gold_{name}"), mode="overwrite", schema_mode="overwrite"
            )
        return counts

    # ---- the loop ------------------------------------------------------------------------------

    def run(self, follow: bool = False, poll_seconds: float = 2.0, gold_every_seconds: float = 30.0, log=print) -> dict:
        """Consume both topics until they are drained (or forever with follow=True)."""
        topics = {
            PAYMENTS_TOPIC: (FileTopic(self.s.topics_dir, PAYMENTS_TOPIC), self.process_payments),
            CHARGEBACKS_TOPIC: (FileTopic(self.s.topics_dir, CHARGEBACKS_TOPIC), self.process_chargebacks),
        }
        totals: dict[str, int] = {}
        last_gold = time.monotonic()
        while True:
            did_work = False
            for name, (topic, handler) in topics.items():
                position = self.checkpoints.load(name)
                records, next_position = topic.read(position, self.s.max_records_per_batch)
                if not records:
                    continue
                stats = handler(records)
                self.checkpoints.commit(name, next_position)  # commit only after silver is written
                did_work = True
                log(f"{name:<12} batch: " + ", ".join(f"{k}={v}" for k, v in stats.items()))
                for key, value in stats.items():
                    totals[f"{name}.{key}"] = totals.get(f"{name}.{key}", 0) + value
            if follow and time.monotonic() - last_gold > gold_every_seconds:
                self.build_gold()
                last_gold = time.monotonic()
            if not did_work:
                if not follow:
                    break
                time.sleep(poll_seconds)
        gold = self.build_gold()
        log("gold tables: " + ", ".join(f"{k}={v}" for k, v in gold.items()))
        return totals
