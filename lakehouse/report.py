"""Print a short summary of the lake. Reads Delta tables with delta-rs, so it works on tables
written by either engine (including the Spark job running in Docker)."""

from __future__ import annotations

import duckdb

from lakehouse.config import CHARGEBACKS_TOPIC, PAYMENTS_TOPIC, Settings
from lakehouse.lite import read_delta

TABLES = [
    ("bronze", PAYMENTS_TOPIC),
    ("bronze", CHARGEBACKS_TOPIC),
    ("quarantine", PAYMENTS_TOPIC),
    ("quarantine", CHARGEBACKS_TOPIC),
    ("silver", PAYMENTS_TOPIC),
    ("silver", CHARGEBACKS_TOPIC),
    ("gold", "merchant_daily"),
    ("gold", "payments_hourly"),
    ("gold", "fraud_alerts"),
    ("gold", "model_performance"),
]


def _show(con, title: str, query: str, vertical: bool = False) -> None:
    print(f"\n{title}")
    frame = con.sql(query).df()
    if vertical:
        for column in frame.columns:
            print(f"  {column:<26} {frame[column].iloc[0]}")
    else:
        print(frame.to_string(index=False))


def report(settings: Settings) -> None:
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'").fetchall()
    print(f"lake: {settings.lake_dir}\n")
    found = {}
    for layer, name in TABLES:
        table = read_delta(settings.table(layer, name))
        rows = "-" if table is None else table.num_rows
        print(f"{layer + '.' + name:<28} {rows:>8} rows")
        if table is not None:
            found[f"{layer}_{name}"] = table
            con.register(f"{layer}_{name}", table)

    if "quarantine_payments" in found:
        _show(con, "Quarantined payments by reason",
              "SELECT reject_reason, COUNT(*) AS records FROM quarantine_payments GROUP BY 1 ORDER BY 2 DESC")  # fmt: skip
    if "gold_model_performance" in found:
        _show(
            con,
            "Model performance (labels = fraud chargebacks)",
            """SELECT model_version, scored_txns, flagged, fraud_claims, true_positives, precision, recall,
                      flag_rate, expected_cost_per_1k, cost_per_1k_if_no_model
               FROM gold_model_performance""",
            vertical=True,
        )
    if "gold_merchant_daily" in found:
        _show(
            con,
            "Merchants with the most flagged spend",
            """SELECT merchant_name, category, CAST(SUM(txn_count) AS BIGINT) AS txns,
                      CAST(SUM(flagged_count) AS BIGINT) AS flagged,
                      ROUND(SUM(flagged_usd), 2) AS flagged_usd
               FROM gold_merchant_daily GROUP BY 1, 2 ORDER BY flagged_usd DESC LIMIT 5""",
        )
    if "gold_fraud_alerts" in found:
        _show(
            con,
            "Highest-scored alerts",
            """SELECT strftime(event_ts, '%Y-%m-%d %H:%M') AS event_time, card_id, merchant_name, amount_usd,
                      country, card_country AS card_ctry, card_txn_count_10m AS txns_10m, fraud_score, alert_status
               FROM gold_fraud_alerts ORDER BY fraud_score DESC LIMIT 5""",
        )
