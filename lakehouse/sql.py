"""The transformations, written once in SQL that both Spark SQL and DuckDB accept.

Each engine only does what is truly engine-specific: reading the source, parsing JSON and writing
Delta tables. Everything that decides what a row means (validation, dedupe, features, the fraud
score and the gold tables) lives here, so the two engines cannot drift apart. The tests run the same
statements on both engines and compare the results.

Rules for keeping it portable: no engine-only functions, numeric RANGE window frames (seconds, not
intervals), LEFT JOIN ... IS NULL instead of ANTI JOIN, NULLIF before every division (Spark's ANSI
mode raises on divide by zero), and the session time zone set to UTC on both engines.

Relations each engine registers before running these statements:
    parsed_payments      typed payments plus raw_value, source_offset, parse_ok, event_epoch
    parsed_chargebacks   typed chargebacks plus raw_value, source_offset, parse_ok
    existing_ids         keys already in the silver table (event_id or chargeback_id)
    history              recent silver payments for the cards in this batch
    ref_currencies       config/currencies.csv
    ref_merchants        config/merchants.csv
    silver_payments, silver_chargebacks   for the gold layer
"""

from __future__ import annotations

HIGH_RISK_MCCS = ("5967", "7995", "6051", "4829")
MAX_AMOUNT_USD = 25_000
LOOKBACK_SECONDS = 7 * 24 * 3600  # how much card history the features look at

# ---- silver: payments ---------------------------------------------------------------------------

VALIDATE_PAYMENTS = f"""
SELECT
    p.*,
    p.amount * c.usd_rate AS amount_usd,
    CASE
        WHEN NOT p.parse_ok THEN 'unparseable_json'
        WHEN p.event_id IS NULL THEN 'missing_event_id'
        WHEN p.card_id IS NULL OR p.merchant_id IS NULL THEN 'missing_card_or_merchant'
        WHEN p.event_ts IS NULL THEN 'bad_timestamp'
        WHEN p.amount IS NULL THEN 'missing_amount'
        WHEN p.amount <= 0 THEN 'non_positive_amount'
        WHEN c.usd_rate IS NULL THEN 'unknown_currency'
        WHEN p.amount * c.usd_rate > {MAX_AMOUNT_USD} THEN 'amount_over_limit'
        WHEN p.channel IS NULL OR p.channel NOT IN ('card_present', 'ecommerce') THEN 'unknown_channel'
        ELSE NULL
    END AS reject_reason
FROM parsed_payments p
LEFT JOIN ref_currencies c ON p.currency = c.currency
"""

# Valid, first copy of each event in the batch, and not already in silver.
NEW_PAYMENTS = """
SELECT d.*
FROM (
    SELECT v.*, ROW_NUMBER() OVER (PARTITION BY v.event_id ORDER BY v.source_offset) AS copy_number
    FROM validated_payments v
    WHERE v.reject_reason IS NULL
) d
LEFT JOIN existing_ids e ON d.event_id = e.event_id
WHERE d.copy_number = 1 AND e.event_id IS NULL
"""

# Card behaviour features. History (already in silver) and the new rows are unioned so a burst
# split across two micro-batches is still counted. Frames are in seconds of event time.
PAYMENT_FEATURES = f"""
WITH unioned AS (
    SELECT event_id, card_id, amount_usd, event_epoch, 1 AS is_new FROM new_payments
    UNION ALL
    SELECT event_id, card_id, amount_usd, event_epoch, 0 AS is_new FROM history
),
windowed AS (
    SELECT
        event_id,
        is_new,
        COUNT(*) OVER (
            PARTITION BY card_id ORDER BY event_epoch RANGE BETWEEN 600 PRECEDING AND CURRENT ROW
        ) AS card_txn_count_10m,
        SUM(amount_usd) OVER (
            PARTITION BY card_id ORDER BY event_epoch RANGE BETWEEN 3600 PRECEDING AND CURRENT ROW
        ) AS card_amount_usd_1h,
        AVG(amount_usd) OVER (
            PARTITION BY card_id ORDER BY event_epoch RANGE BETWEEN {LOOKBACK_SECONDS} PRECEDING AND 1 PRECEDING
        ) AS card_avg_amount_usd_7d,
        event_epoch - LAG(event_epoch) OVER (PARTITION BY card_id ORDER BY event_epoch, event_id)
            AS secs_since_prev_txn
    FROM unioned
)
SELECT
    n.*,
    w.card_txn_count_10m,
    w.card_amount_usd_1h,
    w.card_avg_amount_usd_7d,
    w.secs_since_prev_txn
FROM new_payments n
JOIN windowed w ON n.event_id = w.event_id AND w.is_new = 1
"""

# The model's inputs. Training uses exactly this statement too, so training and serving match.
MODEL_INPUTS = f"""
SELECT
    f.*,
    LN(1 + f.amount_usd) AS f_log_amount,
    LEAST(f.amount_usd / GREATEST(COALESCE(f.card_avg_amount_usd_7d, f.amount_usd), 1), 50) AS f_amount_ratio,
    CAST(f.card_txn_count_10m AS DOUBLE) AS f_txn_count_10m,
    LN(1 + f.card_amount_usd_1h) AS f_log_amount_1h,
    LN(1 + LEAST(COALESCE(f.secs_since_prev_txn, 86400), 86400)) AS f_log_secs_since_prev,
    CAST(CASE WHEN f.country <> f.card_country THEN 1 ELSE 0 END AS DOUBLE) AS f_is_foreign,
    CAST(CASE WHEN f.channel = 'ecommerce' THEN 1 ELSE 0 END AS DOUBLE) AS f_is_ecommerce,
    CAST(CASE WHEN f.mcc IN {HIGH_RISK_MCCS} THEN 1 ELSE 0 END AS DOUBLE) AS f_high_risk_mcc,
    CAST(CASE WHEN f.event_epoch % 86400 < 21600 THEN 1 ELSE 0 END AS DOUBLE) AS f_is_night
FROM payment_features f
"""

MODEL_FEATURES = [
    "f_log_amount",
    "f_amount_ratio",
    "f_txn_count_10m",
    "f_log_amount_1h",
    "f_log_secs_since_prev",
    "f_is_foreign",
    "f_is_ecommerce",
    "f_high_risk_mcc",
    "f_is_night",
]


def scored_payments(score_expression: str, threshold: float, model_version: str) -> str:
    """Final silver row: the scored payment, with an explicit column list so both engines write
    the same schema."""
    return f"""
SELECT
    event_id,
    event_ts,
    CAST(event_ts AS DATE) AS event_date,
    event_epoch,
    card_id,
    card_country,
    merchant_id,
    mcc,
    amount,
    currency,
    ROUND(amount_usd, 2) AS amount_usd,
    country,
    channel,
    card_txn_count_10m,
    ROUND(card_amount_usd_1h, 2) AS card_amount_usd_1h,
    ROUND(card_avg_amount_usd_7d, 2) AS card_avg_amount_usd_7d,
    secs_since_prev_txn,
    ROUND({score_expression}, 6) AS fraud_score,
    {score_expression} >= {threshold:.17e} AS is_flagged,
    '{model_version}' AS model_version,
    CURRENT_TIMESTAMP AS processed_at
FROM model_inputs
"""


REJECTED_PAYMENTS = """
SELECT source_offset, raw_value, reject_reason, CURRENT_TIMESTAMP AS rejected_at
FROM validated_payments
WHERE reject_reason IS NOT NULL
"""

# ---- silver: chargebacks ------------------------------------------------------------------------

VALIDATE_CHARGEBACKS = """
SELECT
    p.*,
    p.amount * c.usd_rate AS amount_usd,
    CASE
        WHEN NOT p.parse_ok THEN 'unparseable_json'
        WHEN p.chargeback_id IS NULL OR p.event_id IS NULL THEN 'missing_id'
        WHEN p.chargeback_ts IS NULL THEN 'bad_timestamp'
        WHEN p.reason_code IS NULL THEN 'missing_reason_code'
        WHEN c.usd_rate IS NULL THEN 'unknown_currency'
        ELSE NULL
    END AS reject_reason
FROM parsed_chargebacks p
LEFT JOIN ref_currencies c ON p.currency = c.currency
"""

NEW_CHARGEBACKS = """
SELECT
    d.chargeback_id,
    d.event_id,
    d.card_id,
    d.amount,
    d.currency,
    ROUND(d.amount_usd, 2) AS amount_usd,
    d.reason_code,
    d.reason_code LIKE '10.%' AS is_fraud_claim,
    d.chargeback_ts,
    CAST(d.chargeback_ts AS DATE) AS chargeback_date,
    CURRENT_TIMESTAMP AS processed_at
FROM (
    SELECT v.*, ROW_NUMBER() OVER (PARTITION BY v.chargeback_id ORDER BY v.source_offset) AS copy_number
    FROM validated_chargebacks v
    WHERE v.reject_reason IS NULL
) d
LEFT JOIN existing_ids e ON d.chargeback_id = e.chargeback_id
WHERE d.copy_number = 1 AND e.chargeback_id IS NULL
"""

REJECTED_CHARGEBACKS = """
SELECT source_offset, raw_value, reject_reason, CURRENT_TIMESTAMP AS rejected_at
FROM validated_chargebacks
WHERE reject_reason IS NOT NULL
"""

# ---- gold ---------------------------------------------------------------------------------------
# Rebuilt in full from silver on each refresh (small, and always consistent with silver).

GOLD_MERCHANT_DAILY = """
SELECT
    p.event_date,
    p.merchant_id,
    m.merchant_name,
    m.category,
    COUNT(*) AS txn_count,
    ROUND(SUM(p.amount_usd), 2) AS gross_usd,
    CAST(SUM(CASE WHEN p.is_flagged THEN 1 ELSE 0 END) AS BIGINT) AS flagged_count,
    ROUND(SUM(CASE WHEN p.is_flagged THEN p.amount_usd ELSE 0 END), 2) AS flagged_usd,
    CAST(SUM(CASE WHEN cb.event_id IS NOT NULL THEN 1 ELSE 0 END) AS BIGINT) AS chargeback_count,
    ROUND(AVG(p.fraud_score), 4) AS avg_fraud_score
FROM silver_payments p
LEFT JOIN ref_merchants m ON p.merchant_id = m.merchant_id
LEFT JOIN (SELECT DISTINCT event_id FROM silver_chargebacks) cb ON p.event_id = cb.event_id
GROUP BY p.event_date, p.merchant_id, m.merchant_name, m.category
"""

GOLD_PAYMENTS_HOURLY = """
SELECT
    date_trunc('HOUR', event_ts) AS event_hour,
    COUNT(*) AS txn_count,
    ROUND(SUM(amount_usd), 2) AS gross_usd,
    CAST(SUM(CASE WHEN is_flagged THEN 1 ELSE 0 END) AS BIGINT) AS flagged_count,
    ROUND(CAST(SUM(CASE WHEN is_flagged THEN 1 ELSE 0 END) AS DOUBLE) / COUNT(*), 4) AS flag_rate
FROM silver_payments
GROUP BY date_trunc('HOUR', event_ts)
"""

GOLD_FRAUD_ALERTS = """
SELECT
    p.event_id,
    p.event_ts,
    p.card_id,
    p.merchant_id,
    m.merchant_name,
    m.category,
    p.amount_usd,
    p.country,
    p.card_country,
    p.channel,
    p.card_txn_count_10m,
    p.secs_since_prev_txn,
    p.fraud_score,
    p.model_version,
    CASE WHEN f.event_id IS NOT NULL THEN 'confirmed_fraud' ELSE 'no_fraud_claim_yet' END AS alert_status
FROM silver_payments p
LEFT JOIN ref_merchants m ON p.merchant_id = m.merchant_id
LEFT JOIN (SELECT DISTINCT event_id FROM silver_chargebacks WHERE is_fraud_claim) f ON p.event_id = f.event_id
WHERE p.is_flagged
"""


def gold_model_performance(cost_ratio: float) -> str:
    """How the live model is doing, with fraud chargebacks as the labels.

    Expected cost follows the capstone's framing: a missed fraud (false negative) costs
    `cost_ratio` times a false alarm (false positive). Reported per 1,000 payments.
    """
    return f"""
WITH labeled AS (
    SELECT
        p.model_version,
        p.is_flagged,
        p.amount_usd,
        CASE WHEN f.event_id IS NOT NULL THEN 1 ELSE 0 END AS is_fraud
    FROM silver_payments p
    LEFT JOIN (SELECT DISTINCT event_id FROM silver_chargebacks WHERE is_fraud_claim) f
        ON p.event_id = f.event_id
),
counts AS (
    SELECT
        model_version,
        COUNT(*) AS scored_txns,
        CAST(SUM(is_fraud) AS BIGINT) AS fraud_claims,
        CAST(SUM(CASE WHEN is_flagged THEN 1 ELSE 0 END) AS BIGINT) AS flagged,
        CAST(SUM(CASE WHEN is_flagged AND is_fraud = 1 THEN 1 ELSE 0 END) AS BIGINT) AS true_positives,
        CAST(SUM(CASE WHEN is_flagged AND is_fraud = 0 THEN 1 ELSE 0 END) AS BIGINT) AS false_positives,
        CAST(SUM(CASE WHEN NOT is_flagged AND is_fraud = 1 THEN 1 ELSE 0 END) AS BIGINT) AS false_negatives,
        ROUND(SUM(CASE WHEN is_flagged AND is_fraud = 1 THEN amount_usd ELSE 0 END), 2) AS fraud_usd_caught,
        ROUND(SUM(CASE WHEN NOT is_flagged AND is_fraud = 1 THEN amount_usd ELSE 0 END), 2) AS fraud_usd_missed
    FROM labeled
    GROUP BY model_version
)
SELECT
    c.*,
    ROUND(CAST(true_positives AS DOUBLE) / NULLIF(flagged, 0), 4) AS precision,
    ROUND(CAST(true_positives AS DOUBLE) / NULLIF(fraud_claims, 0), 4) AS recall,
    ROUND(CAST(flagged AS DOUBLE) / NULLIF(scored_txns, 0), 4) AS flag_rate,
    ROUND(1000 * (false_negatives * {cost_ratio:.17e} + false_positives) / NULLIF(scored_txns, 0), 3)
        AS expected_cost_per_1k,
    ROUND(1000 * (fraud_claims * {cost_ratio:.17e}) / NULLIF(scored_txns, 0), 3) AS cost_per_1k_if_no_model
FROM counts c
"""


def gold_tables(cost_ratio: float) -> dict[str, str]:
    return {
        "merchant_daily": GOLD_MERCHANT_DAILY,
        "payments_hourly": GOLD_PAYMENTS_HOURLY,
        "fraud_alerts": GOLD_FRAUD_ALERTS,
        "model_performance": gold_model_performance(cost_ratio),
    }
