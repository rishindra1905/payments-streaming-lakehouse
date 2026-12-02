# Payments Streaming Lakehouse

A streaming pipeline for card payments. Synthetic payments and chargebacks flow through Kafka into
a Delta Lake lakehouse with Spark Structured Streaming. Every payment is validated, deduplicated,
given card-behaviour features and scored by a fraud model while it is in flight, and the gold layer
measures that model against the chargebacks that arrive days later.

- **Kafka** (KRaft, no ZooKeeper): `payments` keyed by card over 3 partitions, plus `chargebacks`
- **Spark Structured Streaming** with **Delta Lake**: bronze, silver, quarantine and gold tables,
  checkpoints, `foreachBatch` MERGE for idempotent writes
- **Fraud scoring in the stream**: the cost-sensitive approach from my master's capstone
  (logistic regression with random undersampling, threshold set by expected cost), compiled to SQL
- **Model monitoring**: precision, recall and expected cost per 1,000 payments, from chargeback labels
- **A light engine** (DuckDB + delta-rs) that runs the same SQL without Java or Docker, for laptops,
  Windows and CI. A test proves both engines build the same tables.
- **Docker Compose** for the full stack, **GitHub Actions** CI, 18 tests
- **No real data**: a generator makes realistic, deliberately messy synthetic payments

## Architecture

```mermaid
flowchart LR
    G[Synthetic generator<br/>payments + chargebacks<br/>late, duplicate, malformed] -->|keyed by card| K[(Kafka<br/>payments, chargebacks)]
    K -->|Structured Streaming<br/>checkpointed| B[(bronze<br/>raw, append-only)]
    B -->|foreachBatch:<br/>validate, dedupe,<br/>features, score, MERGE| S[(silver<br/>payments, chargebacks)]
    B -->|bad records + reason| Q[(quarantine)]
    S -->|batch refresh<br/>every 60 s| GO[(gold<br/>merchant_daily, payments_hourly,<br/>fraud_alerts, model_performance)]
    M[models/fraud_model.json<br/>compiled to a SQL expression] -.scores.-> S
```

| Layer | Tables | What happens |
|---|---|---|
| bronze | `payments`, `chargebacks` | Every record exactly as it arrived, with topic, partition, offset and ingest time. Never updated, so silver can always be rebuilt from it. |
| quarantine | `payments`, `chargebacks` | Records that fail validation, with the raw text and a `reject_reason` (bad JSON, missing amount, unknown currency, bad timestamp...). |
| silver | `payments` | Valid, deduplicated payments in USD, with card features (count in 10 minutes, spend in 1 hour, 7-day average, seconds since the last payment), `fraud_score` and `is_flagged`. Partitioned by `event_date`. |
| silver | `chargebacks` | Deduplicated disputes, with `is_fraud_claim` for fraud reason codes (10.x). |
| gold | `merchant_daily`, `payments_hourly`, `fraud_alerts`, `model_performance` | Rebuilt from silver on a timer. `model_performance` joins scores to fraud chargebacks. |

## Quick start (no Docker, no Java, about 2 minutes)

Needs Python 3.11 to 3.13. This runs the whole pipeline with the light engine: it writes 20,000
synthetic payments to local file topics, consumes them in micro-batches of 2,000 into real Delta
tables under `data/lake/`, then prints a report.

**Windows (PowerShell)**

```powershell
git clone <repo-url>
cd payments-streaming-lakehouse
py run.py setup
py run.py demo
```

**macOS / Linux**

```bash
git clone <repo-url>
cd payments-streaming-lakehouse
python3 run.py setup
python3 run.py demo
```

The report ends like this:

```
bronze.payments                 20097 rows
quarantine.payments                74 rows
silver.payments                 19926 rows
silver.chargebacks                152 rows

Model performance (labels = fraud chargebacks)
  scored_txns                19926
  flagged                    221
  fraud_claims               115
  true_positives             77
  precision                  0.3484
  recall                     0.6696
  expected_cost_per_1k       26.297
  cost_per_1k_if_no_model    57.714
```

20,097 records came in: 20,000 payments plus 97 producer retries. 74 were quarantined, the retries
were dropped, and 19,926 made it to silver. The model flagged 1.1% of payments and cut the expected
cost per 1,000 payments from 57.7 to 26.3.

Other tasks: `run.py test` (lint and tests), `run.py train` (retrain the model), `run.py report`,
`run.py reset`.

## Run the full stack: Kafka and Spark in Docker

Needs Docker Desktop (Windows or Mac) with about 4 GB of memory for Docker.

```bash
docker compose up --build -d          # or: py run.py up  /  python3 run.py up
docker compose logs -f spark-stream   # watch micro-batches arrive
```

| Service | What it does |
|---|---|
| `kafka`, `kafka-init` | One Kafka broker in KRaft mode; creates the two topics |
| `producer` | Sends the synthetic stream at 200 events per second (`PRODUCER_RATE` to change) |
| `spark-stream` | Kafka to bronze to silver, a micro-batch every 10 seconds. Spark UI at http://localhost:4040 |
| `spark-gold` | Rebuilds the gold tables from silver every 60 seconds |

The lake is written to `./data/lake` on your machine, so while it runs you can check it with
`py run.py report` (Windows) or `python3 run.py report` (Mac). To send the stream again:
`docker compose run --rm producer`. Silver does not change, because every event is already there.
`docker compose down` stops everything.

Spark is also runnable without Docker on Mac or Linux with Java 17 or 21:
`pip install -r requirements-spark.txt`, start Kafka, then
`python -m lakehouse produce --target kafka` and `python -m lakehouse spark-stream`.
Add `--source files --available-now` to run the Spark job on the local file topics instead of Kafka.

## The fraud model

My master's capstone compared cost-sensitive methods for credit card fraud detection. When a missed
fraud costs far more than a false alarm, logistic regression on randomly undersampled data gave the
lowest expected cost. This project reuses that method on streaming features:

1. **Training data from the pipeline's own SQL.** `python -m lakehouse train` generates a separate
   21-day history (different seed from the demo stream) and builds features with exactly the SQL
   the stream uses, so training and serving cannot drift apart.
2. **Labels are fraud chargebacks**, not the generator's ground truth, just like a real team. Some
   fraud is never disputed and some disputes are not fraud, so the labels are noisy on purpose.
3. **Split by time**: 70% of the timeline to train, 15% to choose the threshold, 15% to report.
4. **Random undersampling**: every fraud plus an equal number of legitimate payments.
5. **Threshold by expected cost**: the threshold with the lowest cost on the validation slice, where
   a missed fraud costs `FN_FP_COST_RATIO` (default 10) times a false alarm.

| Held-out test slice | Value |
|---|---|
| PR-AUC | 0.49 |
| ROC-AUC | 0.86 |
| Precision / recall at the threshold | 0.45 / 0.64 |
| Flag rate | 0.8% |
| Expected cost per 1,000 payments | 25.3, against 57.7 with no model |

The model is saved as JSON (scaler, coefficients, threshold) in `models/fraud_model.json`, and
`FraudModel.score_expression()` turns it into one SQL expression. Spark and DuckDB both score
natively, with no pickled model, no Python UDF and no model server. The capstone's own model was
trained on a public dataset whose features do not exist in a payment stream, so it is the method
that carries over here, retrained on these features.

Features: log amount, amount relative to the card's 7-day average, payments on the card in the last
10 minutes, card spend in the last hour, seconds since the card's previous payment, foreign
merchant, card-not-present, high-risk merchant category, night time.

## The synthetic data

`lakehouse/generator.py` makes 2,000 cards with a home country, a typical spend and regular
merchants, and 300 merchants (`config/merchants.csv`) in 13 categories and 6 currencies. About 1.5%
of cards are compromised, in three patterns: **card testing** (a burst of tiny online charges, then a
large one), **account takeover** (large foreign or high-risk purchases at night) and **quiet fraud**
that looks like normal spending. Most fraud gets a chargeback 2 to 30 days later, and a little
legitimate spending is disputed too.

The feed is messy on purpose: 3% of events arrive late (2 to 30 minutes after later events), 0.5%
are sent twice (a producer retry) and 0.3% are malformed (truncated JSON, missing or negative
amount, unknown currency, unparseable timestamp).

## Design choices

- **Bronze is append-only and raw.** Parsing happens in silver, so a parsing bug is fixed by
  replaying bronze, not by asking the source to resend.
- **Exactly-once to bronze, idempotent silver.** Kafka to bronze uses the Delta sink with a
  checkpoint. Silver uses `foreachBatch` with an insert-only MERGE on the business key
  (`event_id` plus `event_date` for partition pruning), so a retried batch, a producer retry or a
  full replay of the topic never creates a second row. The tests replay everything to prove it.
- **Bad records are kept, not dropped.** Quarantine holds the raw text and the reason, so data
  quality is measurable and bad records can be reprocessed after a fix.
- **Features use event time, not arrival time.** Window frames are on event seconds, and each batch
  is unioned with the card's recent silver history, so a burst split across micro-batches is still
  counted. A late event is scored with the history known when it arrives; earlier scores are not
  rewritten.
- **Keyed by card.** All of a card's payments land in one Kafka partition, in order.
- **Gold is batch, rebuilt from silver.** It is small, it is always consistent with silver, and a
  gold change never touches the stream.
- **One set of SQL, two engines.** `lakehouse/sql.py` holds validation, dedupe, features, scoring
  and gold, in SQL that Spark SQL and DuckDB both accept (numeric window frames, no engine-only
  functions, UTC sessions, DOUBLE literals). Each engine only reads sources, parses JSON and writes
  Delta. `tests/test_spark_parity.py` runs both on the same input and compares every silver row.
- **Labels arrive late.** `model_performance` only counts chargebacks that have arrived, so recall
  for recent days is understated until their disputes come in.

## Repository layout

```
lakehouse/
  generator.py     synthetic payments and chargebacks
  sql.py           all transformations, shared by both engines
  spark_job.py     Spark Structured Streaming: Kafka or files -> bronze -> silver, and gold
  lite.py          the same pipeline on DuckDB + delta-rs
  model.py         training, cost-based threshold, model -> SQL expression
  training.py      builds the training set with the pipeline's SQL
  topics.py        file-based topics, used when Kafka is not running
  report.py        prints a summary of any lake
  __main__.py      command line (python -m lakehouse --help)
config/            currencies and merchants reference data
models/            the trained model (JSON)
tests/             pytest, including the Spark parity test
run.py             setup / demo / test / train / report / up / down, on any OS
Dockerfile, docker-compose.yml
.github/workflows/ci.yml
```

## Tested on

Runs done in December 2026:

- **Windows 11, Python 3.11.3:** `py run.py setup`, `py run.py demo` and `py run.py test` pass
  (16 tests passed; the Spark parity test is skipped without `pyspark`). This run found that
  numpy 2.5 needs Python 3.12, so `requirements.txt` now allows numpy 2.4 on Python 3.11.
- **Docker Desktop 29.5.3 on Windows 11 (6 GB memory, 12 CPUs):** `py run.py up` built the image and ran
  Kafka, the producer, the Spark stream and the gold job together. The producer sent 20,249 events through
  Kafka, and the lake ended with the same counts as the light engine on the same data:

  | Table | Rows |
  |---|---|
  | bronze.payments / bronze.chargebacks | 20,097 / 152 |
  | quarantine.payments | 74 |
  | silver.payments / silver.chargebacks | 19,926 / 152 |
  | gold.merchant_daily | 2,077 |
  | gold.payments_hourly | 168 |
  | gold.fraud_alerts | 221 |

  Model performance in gold matched too: 221 flagged, precision 0.3484, recall 0.6696.
  A gold refresh that runs while the stream is still arriving shows partial totals (one showed 1,477
  merchant-day rows); the next refresh after the stream finished had 2,077. In the first minute Spark
  logs a heartbeat `NullPointerException` marked "Ignoring error"; it does not stop the job.
  `py run.py down` removed every container.
- **CI (Ubuntu, Python 3.12):** lint, unit tests, the light pipeline, the Spark parity test and the
  Docker image build on every push.

## Not done yet

- A dashboard on the gold tables.
- Running on a cloud lakehouse (Databricks or object storage) instead of a local folder.
- Retraining on a schedule from silver, with the new model shadow-scored before it replaces the old.
- `OPTIMIZE` and `VACUUM` jobs for the Delta tables as they grow.
