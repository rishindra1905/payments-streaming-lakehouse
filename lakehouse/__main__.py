"""Command line: python -m lakehouse <command> [options]

generate       write synthetic payments and chargebacks to the file topics (instant backfill)
produce        stream synthetic events at a fixed rate, to Kafka or to the file topics
train          train the fraud model on a separate synthetic history and save it to models/
run-lite       consume the file topics with the light engine (DuckDB + delta-rs) and build gold
gold           rebuild the gold tables with the light engine
report         print what is in the lake (works on tables written by either engine)
spark-stream   the Spark Structured Streaming job (Kafka or file topics -> bronze -> silver)
spark-gold     rebuild the gold tables with Spark, once or on a timer
spark-warmup   download the Spark jars (used when building the Docker image)
reset          delete the local topics, checkpoints and lake under the data folder
"""

from __future__ import annotations

import argparse
import shutil
import time

from lakehouse.config import CHARGEBACKS_TOPIC, PAYMENTS_TOPIC, get_settings


def _generator_args(p: argparse.ArgumentParser, payments: int, cards: int, days: int, seed: int) -> None:
    p.add_argument("--payments", type=int, default=payments)
    p.add_argument("--cards", type=int, default=cards)
    p.add_argument("--days", type=int, default=days)
    p.add_argument("--seed", type=int, default=seed)


def cmd_generate(args, settings) -> None:
    from lakehouse.generator import generate
    from lakehouse.topics import FileTopic

    data = generate(n_payments=args.payments, n_cards=args.cards, days=args.days, seed=args.seed)
    for topic in (PAYMENTS_TOPIC, CHARGEBACKS_TOPIC):
        values = data.topic(topic)
        target = FileTopic(settings.topics_dir, topic)
        for i in range(0, len(values), 5000):  # several segments, like a stream that has been running a while
            target.append(values[i : i + 5000])
        print(f"{topic}: {len(values)} records -> {target.dir}")


def cmd_produce(args, settings) -> None:
    from lakehouse.generator import generate

    data = generate(n_payments=args.payments, n_cards=args.cards, days=args.days, seed=args.seed)
    delay = 1.0 / args.rate if args.rate > 0 else 0.0
    if args.target == "kafka":
        from confluent_kafka import Producer

        producer = Producer({"bootstrap.servers": settings.kafka_bootstrap, "enable.idempotence": True, "linger.ms": 20})
        for i, (topic, key, value, _) in enumerate(data.stream, 1):
            # Keyed by card, so one card's events stay in order within a partition.
            producer.produce(topic, key=key, value=value)
            producer.poll(0)
            if delay:
                time.sleep(delay)
            if i % 5000 == 0:
                print(f"sent {i}/{len(data.stream)}", flush=True)
        producer.flush()
    else:
        from lakehouse.topics import FileTopic

        topics = {t: FileTopic(settings.topics_dir, t) for t in (PAYMENTS_TOPIC, CHARGEBACKS_TOPIC)}
        chunk = max(int(args.rate), 1) if args.rate > 0 else 5000
        for i in range(0, len(data.stream), chunk):  # one segment per second at the given rate
            part = data.stream[i : i + chunk]
            for name, topic in topics.items():
                topic.append([value for t, _, value, _ in part if t == name])
            print(f"wrote {min(i + chunk, len(data.stream))}/{len(data.stream)}", flush=True)
            if args.rate > 0:
                time.sleep(1)
    print(f"done: {len(data.stream)} events")


def cmd_train(args, settings) -> None:
    from lakehouse.training import train_and_save

    model = train_and_save(
        settings.model_path, seed=args.seed, n_payments=args.payments, n_cards=args.cards, days=args.days,
        cost_ratio=settings.cost_ratio,
    )  # fmt: skip
    m = model.metrics
    print(f"saved {settings.model_path}")
    print(
        f"test slice: PR-AUC {m['test_pr_auc']}  ROC-AUC {m['test_roc_auc']}  precision {m['test_precision']}  "
        f"recall {m['test_recall']}  flag rate {m['test_flag_rate']}  threshold {model.threshold:.4f}"
    )
    print(
        f"expected cost per 1k payments at FN:FP = {model.cost_ratio:g}:1: {m['test_expected_cost_per_1k']} "
        f"(no model: {m['test_cost_per_1k_if_no_model']})"
    )


def cmd_run_lite(args, settings) -> None:
    from lakehouse.lite import LiteEngine
    from lakehouse.model import FraudModel

    engine = LiteEngine(settings, FraudModel.load(settings.model_path))
    totals = engine.run(follow=args.follow)
    print("totals: " + ", ".join(f"{k}={v}" for k, v in sorted(totals.items())))


def cmd_gold(args, settings) -> None:
    from lakehouse.lite import LiteEngine
    from lakehouse.model import FraudModel

    print(LiteEngine(settings, FraudModel.load(settings.model_path)).build_gold())


def cmd_report(args, settings) -> None:
    from lakehouse.report import report

    report(settings)


def cmd_spark_stream(args, settings) -> None:
    from lakehouse.model import FraudModel
    from lakehouse.spark_job import SparkPipeline

    pipeline = SparkPipeline(settings, FraudModel.load(settings.model_path))
    pipeline.run(source=args.source, available_now=args.available_now)
    if args.available_now:
        print("gold tables:", pipeline.build_gold())


def cmd_spark_gold(args, settings) -> None:
    from lakehouse.model import FraudModel
    from lakehouse.spark_job import SparkPipeline

    pipeline = SparkPipeline(settings, FraudModel.load(settings.model_path))
    while True:
        print("gold tables:", pipeline.build_gold(), flush=True)
        if not args.every:
            break
        time.sleep(args.every)


def cmd_spark_warmup(args, settings) -> None:
    from lakehouse.spark_job import warmup

    warmup()


def cmd_reset(args, settings) -> None:
    for sub in ("topics", "checkpoints", "lake"):
        path = settings.data_dir / sub
        if path.exists():
            shutil.rmtree(path)
            print(f"removed {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m lakehouse", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate")
    _generator_args(p, payments=20_000, cards=2_000, days=7, seed=42)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("produce")
    _generator_args(p, payments=20_000, cards=2_000, days=7, seed=42)
    p.add_argument("--target", choices=["kafka", "files"], default="kafka")
    p.add_argument("--rate", type=float, default=200, help="events per second (0 = as fast as possible)")
    p.set_defaults(func=cmd_produce)

    p = sub.add_parser("train")
    _generator_args(p, payments=80_000, cards=6_000, days=21, seed=1)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("run-lite")
    p.add_argument("--follow", action="store_true", help="keep polling for new records")
    p.set_defaults(func=cmd_run_lite)

    sub.add_parser("gold").set_defaults(func=cmd_gold)
    sub.add_parser("report").set_defaults(func=cmd_report)

    p = sub.add_parser("spark-stream")
    p.add_argument("--source", choices=["kafka", "files"], default="kafka")
    p.add_argument("--available-now", action="store_true", help="process what is there, build gold, then stop")
    p.set_defaults(func=cmd_spark_stream)

    p = sub.add_parser("spark-gold")
    p.add_argument("--every", type=int, default=0, help="repeat every N seconds (0 = once)")
    p.set_defaults(func=cmd_spark_gold)

    sub.add_parser("spark-warmup").set_defaults(func=cmd_spark_warmup)
    sub.add_parser("reset").set_defaults(func=cmd_reset)

    args = parser.parse_args(argv)
    args.func(args, get_settings())


if __name__ == "__main__":
    main()
