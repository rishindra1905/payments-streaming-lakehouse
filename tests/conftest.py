from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from lakehouse.config import ROOT, Settings
from lakehouse.generator import generate
from lakehouse.model import FraudModel


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        kafka_bootstrap="localhost:9092",
        model_path=ROOT / "models" / "fraud_model.json",
        max_records_per_batch=500,
        cost_ratio=10.0,
    )


@pytest.fixture(scope="session")
def model() -> FraudModel:
    return FraudModel.load(ROOT / "models" / "fraud_model.json")


@pytest.fixture(scope="session")
def small_dataset():
    return generate(n_payments=3_000, n_cards=300, days=3, seed=11)


def payment(event_id: str, seconds: float, card: str = "card_1", amount: float = 10.0, **overrides) -> str:
    """A hand-made payment `seconds` after 2026-10-05 12:00 UTC."""
    ts = datetime(2026, 10, 5, 12, tzinfo=UTC) + timedelta(seconds=seconds)
    event = {
        "event_id": event_id,
        "event_ts": ts.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        "card_id": card,
        "card_country": "US",
        "merchant_id": "m_0002",
        "mcc": "5411",
        "amount": amount,
        "currency": "USD",
        "country": "US",
        "channel": "card_present",
    }
    event.update(overrides)
    return json.dumps({k: v for k, v in event.items() if v is not ...})


def records(values: list[str], start: int = 0) -> list[tuple[str, int, str]]:
    return [("test", start + i, v) for i, v in enumerate(values)]
