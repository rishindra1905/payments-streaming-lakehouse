import json
from collections import Counter

from lakehouse.config import CHARGEBACKS_TOPIC, PAYMENTS_TOPIC
from lakehouse.generator import generate


def test_same_seed_same_data():
    a = generate(n_payments=500, n_cards=50, days=2, seed=3)
    b = generate(n_payments=500, n_cards=50, days=2, seed=3)
    assert a.stream == b.stream


def test_fraud_is_rare_but_present(small_dataset):
    share = sum(small_dataset.truth.values()) / len(small_dataset.truth)
    assert 0.002 < share < 0.03


def test_feed_is_messy_on_purpose(small_dataset):
    payments = small_dataset.topic(PAYMENTS_TOPIC)
    # producer retries: some records are sent twice
    assert any(count > 1 for count in Counter(payments).values())
    # malformed records that are not valid JSON objects, or are missing fields
    broken = 0
    for value in payments:
        try:
            if "amount" not in json.loads(value):
                broken += 1
        except ValueError:
            broken += 1
    assert broken > 0
    # late events: arrival order is not event-time order
    times = [json.loads(v)["event_ts"] for v in payments if v.startswith("{") and v.endswith("}")]
    assert times != sorted(times)


def test_chargebacks_point_at_real_payments(small_dataset):
    chargebacks = [json.loads(v) for v in small_dataset.topic(CHARGEBACKS_TOPIC)]
    assert chargebacks
    assert all(cb["event_id"] in small_dataset.truth for cb in chargebacks)
    fraud_claims = [cb for cb in chargebacks if cb["reason_code"].startswith("10.")]
    # most fraud claims are on real fraud, but not all (friendly fraud exists)
    assert sum(small_dataset.truth[cb["event_id"]] for cb in fraud_claims) / len(fraud_claims) > 0.7
