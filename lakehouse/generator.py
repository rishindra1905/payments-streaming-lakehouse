"""Synthetic card payments and chargebacks. No real data is used anywhere in this project.

What the generator produces, and why:

- **Payments** from a fixed set of cards. Each card has a home country, a typical spend and a few
  regular merchants, so "normal" has a shape a model can learn.
- **Fraud** on a small share of cards, in three patterns: card testing (a burst of tiny online
  charges, then a large one), account takeover (large, foreign, risky merchants, at night) and a
  quiet pattern that looks like normal spending, so the model can never be perfect.
- **Chargebacks** that arrive days later, for most fraud and a little legitimate spending. These are
  the only labels the pipeline ever sees, just like a real payments team.
- **Messy delivery**: late events, exact duplicates (a producer retry) and malformed records,
  so the pipeline has to dedupe, quarantine and handle out-of-order data.

The ground truth (`Dataset.truth`) is kept for tests only. The pipeline never reads it.
"""

from __future__ import annotations

import json
import math
import random
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from lakehouse.config import CHARGEBACKS_TOPIC, PAYMENTS_TOPIC
from lakehouse.reference import currencies, merchants

START = datetime(2026, 10, 1, tzinfo=UTC)
CARD_COUNTRIES = ["US", "CA", "GB", "DE", "FR", "IN", "MX"]
CARD_COUNTRY_WEIGHTS = [70, 7, 6, 4, 4, 6, 3]
CURRENCY_BY_COUNTRY = {"US": "USD", "CA": "CAD", "GB": "GBP", "DE": "EUR", "FR": "EUR", "IN": "INR", "MX": "MXN"}
# Typical ticket size by merchant category, as a multiplier on the card's own typical spend.
CATEGORY_SPEND = {
    "grocery": 1.0, "restaurant": 1.2, "fast_food": 0.35, "fuel": 1.0, "retail": 1.1, "electronics": 4.0,
    "rideshare": 0.5, "airline": 9.0, "hotel": 6.0, "direct_marketing": 0.8, "gambling": 1.5,
    "quasi_cash": 3.0, "money_transfer": 4.0,
}  # fmt: skip
HIGH_RISK_CATEGORIES = {"direct_marketing", "gambling", "quasi_cash", "money_transfer"}
# Visa-style reason codes: 10.x are fraud disputes, 13.x are customer disputes.
FRAUD_CODE_CARD_ABSENT = "10.4"
FRAUD_CODE_CARD_PRESENT = "10.3"
DISPUTE_CODES = ["13.1", "13.3"]
# Share of hours in the day (UTC) when people shop: quiet overnight, busy midday and evening.
HOUR_WEIGHTS = [1, 0.6, 0.4, 0.3, 0.3, 0.5, 1.5, 3, 4, 5, 5.5, 6, 6.5, 6, 5.5, 5.5, 6, 6.5, 7, 6.5, 5.5, 4, 3, 2]


@dataclass
class Card:
    card_id: str
    country: str
    typical_spend_usd: float
    regular_merchants: list[dict]


@dataclass
class Dataset:
    """Everything one generator run produced."""

    # (topic, key, value, arrival time) in the order a producer would send them.
    stream: list[tuple[str, str | None, str, datetime]] = field(default_factory=list)
    # Ground truth: event_id -> is fraud. For tests and offline checks only.
    truth: dict[str, bool] = field(default_factory=dict)

    def topic(self, name: str) -> list[str]:
        return [value for topic, _, value, _ in self.stream if topic == name]


def _iso(ts: datetime) -> str:
    return ts.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class Generator:
    def __init__(
        self,
        n_payments: int = 20_000,
        n_cards: int = 2_000,
        days: int = 7,
        fraud_card_rate: float = 0.015,
        seed: int = 42,
        start: datetime = START,
        late_rate: float = 0.03,
        duplicate_rate: float = 0.005,
        malformed_rate: float = 0.003,
    ):
        self.rng = random.Random(seed)
        self.n_payments = n_payments
        self.n_cards = n_cards
        self.days = days
        self.fraud_card_rate = fraud_card_rate
        self.start = start
        self.late_rate = late_rate
        self.duplicate_rate = duplicate_rate
        self.malformed_rate = malformed_rate
        self.merchants = merchants()
        self.usd_rate = {c["currency"]: c["usd_rate"] for c in currencies()}
        self.by_country: dict[str, list[dict]] = {}
        for m in self.merchants:
            self.by_country.setdefault(m["merchant_country"], []).append(m)
        self.risky = [m for m in self.merchants if m["category"] in HIGH_RISK_CATEGORIES]
        self.online_small = [m for m in self.merchants if m["category"] in {"direct_marketing", "retail"}]
        self.big_ticket = [m for m in self.merchants if m["category"] in {"electronics", "quasi_cash"}]

    # ---- building blocks ---------------------------------------------------------------------

    def _uuid(self) -> str:
        return str(uuid.UUID(int=self.rng.getrandbits(128), version=4))

    def _random_time(self) -> datetime:
        day = self.rng.randrange(self.days)
        hour = self.rng.choices(range(24), weights=HOUR_WEIGHTS)[0]
        return self.start + timedelta(days=day, hours=hour, seconds=self.rng.uniform(0, 3600))

    def _cards(self) -> list[Card]:
        cards = []
        for i in range(self.n_cards):
            country = self.rng.choices(CARD_COUNTRIES, weights=CARD_COUNTRY_WEIGHTS)[0]
            local = self.by_country.get(country) or self.merchants
            everyday = [m for m in local if m["category"] not in HIGH_RISK_CATEGORIES] or local
            cards.append(
                Card(
                    card_id=f"card_{i:05d}",
                    country=country,
                    typical_spend_usd=math.exp(self.rng.gauss(math.log(35), 0.5)),
                    regular_merchants=self.rng.sample(everyday, k=min(len(everyday), self.rng.randint(4, 12))),
                )
            )
        return cards

    def _payment(self, card: Card, merchant: dict, ts: datetime, amount_usd: float, channel: str | None = None) -> dict:
        # Paid in the merchant's local currency.
        currency = CURRENCY_BY_COUNTRY[merchant["merchant_country"]]
        amount = round(max(amount_usd, 0.5) / self.usd_rate[currency], 2)
        return {
            "event_id": self._uuid(),
            "event_ts": _iso(ts),
            "card_id": card.card_id,
            "card_country": card.country,
            "merchant_id": merchant["merchant_id"],
            "mcc": merchant["mcc"],
            "amount": amount,
            "currency": currency,
            "country": merchant["merchant_country"],
            "channel": channel or merchant["channel"],
        }

    def _legit(self, card: Card, ts: datetime) -> dict:
        roll = self.rng.random()
        if roll < 0.72:
            merchant = self.rng.choice(card.regular_merchants)
        elif roll < 0.95:
            merchant = self.rng.choice(self.by_country.get(card.country) or self.merchants)
        else:  # travel or a foreign web shop: legitimate, but looks a bit like fraud
            merchant = self.rng.choice(self.merchants)
        spend = card.typical_spend_usd * CATEGORY_SPEND[merchant["category"]]
        amount = math.exp(self.rng.gauss(math.log(spend), 0.6))
        return self._payment(card, merchant, ts, amount)

    def _fraud_burst(self, card: Card) -> list[dict]:
        """A burst of fraudulent payments on one compromised card."""
        t = self._random_time()
        pattern = self.rng.choices(["card_testing", "takeover", "quiet"], weights=[50, 35, 15])[0]
        events = []
        if pattern == "card_testing":
            for _ in range(self.rng.randint(4, 10)):
                t += timedelta(seconds=self.rng.uniform(10, 90))
                events.append(self._payment(card, self.rng.choice(self.online_small), t, self.rng.uniform(0.5, 4), "ecommerce"))
            for _ in range(self.rng.randint(1, 3)):
                t += timedelta(minutes=self.rng.uniform(1, 20))
                events.append(self._payment(card, self.rng.choice(self.big_ticket), t, self.rng.uniform(300, 2500), "ecommerce"))
        elif pattern == "takeover":
            t = t.replace(hour=self.rng.choice([0, 1, 2, 3, 4, 22, 23]))
            for _ in range(self.rng.randint(2, 5)):
                t += timedelta(minutes=self.rng.uniform(2, 40))
                foreign = [m for m in self.risky + self.big_ticket if m["merchant_country"] != card.country]
                pool = foreign if self.rng.random() < 0.6 and foreign else self.risky + self.big_ticket
                amount = card.typical_spend_usd * self.rng.uniform(5, 20)
                events.append(self._payment(card, self.rng.choice(pool), t, amount, "ecommerce"))
        else:  # quiet: ordinary merchants, ordinary amounts
            for _ in range(self.rng.randint(1, 3)):
                t += timedelta(hours=self.rng.uniform(0.5, 8))
                merchant = self.rng.choice(card.regular_merchants)
                amount = card.typical_spend_usd * CATEGORY_SPEND[merchant["category"]] * self.rng.uniform(1, 3)
                events.append(self._payment(card, merchant, t, amount))
        return events

    def _chargeback(self, payment: dict, reason_code: str) -> dict:
        ts = datetime.fromisoformat(payment["event_ts"].replace("Z", "+00:00"))
        return {
            "chargeback_id": self._uuid(),
            "event_id": payment["event_id"],
            "card_id": payment["card_id"],
            "amount": payment["amount"],
            "currency": payment["currency"],
            "reason_code": reason_code,
            "chargeback_ts": _iso(ts + timedelta(days=self.rng.uniform(2, 30))),
        }

    def _malformed(self, payment: dict) -> str:
        """One of the ways a real feed goes wrong."""
        kind = self.rng.choice(["missing_amount", "negative_amount", "bad_currency", "bad_timestamp", "truncated"])
        broken = dict(payment)
        if kind == "missing_amount":
            broken.pop("amount")
        elif kind == "negative_amount":
            broken["amount"] = -abs(broken["amount"])
        elif kind == "bad_currency":
            broken["currency"] = "XXX"
        elif kind == "bad_timestamp":
            broken["event_ts"] = "31/11/2026 25:61"
        else:
            text = json.dumps(broken)
            return text[: len(text) // 2]
        return json.dumps(broken)

    # ---- the whole run -----------------------------------------------------------------------

    def generate(self) -> Dataset:
        cards = self._cards()
        n_fraud_cards = max(1, round(self.n_cards * self.fraud_card_rate))
        compromised = self.rng.sample(cards, k=n_fraud_cards)

        payments: list[tuple[dict, bool]] = []
        for card in compromised:
            payments += [(p, True) for p in self._fraud_burst(card)]
        weights = [c.typical_spend_usd**0.3 for c in cards]  # some cards are used more than others
        for card in self.rng.choices(cards, weights=weights, k=self.n_payments - len(payments)):
            payments.append((self._legit(card, self._random_time()), False))

        out = Dataset()
        sends: list[tuple[datetime, int, str, str | None, str]] = []  # (arrival, tiebreak, topic, key, value)

        def send(arrival: datetime, topic: str, key: str | None, value: str) -> None:
            sends.append((arrival, len(sends), topic, key, value))

        for payment, is_fraud in payments:
            out.truth[payment["event_id"]] = is_fraud
            event_ts = datetime.fromisoformat(payment["event_ts"].replace("Z", "+00:00"))
            arrival = event_ts + timedelta(seconds=self.rng.uniform(0.05, 2))
            if self.rng.random() < self.late_rate:  # delayed in transit: arrives after later events
                arrival += timedelta(minutes=self.rng.uniform(2, 30))
            roll = self.rng.random()
            if roll < self.malformed_rate:
                send(arrival, PAYMENTS_TOPIC, payment["card_id"], self._malformed(payment))
                continue
            value = json.dumps(payment)
            send(arrival, PAYMENTS_TOPIC, payment["card_id"], value)
            if roll < self.malformed_rate + self.duplicate_rate:  # producer retry: same event twice
                send(arrival + timedelta(seconds=self.rng.uniform(1, 60)), PAYMENTS_TOPIC, payment["card_id"], value)

            # Chargebacks: most fraud is disputed (tiny card-testing charges less often), a little
            # legitimate spending is disputed too, sometimes wrongly coded as fraud ("friendly fraud").
            usd = payment["amount"] * self.usd_rate[payment["currency"]]
            if is_fraud and self.rng.random() < (0.5 if usd < 5 else 0.85):
                code = FRAUD_CODE_CARD_ABSENT if payment["channel"] == "ecommerce" else FRAUD_CODE_CARD_PRESENT
                chargeback = self._chargeback(payment, code)
            elif not is_fraud and self.rng.random() < 0.0025:
                code = FRAUD_CODE_CARD_ABSENT if self.rng.random() < 0.25 else self.rng.choice(DISPUTE_CODES)
                chargeback = self._chargeback(payment, code)
            else:
                continue
            cb_ts = datetime.fromisoformat(chargeback["chargeback_ts"].replace("Z", "+00:00"))
            send(cb_ts, CHARGEBACKS_TOPIC, chargeback["card_id"], json.dumps(chargeback))

        sends.sort()
        out.stream = [(topic, key, value, arrival) for arrival, _, topic, key, value in sends]
        return out


def generate(**kwargs) -> Dataset:
    return Generator(**kwargs).generate()
