"""Write config/merchants.csv: 300 made-up merchants used by the generator and the gold layer.

Run once; the output is committed so every run uses the same reference data.
    python scripts/make_merchants.py
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

# (mcc, category, typical channel, name words)
CATEGORIES = [
    ("5411", "grocery", "card_present", ["Fresh Market", "Corner Grocery", "Green Basket", "Daily Foods"]),
    ("5812", "restaurant", "card_present", ["Bistro", "Kitchen", "Grill House", "Tandoor"]),
    ("5814", "fast_food", "card_present", ["Burger Stop", "Taco Spot", "Noodle Bar", "Pizza Corner"]),
    ("5541", "fuel", "card_present", ["Fuel Stop", "Gas & Go", "Highway Fuel"]),
    ("5999", "retail", "card_present", ["General Store", "Home Goods", "Variety Shop"]),
    ("5732", "electronics", "ecommerce", ["Gadget Hub", "Tech World", "Electro Mart"]),
    ("4121", "rideshare", "ecommerce", ["City Rides", "Quick Cab"]),
    ("4511", "airline", "ecommerce", ["Sky Air", "Coastal Airways"]),
    ("7011", "hotel", "ecommerce", ["Harbor Hotel", "Lakeside Inn"]),
    ("5967", "direct_marketing", "ecommerce", ["Offer Club", "Deal Direct"]),
    ("7995", "gambling", "ecommerce", ["Lucky Bets", "Jackpot Online"]),
    ("6051", "quasi_cash", "ecommerce", ["Coin Exchange", "Prepaid Hub"]),
    ("4829", "money_transfer", "ecommerce", ["Send Money Fast", "Global Remit"]),
]
# Most merchants are big-volume everyday categories.
CATEGORY_WEIGHTS = [22, 16, 14, 8, 10, 6, 5, 3, 4, 3, 3, 3, 3]
COUNTRIES = ["US", "CA", "GB", "DE", "FR", "IN", "MX"]
COUNTRY_WEIGHTS = [60, 8, 8, 6, 6, 7, 5]


def build_merchants(n: int = 300, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    merchants = []
    for i in range(n):
        mcc, category, channel, words = rng.choices(CATEGORIES, weights=CATEGORY_WEIGHTS)[0]
        country = rng.choices(COUNTRIES, weights=COUNTRY_WEIGHTS)[0]
        merchants.append(
            {
                "merchant_id": f"m_{i:04d}",
                "merchant_name": f"{rng.choice(words)} #{rng.randint(1, 99)}",
                "mcc": mcc,
                "category": category,
                "channel": channel,
                "merchant_country": country,
            }
        )
    return merchants


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "config" / "merchants.csv"
    rows = build_merchants()
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} merchants to {out}")
