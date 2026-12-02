"""Small reference tables (currencies and merchants) shipped in config/ and joined in silver and gold."""

from __future__ import annotations

import csv
from functools import cache

from lakehouse.config import ROOT


@cache
def currencies() -> list[dict]:
    with (ROOT / "config" / "currencies.csv").open(encoding="utf-8") as f:
        return [{"currency": r["currency"], "usd_rate": float(r["usd_rate"])} for r in csv.DictReader(f)]


@cache
def merchants() -> list[dict]:
    with (ROOT / "config" / "merchants.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))
