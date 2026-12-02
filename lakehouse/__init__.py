"""Payments streaming lakehouse: synthetic card payments into Delta bronze, silver and gold tables,
scored for fraud on the way in. Two engines share the same SQL: Spark (Kafka, Docker) and a light
DuckDB engine that runs anywhere Python does."""

__version__ = "0.1.0"
