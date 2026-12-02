"""Settings, read from environment variables (and a local .env file, if there is one)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PAYMENTS_TOPIC = "payments"
CHARGEBACKS_TOPIC = "chargebacks"


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Read KEY=VALUE lines from .env into os.environ. Variables already set win.

    A tiny reader instead of python-dotenv, to keep the dependency list short.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    kafka_bootstrap: str
    model_path: Path
    max_records_per_batch: int
    cost_ratio: float

    @property
    def lake_dir(self) -> Path:
        return self.data_dir / "lake"

    @property
    def topics_dir(self) -> Path:
        return self.data_dir / "topics"

    @property
    def checkpoints_dir(self) -> Path:
        return self.data_dir / "checkpoints"

    def table(self, layer: str, name: str) -> Path:
        """Path of a Delta table, e.g. table("silver", "payments") -> data/lake/silver/payments."""
        return self.lake_dir / layer / name


def get_settings() -> Settings:
    load_dotenv()
    return Settings(
        data_dir=Path(os.environ.get("LAKEHOUSE_DATA_DIR", ROOT / "data")).resolve(),
        kafka_bootstrap=os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
        model_path=Path(os.environ.get("MODEL_PATH", ROOT / "models" / "fraud_model.json")),
        max_records_per_batch=int(os.environ.get("MAX_RECORDS_PER_BATCH", "2000")),
        cost_ratio=float(os.environ.get("FN_FP_COST_RATIO", "10")),
    )
