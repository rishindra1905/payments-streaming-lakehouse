"""A tiny file-based stand-in for a Kafka topic, used when Kafka is not running.

A topic is a folder of immutable segment files (`segment-000001.jsonl`, one JSON record per line).
Producers only ever add new segments, written to a temp file and renamed, so a reader never sees a
half-written file. Readers keep their own position (segment and line), like a Kafka consumer offset.
Spark's file source can read the same folder, which is how the Spark job is tested without Kafka.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

SEGMENT_STRIDE = 10_000_000  # offset = segment number * stride + line number


@dataclass(frozen=True)
class Position:
    segment: int = 0  # next segment to read
    line: int = 0  # next line inside that segment


class FileTopic:
    def __init__(self, topics_dir: Path, name: str):
        self.name = name
        self.dir = topics_dir / name
        self.dir.mkdir(parents=True, exist_ok=True)

    def segments(self) -> list[Path]:
        return sorted(self.dir.glob("segment-*.jsonl"))

    def append(self, values: list[str]) -> Path | None:
        if not values:
            return None
        existing = self.segments()
        number = int(existing[-1].stem.split("-")[1]) + 1 if existing else 1
        path = self.dir / f"segment-{number:06d}.jsonl"
        tmp = self.dir / f".{path.name}.tmp"
        tmp.write_text("".join(v.replace("\n", " ") + "\n" for v in values), encoding="utf-8")
        os.replace(tmp, path)
        return path

    def read(self, position: Position, max_records: int) -> tuple[list[tuple[str, int, str]], Position]:
        """Up to max_records (segment name, offset, value) from position, and the position after them."""
        out: list[tuple[str, int, str]] = []
        pos = position
        for path in self.segments():
            number = int(path.stem.split("-")[1])
            if number < pos.segment:
                continue
            start = pos.line if number == pos.segment else 0
            lines = path.read_text(encoding="utf-8").splitlines()
            take = lines[start : start + (max_records - len(out))]
            out += [(path.name, number * SEGMENT_STRIDE + start + i, v) for i, v in enumerate(take)]
            end = start + len(take)
            pos = Position(number, end) if end < len(lines) else Position(number + 1, 0)
            if len(out) >= max_records:
                break
        return out, pos


class CheckpointStore:
    """Consumer positions, one small JSON file per topic, replaced atomically on commit."""

    def __init__(self, directory: Path):
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)

    def load(self, topic: str) -> Position:
        path = self.dir / f"{topic}.json"
        if not path.exists():
            return Position()
        return Position(**json.loads(path.read_text(encoding="utf-8")))

    def commit(self, topic: str, position: Position) -> None:
        path = self.dir / f"{topic}.json"
        tmp = self.dir / f".{topic}.json.tmp"
        tmp.write_text(json.dumps({"segment": position.segment, "line": position.line}), encoding="utf-8")
        os.replace(tmp, path)
