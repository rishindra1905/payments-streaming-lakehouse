"""One command per common task, on Windows, macOS and Linux alike.

    python run.py setup      create .venv and install the light engine, tests and lint tools
    python run.py demo       generate data, stream it through bronze/silver/gold with the light engine, print a report
    python run.py test       lint and unit tests
    python run.py train      retrain the fraud model (models/fraud_model.json)
    python run.py report     print what is in the lake
    python run.py up         Kafka + Spark in Docker (needs Docker Desktop)
    python run.py down       stop the Docker services
    python run.py reset      delete local data (topics, checkpoints, lake)

(Plain Python instead of a Makefile, because `make` is not installed on Windows.)
"""

from __future__ import annotations

import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
BIN = VENV / ("Scripts" if os.name == "nt" else "bin")
PY = BIN / ("python.exe" if os.name == "nt" else "python")


def sh(*cmd, env=None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=ROOT, env={**os.environ, **(env or {})}, check=True)


def require_venv():
    if not PY.exists():
        sys.exit("Run `python run.py setup` first.")


def setup():
    if sys.version_info < (3, 11):  # noqa: UP036 (run.py may be started by an older system Python)
        sys.exit("Python 3.11 or newer is needed.")
    if not PY.exists():
        venv.create(VENV, with_pip=True)
    sh(PY, "-m", "pip", "install", "--upgrade", "pip")
    sh(PY, "-m", "pip", "install", "-r", "requirements-dev.txt")


def demo():
    require_venv()
    sh(PY, "-m", "lakehouse", "reset")
    sh(PY, "-m", "lakehouse", "generate")
    sh(PY, "-m", "lakehouse", "run-lite")
    sh(PY, "-m", "lakehouse", "report")


def test():
    require_venv()
    sh(PY, "-m", "ruff", "check", ".")
    sh(PY, "-m", "pytest", "-q")


def train():
    require_venv()
    sh(PY, "-m", "lakehouse", "train")


def report():
    require_venv()
    sh(PY, "-m", "lakehouse", "report")


def up():
    sh("docker", "compose", "up", "--build", "-d")
    print("Spark UI: http://localhost:4040   Follow the job: docker compose logs -f spark-stream")
    print("See the lake fill up: python run.py report   (or py run.py report on Windows)")


def down():
    sh("docker", "compose", "down")


def reset():
    require_venv()
    sh(PY, "-m", "lakehouse", "reset")


TASKS = {"setup": setup, "demo": demo, "test": test, "train": train, "report": report, "up": up, "down": down, "reset": reset}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in TASKS:
        sys.exit(__doc__)
    TASKS[sys.argv[1]]()
