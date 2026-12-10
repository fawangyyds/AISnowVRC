import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]


def pytest_configure(config):
    # pytest's own tmp_path lands in the system temp dir, which the sandbox blocks.
    config.option.basetemp = str(ROOT / ".tmp" / "pytest")


def pytest_sessionstart(session):
    (ROOT / ".tmp").mkdir(exist_ok=True)
