from __future__ import annotations

import sys
from pathlib import Path

import pytest

STUDY_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = STUDY_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@pytest.fixture(scope="session")
def study_dir() -> Path:
    return STUDY_DIR
