"""Shared pytest configuration and fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.main import app  # noqa: E402
from src.preprocessing import OUTPUT_PATH as PROCESSED_DATA_PATH  # noqa: E402


@pytest.fixture(scope="session")
def processed_df() -> pd.DataFrame:
    """Load the regenerated processed dataset once per test session."""
    return pd.read_csv(PROCESSED_DATA_PATH, parse_dates=["timestamp"])


@pytest.fixture(scope="session")
def api_client() -> TestClient:
    """Reusable FastAPI TestClient instance."""
    return TestClient(app)
