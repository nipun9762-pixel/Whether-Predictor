"""Shared pytest fixtures for WeatherAI deployment tests."""

import sys
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
import pytest
from fastapi.testclient import TestClient

DEPLOYMENT_ROOT = Path(__file__).resolve().parents[1]
if str(DEPLOYMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPLOYMENT_ROOT))

from app.config import FEATURE_NAMES, TRAINING_DATA_PATH  # noqa: E402
from app.main import app  # noqa: E402
from app.model_loader import InferenceArtifacts, load_artifacts  # noqa: E402


@pytest.fixture(scope="session")
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def artifacts() -> InferenceArtifacts:
    return load_artifacts()


@pytest.fixture(scope="session")
def weather_sample() -> dict[str, Any]:
    raw_data = pd.read_csv(TRAINING_DATA_PATH)
    complete_rows = raw_data.dropna(subset=list(FEATURE_NAMES))
    if complete_rows.empty:
        pytest.fail("The raw weather dataset has no complete inference row.")
    row = complete_rows.iloc[0]
    return {feature: float(row[feature]) for feature in FEATURE_NAMES}
