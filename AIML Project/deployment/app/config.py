"""Shared paths and feature contract for WeatherAI inference artifacts."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEPLOYMENT_ROOT = PROJECT_ROOT / "deployment"
ARTIFACTS_DIR = DEPLOYMENT_ROOT / "artifacts"


def _configured_path(environment_variable: str, default: Path) -> Path:
    value = os.getenv(environment_variable)
    if value is None:
        return default
    configured = Path(value).expanduser()
    return configured if configured.is_absolute() else DEPLOYMENT_ROOT / configured


MODEL_PATH = _configured_path(
    "WEATHERAI_MODEL_PATH",
    ARTIFACTS_DIR / "random_forest_model.joblib",
)
SCALER_PATH = _configured_path(
    "WEATHERAI_SCALER_PATH",
    ARTIFACTS_DIR / "minmax_scaler.joblib",
)
METADATA_PATH = _configured_path(
    "WEATHERAI_METADATA_PATH",
    ARTIFACTS_DIR / "random_forest_metadata.json",
)
TRAINING_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "weatherAUS.csv"
PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "results" / "outputs" / "weatherAUS_final_processed.csv"
)
METRICS_PATH = PROJECT_ROOT / "results" / "outputs" / "random_forest_metrics.json"

MODEL_NAME = "Random Forest Classifier"
TARGET_NAME = "RainTomorrow"
FEATURE_NAMES = (
    "MinTemp",
    "MaxTemp",
    "Rainfall",
    "Sunshine",
    "WindGustSpeed",
    "Humidity9am",
    "Humidity3pm",
    "Pressure3pm",
    "Cloud9am",
    "Cloud3pm",
)
