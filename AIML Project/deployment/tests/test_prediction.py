"""Tests for loading the saved model/scaler and preparing inference inputs."""

import math
from pathlib import Path

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler

from app.config import FEATURE_NAMES, SCALER_PATH
from app.model_loader import load_artifacts
from app.predictor import predict_weather, prepare_features


def test_loads_trained_random_forest(artifacts) -> None:
    assert isinstance(artifacts.model, RandomForestClassifier)
    assert tuple(artifacts.model.feature_names_in_) == FEATURE_NAMES


def test_loads_fitted_preprocessor(artifacts) -> None:
    assert isinstance(artifacts.scaler, MinMaxScaler)
    assert tuple(artifacts.scaler.feature_names_in_) == FEATURE_NAMES
    assert artifacts.scaler.n_features_in_ == len(FEATURE_NAMES)


def test_missing_model_artifact_fails_explicitly(tmp_path: Path) -> None:
    missing_model = tmp_path / "missing_model.joblib"
    with pytest.raises(FileNotFoundError, match="Required inference artifact"):
        load_artifacts(model_path=missing_model, scaler_path=SCALER_PATH)


def test_valid_prediction_uses_raw_weather_features(artifacts, weather_sample) -> None:
    result = predict_weather(weather_sample, artifacts)
    assert result["prediction"] in (0, 1)
    assert result["label"] in ("No Rain", "Rain")
    assert math.isfinite(float(result["rain_probability"]))
    assert 0.0 <= result["rain_probability"] <= 1.0


def test_preparation_preserves_the_model_feature_order(weather_sample) -> None:
    reversed_payload = dict(reversed(list(weather_sample.items())))
    prepared = prepare_features(reversed_payload)
    assert isinstance(prepared, pd.DataFrame)
    assert tuple(prepared.columns) == FEATURE_NAMES
    assert prepared.shape == (1, len(FEATURE_NAMES))


def test_missing_feature_is_rejected(weather_sample) -> None:
    incomplete = dict(weather_sample)
    incomplete.pop(FEATURE_NAMES[0])
    with pytest.raises(ValueError, match="missing features"):
        prepare_features(incomplete)


@pytest.mark.parametrize(
    "invalid_value",
    [True, "warm", None, float("nan"), float("inf"), float("-inf")],
)
def test_invalid_feature_values_are_rejected(weather_sample, invalid_value) -> None:
    invalid = dict(weather_sample)
    invalid[FEATURE_NAMES[0]] = invalid_value
    with pytest.raises(ValueError, match="finite numeric"):
        prepare_features(invalid)


def test_unexpected_feature_is_rejected(weather_sample) -> None:
    invalid = {**weather_sample, "RainTomorrow": 0}
    with pytest.raises(ValueError, match="unexpected features"):
        prepare_features(invalid)
