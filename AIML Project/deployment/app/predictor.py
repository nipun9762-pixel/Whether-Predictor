"""Validate raw weather features, scale them, and call the trained classifier."""

import math
from numbers import Real
from typing import Any, Mapping

import pandas as pd

from app.config import FEATURE_NAMES
from app.model_loader import InferenceArtifacts


def prepare_features(payload: Mapping[str, Any]) -> pd.DataFrame:
    """Return one validated, ordered row of raw numeric model features."""
    if not isinstance(payload, Mapping):
        raise TypeError("Prediction input must be a mapping of feature names to values.")

    missing = [name for name in FEATURE_NAMES if name not in payload]
    extra = sorted(set(payload) - set(FEATURE_NAMES))
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing features: {', '.join(missing)}")
        if extra:
            details.append(f"unexpected features: {', '.join(extra)}")
        raise ValueError("Invalid prediction input (" + "; ".join(details) + ").")

    values = []
    for name in FEATURE_NAMES:
        value = payload[name]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a finite numeric value.")
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise ValueError(f"{name} must be a finite numeric value.")
        values.append(numeric_value)

    return pd.DataFrame([values], columns=FEATURE_NAMES)


def predict_weather(
    payload: Mapping[str, Any],
    artifacts: InferenceArtifacts,
) -> dict[str, int | float | str]:
    """Predict RainTomorrow after applying the recovered training scaler."""
    raw_features = prepare_features(payload)
    scaled_features = pd.DataFrame(
        artifacts.scaler.transform(raw_features),
        columns=FEATURE_NAMES,
    )
    prediction = int(artifacts.model.predict(scaled_features)[0])
    classes = list(artifacts.model.classes_)
    if 1 not in classes:
        raise ValueError("Loaded model does not contain the RainTomorrow=1 class.")

    positive_probability = float(
        artifacts.model.predict_proba(scaled_features)[0][classes.index(1)]
    )
    return {
        "prediction": prediction,
        "label": "Rain" if prediction == 1 else "No Rain",
        "rain_probability": positive_probability,
    }
