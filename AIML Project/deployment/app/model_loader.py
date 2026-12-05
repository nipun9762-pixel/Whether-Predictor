"""Load and validate the approved model and its matching fitted scaler."""

from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Any

import joblib
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler

from app.config import FEATURE_NAMES, MODEL_PATH, SCALER_PATH


@dataclass(frozen=True)
class InferenceArtifacts:
    model: RandomForestClassifier
    scaler: MinMaxScaler


def load_artifacts(
    model_path: Path = MODEL_PATH,
    scaler_path: Path = SCALER_PATH,
) -> InferenceArtifacts:
    """Load artifacts and fail clearly when files or compatibility checks fail."""
    for artifact_path in (model_path, scaler_path):
        if not artifact_path.is_file():
            raise FileNotFoundError(f"Required inference artifact not found: {artifact_path}")

    if sklearn.__version__ != "1.9.1":
        raise RuntimeError(
            "Runtime scikit-learn version does not match the model artifact: "
            f"expected 1.9.1, found {sklearn.__version__}. Model loading was skipped."
        )

    try:
        model: Any = joblib.load(model_path)
    except (
        ImportError,
        ModuleNotFoundError,
        ValueError,
        AttributeError,
        EOFError,
        pickle.UnpicklingError,
    ) as exc:
        raise RuntimeError(
            "Could not load the trained model. Use the scikit-learn version "
            "recorded by the artifact (1.9.1); the model was not retrained."
        ) from exc

    try:
        scaler: Any = joblib.load(scaler_path)
    except (
        ImportError,
        ModuleNotFoundError,
        ValueError,
        AttributeError,
        EOFError,
        pickle.UnpicklingError,
    ) as exc:
        raise RuntimeError(f"Could not load the fitted scaler: {scaler_path}") from exc

    if not isinstance(model, RandomForestClassifier):
        raise TypeError(
            f"Expected a RandomForestClassifier, received {type(model).__name__}."
        )
    if not isinstance(scaler, MinMaxScaler):
        raise TypeError(f"Expected a MinMaxScaler, received {type(scaler).__name__}.")

    model_features = tuple(getattr(model, "feature_names_in_", ()))
    scaler_features = tuple(getattr(scaler, "feature_names_in_", ()))
    if model_features != FEATURE_NAMES:
        raise ValueError(f"Model feature order mismatch: {model_features!r}")
    if scaler_features != FEATURE_NAMES:
        raise ValueError(f"Scaler feature order mismatch: {scaler_features!r}")
    if model.n_features_in_ != len(FEATURE_NAMES):
        raise ValueError(f"Model expects {model.n_features_in_} features, not 10.")
    if scaler.n_features_in_ != len(FEATURE_NAMES):
        raise ValueError(f"Scaler expects {scaler.n_features_in_} features, not 10.")
    if not hasattr(model, "predict_proba"):
        raise TypeError("The selected model does not provide predict_proba().")

    return InferenceArtifacts(model=model, scaler=scaler)
