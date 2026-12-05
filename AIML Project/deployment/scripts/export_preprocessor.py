"""Reconstruct and export the original group's fitted MinMaxScaler."""

import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import MinMaxScaler

DEPLOYMENT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOYMENT_ROOT))

from app.config import (  # noqa: E402
    FEATURE_NAMES,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_NAME,
    MODEL_PATH,
    PROCESSED_DATA_PATH,
    SCALER_PATH,
    TARGET_NAME,
    TRAINING_DATA_PATH,
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as artifact_file:
        for chunk in iter(lambda: artifact_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _preprocess_training_features(raw_data: pd.DataFrame) -> pd.DataFrame:
    """Mirror the saved group pipeline through feature selection, before scaling."""
    cleaned = raw_data.copy()

    numeric_columns = cleaned.select_dtypes(include=["number"]).columns
    for column in numeric_columns:
        cleaned[column] = cleaned[column].fillna(cleaned[column].median())

    categorical_columns = cleaned.select_dtypes(include=["object"]).columns
    for column in categorical_columns:
        modes = cleaned[column].mode()
        if modes.empty:
            raise ValueError(f"Cannot reproduce mode imputation for {column}.")
        cleaned[column] = cleaned[column].fillna(modes[0])

    cleaned["Date"] = pd.to_datetime(cleaned["Date"])
    cleaned["Year"] = cleaned["Date"].dt.year
    cleaned["Month"] = cleaned["Date"].dt.month
    cleaned["Day"] = cleaned["Date"].dt.day
    cleaned = cleaned.drop(columns=["Date"])

    categorical_features = [
        "Location",
        "WindGustDir",
        "WindDir9am",
        "WindDir3pm",
        "RainToday",
    ]
    encoded = pd.get_dummies(
        cleaned,
        columns=categorical_features,
        drop_first=True,
        dtype=int,
    )

    q1 = encoded["Rainfall"].quantile(0.25)
    q3 = encoded["Rainfall"].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    filtered = encoded[
        (encoded["Rainfall"] >= lower_bound)
        & (encoded["Rainfall"] <= upper_bound)
    ].copy()

    selected_columns = [*FEATURE_NAMES, TARGET_NAME]
    selected = filtered[selected_columns].copy()
    if selected[TARGET_NAME].dtype == "object" or selected[TARGET_NAME].isin(
        ["No", "Yes"]
    ).any():
        selected[TARGET_NAME] = selected[TARGET_NAME].map({"No": 0, "Yes": 1})
    if selected[TARGET_NAME].isna().any():
        raise ValueError("RainTomorrow contains missing or unmapped target values.")
    return selected.loc[:, FEATURE_NAMES]


def export_preprocessor() -> dict[str, object]:
    """Fit the scaler using the full original preprocessing output, then verify it."""
    if not TRAINING_DATA_PATH.is_file():
        raise FileNotFoundError(f"Raw dataset not found: {TRAINING_DATA_PATH}")
    if not PROCESSED_DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Original processed training data not found: {PROCESSED_DATA_PATH}"
        )
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Deployment model copy not found: {MODEL_PATH}. "
            "Copy the original trained model into deployment/artifacts first."
        )

    if sklearn.__version__ != "1.9.1":
        raise RuntimeError(
            "The saved Random Forest records scikit-learn 1.9.1; "
            f"the active runtime is {sklearn.__version__}. No model was retrained."
        )
    try:
        model = joblib.load(MODEL_PATH)
    except (ImportError, ModuleNotFoundError, ValueError, AttributeError, EOFError) as exc:
        raise RuntimeError(
            "Could not load the saved Random Forest under scikit-learn "
            f"{sklearn.__version__}. No model was retrained."
        ) from exc
    model_features = tuple(getattr(model, "feature_names_in_", ()))
    if model_features != FEATURE_NAMES:
        raise ValueError(f"Saved model feature order mismatch: {model_features!r}")

    training = pd.read_csv(TRAINING_DATA_PATH)
    original_features = _preprocess_training_features(training)
    if tuple(original_features.columns) != model_features:
        raise ValueError("Reconstructed feature order does not match the trained model.")

    scaler = MinMaxScaler()
    scaler.fit(original_features)

    processed = pd.read_csv(PROCESSED_DATA_PATH)
    expected_columns = [*FEATURE_NAMES, TARGET_NAME]
    if processed.columns.tolist() != expected_columns:
        raise ValueError(
            "Saved processed CSV columns differ from the expected training schema."
        )
    if len(processed) != len(original_features):
        raise ValueError(
            "Reconstructed training row count differs from the original processed "
            f"CSV ({len(original_features)} != {len(processed)})."
        )

    reconstructed_scaled = scaler.transform(original_features)
    saved_scaled = processed.loc[:, FEATURE_NAMES].to_numpy(dtype=float)
    if not np.allclose(reconstructed_scaled, saved_scaled, rtol=1e-10, atol=1e-12):
        max_error = float(np.max(np.abs(reconstructed_scaled - saved_scaled)))
        raise ValueError(
            "Reconstructed scaler output does not match the original processed CSV; "
            f"maximum absolute difference is {max_error:.3g}. Artifacts not written."
        )

    expected_target = processed[TARGET_NAME].to_numpy(dtype=int)
    reconstructed_target = pd.read_csv(TRAINING_DATA_PATH)[TARGET_NAME]
    target_mode = reconstructed_target.mode()
    reconstructed_target = reconstructed_target.fillna(target_mode[0]).map(
        {"No": 0, "Yes": 1}
    )
    q1 = training["Rainfall"].fillna(training["Rainfall"].median()).quantile(0.25)
    q3 = training["Rainfall"].fillna(training["Rainfall"].median()).quantile(0.75)
    rainfall = training["Rainfall"].fillna(training["Rainfall"].median())
    keep = rainfall.between(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
    if not np.array_equal(reconstructed_target.loc[keep].to_numpy(), expected_target):
        raise ValueError(
            "Reconstructed target labels do not match the original processed CSV."
        )

    SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    metadata = {
        "model_name": MODEL_NAME,
        "target": TARGET_NAME,
        "feature_names": list(FEATURE_NAMES),
        "feature_order": list(FEATURE_NAMES),
        "model_artifact": MODEL_PATH.name,
        "model_sha256": _sha256_file(MODEL_PATH),
        "scaler_artifact": SCALER_PATH.name,
        "scaler_sha256": _sha256_file(SCALER_PATH),
        "scaler_type": "sklearn.preprocessing.MinMaxScaler",
        "scikit_learn_version": sklearn.__version__,
        "python_version": sys.version.split()[0],
        "runtime_dependencies": {
            package: importlib.metadata.version(package)
            for package in ("numpy", "pandas", "joblib", "scikit-learn", "scipy")
        },
        "scaler_training_rows": int(len(original_features)),
        "training_metrics": metrics,
        "preprocessing": {
            "numeric_missing_values": "median, fitted on the full raw dataset",
            "categorical_missing_values": "mode, fitted on the full raw dataset",
            "date_features": ["Year", "Month", "Day"],
            "categorical_encoding": "pandas.get_dummies(drop_first=True)",
            "outlier_filter": "Rainfall IQR rule from original group pipeline",
            "scaling": "MinMaxScaler fitted on selected numeric features",
        },
        "data_leakage_note": (
            "The original project fits its scaler before the train-test split. "
            "This lets held-out feature distributions influence scaling and can "
            "cause data leakage. This reconstruction preserves that behavior for "
            "compatibility with the already-trained model; it does not retrain it."
        ),
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


if __name__ == "__main__":
    result = export_preprocessor()
    print(
        f"Saved verified MinMaxScaler to {SCALER_PATH} "
        f"using {result['scaler_training_rows']} original preprocessed rows."
    )
