"""Pytest coverage for WeatherAI API contracts, failures, and metrics."""

import json

import pytest
from prometheus_client.parser import text_string_to_metric_families

import app.main as api_module
from app.config import FEATURE_NAMES


def test_health_reports_loaded_artifacts(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True
    assert response.json()["model_name"] == "Random Forest Classifier"


def test_model_information_reports_feature_contract_and_metrics(client) -> None:
    response = client.get("/model-info")
    assert response.status_code == 200
    payload = response.json()
    assert payload["model_name"] == "Random Forest Classifier"
    assert payload["target"] == "RainTomorrow"
    assert payload["features"] == list(FEATURE_NAMES)
    assert payload["feature_count"] == len(FEATURE_NAMES)
    assert {
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
    }.issubset(payload["training_metrics"])


def test_valid_prediction_has_expected_response_format(client, weather_sample) -> None:
    response = client.post("/predict", json=weather_sample)
    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {
        "rain_tomorrow",
        "prediction_probability",
        "model_name",
        "inference_time_ms",
    }
    assert payload["rain_tomorrow"] in ("Yes", "No")
    assert isinstance(payload["prediction_probability"], float)
    assert 0 <= payload["prediction_probability"] <= 1
    assert payload["model_name"] == "Random Forest Classifier"
    assert payload["inference_time_ms"] >= 0


@pytest.mark.parametrize("missing_feature", FEATURE_NAMES)
def test_missing_prediction_fields_return_422(
    client,
    weather_sample,
    missing_feature: str,
) -> None:
    invalid = dict(weather_sample)
    invalid.pop(missing_feature)
    response = client.post("/predict", json=invalid)
    assert response.status_code == 422
    assert response.json()["detail"]


@pytest.mark.parametrize(
    "invalid_value",
    [True, "not-a-number", None, float("nan"), float("inf"), float("-inf")],
)
def test_invalid_prediction_values_return_422(
    client,
    weather_sample,
    invalid_value,
) -> None:
    invalid = dict(weather_sample)
    invalid[FEATURE_NAMES[0]] = invalid_value
    response = client.post(
        "/predict",
        content=json.dumps(invalid),
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json()["detail"]


def test_unexpected_prediction_field_returns_422(client, weather_sample) -> None:
    invalid = {**weather_sample, "RainTomorrow": 0}
    response = client.post("/predict", json=invalid)
    assert response.status_code == 422


@pytest.mark.parametrize(
    ("failure", "expected_status", "expected_detail"),
    [
        (ValueError("Invalid feature values"), 422, "Invalid feature values"),
        (RuntimeError("internal detail"), 500, "Prediction failed; check service logs."),
    ],
)
def test_prediction_errors_are_returned_safely(
    client,
    weather_sample,
    monkeypatch,
    failure: Exception,
    expected_status: int,
    expected_detail: str,
) -> None:
    def fail_prediction(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(api_module, "predict_weather", fail_prediction)
    response = client.post("/predict", json=weather_sample)
    assert response.status_code == expected_status
    assert expected_detail in response.json()["detail"]
    if expected_status == 500:
        assert "internal detail" not in response.json()["detail"]


def test_unavailable_artifacts_and_metadata_return_503(
    client,
    weather_sample,
) -> None:
    app_state = client.app.state
    original_artifacts = app_state.artifacts
    original_metadata = app_state.metadata
    try:
        app_state.artifacts = None
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json=weather_sample).status_code == 503

        app_state.metadata = None
        assert client.get("/model-info").status_code == 503
    finally:
        app_state.artifacts = original_artifacts
        app_state.metadata = original_metadata


def test_metrics_endpoint_reports_requests_latency_and_real_system_metrics(
    client,
    weather_sample,
) -> None:
    assert client.post("/predict", json=weather_sample).status_code == 200
    invalid = dict(weather_sample)
    invalid.pop(FEATURE_NAMES[0])
    assert client.post("/predict", json=invalid).status_code == 422

    response = client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]
    samples = [
        sample
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
    ]
    samples_by_name = {}
    for sample in samples:
        samples_by_name.setdefault(sample.name, []).append(sample)

    expected_metrics = {
        "weatherai_api_requests_total",
        "weatherai_prediction_requests_total",
        "weatherai_successful_predictions_total",
        "weatherai_failed_requests_total",
        "weatherai_failed_predictions_total",
        "weatherai_prediction_latency_seconds_count",
        "weatherai_api_request_latency_seconds_count",
        "weatherai_system_cpu_usage_percent",
        "weatherai_system_memory_usage_percent",
        "weatherai_system_memory_available_bytes",
        "weatherai_system_memory_total_bytes",
        "weatherai_process_memory_rss_bytes",
        "weatherai_application_uptime_seconds",
    }
    assert expected_metrics.issubset(samples_by_name)
    assert "weatherai_gpu" not in response.text.lower()

    def first_value(metric_name: str) -> float:
        return samples_by_name[metric_name][0].value

    assert first_value("weatherai_prediction_requests_total") > 0
    assert first_value("weatherai_successful_predictions_total") > 0
    assert first_value("weatherai_failed_requests_total") > 0
    assert first_value("weatherai_failed_predictions_total") > 0
    assert first_value("weatherai_prediction_latency_seconds_count") > 0
    assert first_value("weatherai_api_request_latency_seconds_count") > 0
    assert 0 <= first_value("weatherai_system_cpu_usage_percent") <= 100
    assert 0 <= first_value("weatherai_system_memory_usage_percent") <= 100
    assert first_value("weatherai_system_memory_available_bytes") > 0
    assert first_value("weatherai_system_memory_total_bytes") > 0
    assert (
        first_value("weatherai_system_memory_available_bytes")
        <= first_value("weatherai_system_memory_total_bytes")
    )
    assert first_value("weatherai_process_memory_rss_bytes") > 0
    assert first_value("weatherai_application_uptime_seconds") >= 0
