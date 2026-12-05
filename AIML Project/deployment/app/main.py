"""FastAPI application for WeatherAI CPU inference."""

import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.config import FEATURE_NAMES, METADATA_PATH, MODEL_NAME, TARGET_NAME
from app.model_loader import InferenceArtifacts, load_artifacts
from app.monitoring import (
    REGISTRY,
    observe_prediction_latency,
    record_api_request,
    record_prediction_request,
    record_successful_prediction,
    update_system_metrics,
)
from app.predictor import predict_weather
from app.schemas import (
    HealthResponse,
    WeatherPredictionRequest,
    WeatherPredictionResponse,
)

logger = logging.getLogger("weatherai.api")


def _read_model_metadata() -> dict[str, Any]:
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Model metadata not found: {METADATA_PATH}")
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("Model metadata must be a JSON object.")
    metadata_features = tuple(metadata.get("feature_names", ()))
    if metadata_features != FEATURE_NAMES:
        raise ValueError("Metadata feature names do not match the model feature order.")
    return metadata


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    application.state.artifacts = None
    application.state.metadata = None
    application.state.load_error = None

    try:
        application.state.artifacts = load_artifacts()
    except (FileNotFoundError, RuntimeError, TypeError, ValueError, OSError) as exc:
        application.state.load_error = exc
        logger.exception("WeatherAI model or scaler failed to load.")
    else:
        try:
            application.state.metadata = _read_model_metadata()
        except (FileNotFoundError, ValueError, OSError) as exc:
            application.state.metadata_error = exc
            logger.exception("WeatherAI model metadata failed to load.")
        logger.info("WeatherAI inference artifacts loaded.")

    yield


app = FastAPI(
    title="WeatherAI Inference API",
    description=(
        "CPU-compatible inference for the existing Australian weather "
        "RainTomorrow classifier. Input values are raw measurements and are "
        "scaled using the fitted training scaler."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def collect_request_metrics(request: Request, call_next: Any) -> Response:
    path = request.url.path
    if path == "/metrics":
        return await call_next(request)

    if path == "/predict":
        record_prediction_request()

    started_at = time.perf_counter()
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        record_api_request(
            request.method,
            path,
            status_code,
            time.perf_counter() - started_at,
        )


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(
    _request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    errors = [
        {
            "location": [str(part) for part in error["loc"]],
            "message": error["msg"],
            "type": error["type"],
        }
        for error in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={"detail": errors},
    )


@app.get(
    "/metrics",
    include_in_schema=False,
    summary="Expose Prometheus metrics",
    tags=["operations"],
)
def metrics() -> Response:
    update_system_metrics()
    return Response(
        content=generate_latest(REGISTRY),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Check model readiness",
    tags=["operations"],
)
def health(request: Request) -> HealthResponse | JSONResponse:
    artifacts: InferenceArtifacts | None = request.app.state.artifacts
    if artifacts is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=HealthResponse(
                status="not_ready",
                model_loaded=False,
                detail="Model artifacts failed to load; check service logs.",
            ).model_dump(),
        )
    return HealthResponse(status="ok", model_loaded=True, model_name=MODEL_NAME)


@app.get(
    "/model-info",
    summary="Describe the loaded model",
    tags=["model"],
)
def model_info(request: Request) -> dict[str, Any]:
    metadata: dict[str, Any] | None = request.app.state.metadata
    if metadata is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model metadata is unavailable; check service logs.",
        )
    return {
        "model_name": metadata.get("model_name", MODEL_NAME),
        "target": TARGET_NAME,
        "target_classes": {"0": "No", "1": "Yes"},
        "features": list(FEATURE_NAMES),
        "feature_count": len(FEATURE_NAMES),
        "scaler_type": metadata.get("scaler_type"),
        "scikit_learn_version": metadata.get("scikit_learn_version"),
        "training_metrics": metadata.get("training_metrics"),
        "preprocessing": metadata.get("preprocessing"),
        "data_leakage_note": metadata.get("data_leakage_note"),
    }


@app.post(
    "/predict",
    response_model=WeatherPredictionResponse,
    summary="Predict whether it will rain tomorrow",
    tags=["prediction"],
)
def predict(request: Request, weather: WeatherPredictionRequest) -> WeatherPredictionResponse:
    artifacts: InferenceArtifacts | None = request.app.state.artifacts
    if artifacts is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not ready to serve predictions.",
        )

    started_at = time.perf_counter()
    try:
        result = predict_weather(weather.model_dump(), artifacts)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (RuntimeError, OSError) as exc:
        logger.exception("WeatherAI prediction failed.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed; check service logs.",
        ) from exc
    finally:
        observe_prediction_latency(time.perf_counter() - started_at)

    elapsed_ms = (time.perf_counter() - started_at) * 1000
    predicted_rain = int(result["prediction"]) == 1
    rain_probability = result.get("rain_probability")
    predicted_class_probability = (
        float(rain_probability) if predicted_rain else 1.0 - float(rain_probability)
    )
    response = WeatherPredictionResponse(
        rain_tomorrow="Yes" if predicted_rain else "No",
        prediction_probability=predicted_class_probability,
        model_name=MODEL_NAME,
        inference_time_ms=round(elapsed_ms, 3),
    )
    record_successful_prediction()
    return response


