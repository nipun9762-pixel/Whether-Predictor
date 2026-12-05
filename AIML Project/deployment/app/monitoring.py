"""Prometheus metrics for WeatherAI API and host resource monitoring."""

import os
import time

import psutil
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REGISTRY = CollectorRegistry()
APPLICATION_START_TIME = time.time()
_application_start_monotonic = time.monotonic()
psutil.cpu_percent(interval=None)

API_REQUESTS = Counter(
    "weatherai_api_requests",
    "Total HTTP requests served by the WeatherAI API, excluding metrics scrapes.",
    ("method", "endpoint", "status_code"),
    registry=REGISTRY,
)
SUCCESSFUL_PREDICTIONS = Counter(
    "weatherai_successful_predictions",
    "Predictions successfully returned by the trained model.",
    registry=REGISTRY,
)
FAILED_REQUESTS = Counter(
    "weatherai_failed_requests",
    "HTTP requests that returned a 4xx or 5xx status.",
    registry=REGISTRY,
)
FAILED_PREDICTIONS = Counter(
    "weatherai_failed_predictions",
    "Prediction requests that returned a 4xx or 5xx status.",
    registry=REGISTRY,
)
PREDICTION_REQUESTS = Counter(
    "weatherai_prediction_requests",
    "Requests made to the prediction endpoint.",
    registry=REGISTRY,
)
PREDICTION_LATENCY = Histogram(
    "weatherai_prediction_latency_seconds",
    "Time spent running model inference.",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
    registry=REGISTRY,
)
API_REQUEST_LATENCY = Histogram(
    "weatherai_api_request_latency_seconds",
    "End-to-end HTTP request time, excluding metrics scrapes.",
    ("method", "endpoint"),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
    registry=REGISTRY,
)

SYSTEM_CPU_USAGE = Gauge(
    "weatherai_system_cpu_usage_percent",
    "Actual host CPU utilization percentage reported by psutil.",
    registry=REGISTRY,
)
SYSTEM_MEMORY_USAGE = Gauge(
    "weatherai_system_memory_usage_percent",
    "Actual host RAM utilization percentage reported by psutil.",
    registry=REGISTRY,
)
SYSTEM_MEMORY_AVAILABLE = Gauge(
    "weatherai_system_memory_available_bytes",
    "Actual host RAM available to processes, in bytes.",
    registry=REGISTRY,
)
SYSTEM_MEMORY_TOTAL = Gauge(
    "weatherai_system_memory_total_bytes",
    "Actual total host RAM, in bytes.",
    registry=REGISTRY,
)
PROCESS_MEMORY_RSS = Gauge(
    "weatherai_process_memory_rss_bytes",
    "Actual resident memory used by the WeatherAI API process, in bytes.",
    registry=REGISTRY,
)
APPLICATION_UPTIME = Gauge(
    "weatherai_application_uptime_seconds",
    "Seconds since the WeatherAI monitoring module was initialized.",
    registry=REGISTRY,
)

_API_ENDPOINTS = {"/health", "/model-info", "/predict"}
_HTTP_METHODS = {
    "GET",
    "POST",
    "PUT",
    "PATCH",
    "DELETE",
    "HEAD",
    "OPTIONS",
}
CPU_SAMPLE_INTERVAL_SECONDS = 0.1


def record_api_request(
    method: str,
    path: str,
    status_code: int,
    elapsed_seconds: float,
) -> None:
    """Record a bounded-label HTTP request and its outcome."""
    if path == "/metrics":
        return

    endpoint = path if path in _API_ENDPOINTS else "other"
    method_label = method if method in _HTTP_METHODS else "OTHER"
    API_REQUESTS.labels(
        method=method_label,
        endpoint=endpoint,
        status_code=str(status_code),
    ).inc()
    API_REQUEST_LATENCY.labels(method=method_label, endpoint=endpoint).observe(
        elapsed_seconds
    )

    if status_code >= 400:
        FAILED_REQUESTS.inc()
        if endpoint == "/predict":
            FAILED_PREDICTIONS.inc()


def record_prediction_request() -> None:
    """Count every request made to the prediction endpoint."""
    PREDICTION_REQUESTS.inc()


def record_successful_prediction() -> None:
    """Count a prediction after its response has been constructed."""
    SUCCESSFUL_PREDICTIONS.inc()


def observe_prediction_latency(elapsed_seconds: float) -> None:
    """Record model inference duration, including inference failures."""
    PREDICTION_LATENCY.observe(elapsed_seconds)


def update_system_metrics() -> None:
    """Refresh system and process gauges with real psutil readings."""
    memory = psutil.virtual_memory()
    SYSTEM_CPU_USAGE.set(psutil.cpu_percent(interval=CPU_SAMPLE_INTERVAL_SECONDS))
    SYSTEM_MEMORY_USAGE.set(memory.percent)
    SYSTEM_MEMORY_AVAILABLE.set(memory.available)
    SYSTEM_MEMORY_TOTAL.set(memory.total)
    PROCESS_MEMORY_RSS.set(psutil.Process(os.getpid()).memory_info().rss)
    APPLICATION_UPTIME.set(time.monotonic() - _application_start_monotonic)
