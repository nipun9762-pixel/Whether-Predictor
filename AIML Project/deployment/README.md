# WeatherAI Inference Artifacts

This deployment module reuses the saved Random Forest classifier. It does not fit
or retrain a classifier. Original notebooks, datasets, and outputs are read only;
generated inference artifacts are kept under `deployment/artifacts/`.

## Reconstruct the fitted scaler

The original pipeline creates a `MinMaxScaler` after median/mode imputation,
date feature engineering, categorical encoding, Rainfall-IQR filtering, and
selection of the ten model inputs. It fits that scaler on the complete processed
dataset, and the Random Forest notebook then splits that already-scaled data
into train and test subsets.

The scaler was not saved originally. After placing a copy of the trained model
at `artifacts/random_forest_model.joblib`, run from this directory:

```powershell
Copy-Item ..\results\outputs\random_forest_model.joblib artifacts\random_forest_model.joblib
python scripts\export_preprocessor.py
```

The exporter reproduces the notebook's preprocessing against the original raw
CSV, checks the exact model feature order, and compares its scaled output
row-by-row with `results/outputs/weatherAUS_final_processed.csv`. It writes
`artifacts/minmax_scaler.joblib` and `artifacts/random_forest_metadata.json`
only if those checks pass. No model is fitted.

**Leakage note:** the original project fitted its scaler (and performed
preprocessing/outlier selection) before the train-test split. That allows
held-out feature distributions to influence preprocessing and can cause data
leakage. The reconstructed scaler deliberately preserves this behavior to
remain compatible with the existing model; it does not correct or conceal it.

## Inference contract

`app/predictor.py` provides `prepare_features()` and `predict_weather()`.
Prediction inputs must contain exactly these finite numeric raw measurements:

1. `MinTemp`
2. `MaxTemp`
3. `Rainfall`
4. `Sunshine`
5. `WindGustSpeed`
6. `Humidity9am`
7. `Humidity3pm`
8. `Pressure3pm`
9. `Cloud9am`
10. `Cloud3pm`

Missing, extra, boolean, non-numeric, NaN, and infinite values are rejected.
Features are reordered explicitly and scaled before inference. The returned
`prediction` is `0` (No Rain) or `1` (Rain); `rain_probability` is the model's
probability for class 1.

## Validate inference

Use a Python environment with the pinned scikit-learn version:

```powershell
python -m pip install -r requirements.txt
python -m pytest -v
```

The tests load both artifacts together and predict using a complete raw row
from the original dataset. `scikit-learn==1.9.1` is required because the
Random Forest artifact records that version. A different version is rejected
explicitly rather than retraining or silently deserializing under an
unverified runtime. The tested inference versions are Python 3.14.3,
NumPy 2.5.5, pandas 3.1.2, joblib 1.6.0, SciPy 1.18.1, and scikit-learn
1.9.1.

## FastAPI service

The API loads the model and scaler once during application startup. Configure
artifact locations with `WEATHERAI_MODEL_PATH`, `WEATHERAI_SCALER_PATH`, and
`WEATHERAI_METADATA_PATH`; relative paths resolve from this deployment folder.
Start the service from `deployment/`:

```powershell
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Routes:

- `GET /health` reports whether model and scaler are ready (`503` when not).
- `GET /model-info` returns the metadata, target labels, and ordered features.
- `POST /predict` accepts the ten raw numeric features and returns `Yes`/`No`,
  probability of the predicted class, model name, and inference time. The
  probability is the predicted class confidence (not a calibrated guarantee).
- Swagger UI is available at `/docs`; the OpenAPI schema is at `/openapi.json`.

Run the API, inference, and monitoring tests from the deployment directory with
`python -m pytest -v`.

## Streamlit dashboard

The dashboard in `dashboard/streamlit_app.py` calls the FastAPI service; it
does not make predictions locally or generate example results. It shows saved
holdout metrics separately from successful predictions made during the current
browser session. Prediction history is session-local and is not persisted.

Start the API in one terminal from `deployment/`:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In another terminal, from the same directory, configure the local API address
and start Streamlit:

```powershell
$env:WEATHERAI_API_URL = "http://127.0.0.1:8000"
python -m streamlit run dashboard\streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`. The dashboard also accepts `API_BASE_URL` as a
fallback; its default local address is `http://127.0.0.1:8000`. For Docker
networking, set the dashboard API URL to the API service name, such as
`http://api:8000`.

## Prometheus and Grafana monitoring

The API exposes Prometheus-format metrics at `GET /metrics`. Request counts
and histograms exclude `/metrics` scrapes to avoid the monitoring traffic
changing the measurements. Labels use a fixed endpoint set rather than raw
request paths, avoiding unbounded time-series cardinality.

The metrics include:

- `weatherai_prediction_requests_total`,
  `weatherai_successful_predictions_total`, and
  `weatherai_failed_predictions_total` for prediction demand and outcomes.
- `weatherai_failed_requests_total` for any API 4xx/5xx response, including
  invalid requests and server errors.
- `weatherai_prediction_latency_seconds` for model inference only, and
  `weatherai_api_request_latency_seconds` for end-to-end API handling.
- `weatherai_system_cpu_usage_percent`,
  `weatherai_system_memory_usage_percent`,
  `weatherai_system_memory_available_bytes`, and
  `weatherai_system_memory_total_bytes` from live `psutil` readings.
- `weatherai_process_memory_rss_bytes` and
  `weatherai_application_uptime_seconds` for the serving process.

The host CPU and RAM gauges are read from the machine running the API; process
RSS is the API process's actual resident memory. They are refreshed whenever
Prometheus scrapes `/metrics`; CPU utilization is sampled over a 100 ms
interval. No GPU metrics are exposed because this
deployment has no NVIDIA GPU; no hardware readings are simulated.
When running in Docker Desktop, psutil reports the CPU and memory visible to
the Linux container/VM; it does not collect Windows host counters outside that
environment. Process RSS still refers to the actual API process.

### Start the complete local stack

From `deployment/`, copy `.env.example` to `.env` and set a strong local
`GRAFANA_ADMIN_PASSWORD`. Then launch the API, Streamlit, Prometheus, and
Grafana with Docker Compose:

```powershell
Copy-Item .env.example .env
# Edit .env and replace GRAFANA_ADMIN_PASSWORD before starting.
docker compose up --build -d
```

Open:

- Streamlit: `http://localhost:8501`
- FastAPI and its metrics endpoint: `http://localhost:8000` and
  `http://localhost:8000/metrics`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000` (user `admin`, password from `.env`)

Grafana provisions the Prometheus data source and the **WeatherAI
Infrastructure and API** dashboard automatically. The dashboard visualizes
host CPU and RAM pressure, available RAM, API process memory, request rate,
prediction successes and failures, p95 inference/API latency, failed requests,
and application uptime.

These signals help AI infrastructure administrators distinguish capacity
pressure from application behavior: CPU/RAM trends show contention or memory
pressure, request rates show demand, failure counters reveal validation or
service reliability issues, and comparing API latency with inference latency
helps isolate model-serving overhead from non-inference request handling.
Uptime helps correlate process restarts with metric resets or service
disruptions. Prometheus counters reset when the API process restarts; use
PromQL functions such as `rate()` and `increase()` when comparing activity
over time.
