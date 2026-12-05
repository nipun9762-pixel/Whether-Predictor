# WeatherAI

**CPU-only weather inference, deployment, and operations demo**

WeatherAI wraps an existing Australian weather RainTomorrow classifier in a
local, containerized inference service. It combines FastAPI model serving,
Streamlit user interface, Prometheus metrics, and a provisioned Grafana
dashboard. The trained model is reused as-is; this project does not retrain it.

> **Project provenance:** The weather dataset preparation and trained model
> originated in a university group assignment. The inference API, deployment
> scaler artifact, dashboard, Docker setup, observability stack, tests, and
> operations documentation were developed separately for WeatherAI. See
> [University assignment and WeatherAI work](#project-origin-and-contributions)
> for details.

## What this project demonstrates

- Serving an existing scikit-learn model behind a validated HTTP API.
- Reconstructing and checking the missing fitted scaler without fitting a new
  model.
- Keeping model input features in the exact order expected by the saved model.
- Containerizing an API, dashboard, and monitoring services with Docker Compose.
- Collecting actual CPU and memory readings with `psutil`.
- Instrumenting request, prediction, latency, and uptime metrics for Prometheus.
- Provisioning a Grafana dashboard to explore operational telemetry.
- Testing model artifacts, API behavior, error handling, and monitoring using
  pytest.

## Problem statement

The original coursework produced cleaned weather data, trained classifiers,
and evaluation results, but did not package the selected model as an
operational service. WeatherAI adds the deployment and operations layer needed
to load the saved model and fitted preprocessor, validate weather measurements,
return RainTomorrow predictions, and observe service health and resource use.

## Project origin and contributions

| Area | Origin |
| --- | --- |
| Australian weather dataset, group preprocessing pipeline, feature engineering, encoding, outlier handling, feature selection, normalization, EDA, trained model, and reported evaluation metrics | Existing university group assignment |
| Selected saved Random Forest model | Existing model artifact from the university project; it is loaded without refitting |
| Fitted MinMaxScaler used by the deployment | Reconstructed from the original pipeline and dataset because the original fitted scaler was not saved; verified against the existing processed dataset |
| FastAPI inference service, Pydantic contracts, Streamlit dashboard, Dockerfile and Compose stack, Prometheus instrumentation/configuration, Grafana provisioning/dashboard, pytest suite, and deployment documentation | Separately developed for WeatherAI |

The university README attributes the original work to a six-person group with
individual contributions in feature selection, missing-value handling,
encoding, scaling, outlier removal, and feature engineering. The selected
Random Forest is identified in its saved metadata as the model associated with
IT25101305. The original notebooks and datasets remain part of the project and
are not changed by the deployment module.

## Dataset

The source file is `data/raw/weatherAUS.csv`. The existing project README
describes it as 145,460 rows and 23 columns of Australian weather observations,
including temperature, rainfall, sunshine, wind, humidity, pressure, and cloud
measurements.

The target is `RainTomorrow`:

| Value | Meaning |
| --- | --- |
| `0` / `No` | No rain tomorrow |
| `1` / `Yes` | Rain tomorrow |

The existing group pipeline produces
`results/outputs/weatherAUS_final_processed.csv`. The reconstructed scaler was
checked row-by-row against that processed output; its metadata records 116,522
rows used to fit the scaler.

## Model development and input contract

The deployment uses the saved **Random Forest Classifier**. Its metadata
records 150 estimators, maximum depth 20, minimum samples split 5, and
`class_weight="balanced"`. These are existing trained parameters, not values
chosen or retuned by the deployment work.

The model expects exactly these ten numeric features, in this order:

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

The API accepts raw measurements, validates that every value is finite and
numeric, orders the columns to match the saved model, and applies the saved
MinMaxScaler before inference. Missing fields, additional fields, booleans,
non-numeric values, NaN, and infinity are rejected.

### Machine-learning architecture

The original training workflow is represented at a high level below. The
serving application does not repeat the full categorical preprocessing: it
accepts the ten numeric model inputs, applies their fitted scaler, and invokes
the saved classifier.

```text
Original weatherAUS.csv
  -> median/mode missing-value handling
  -> date feature engineering and categorical encoding
  -> Rainfall-IQR outlier filtering and feature selection
  -> MinMaxScaler
  -> existing Random Forest training and holdout evaluation
  -> saved classifier artifact

Prediction request
  -> validate ten raw numeric features
  -> enforce saved feature order
  -> saved MinMaxScaler.transform()
  -> RandomForestClassifier.predict() and predict_proba()
  -> RainTomorrow label and predicted-class confidence
```

### Existing evaluation metrics

These are the saved evaluation results reported by the original project for
the selected model. They are **historical model-evaluation metrics**, not
measurements from live predictions or a new training run.

| Metric | Original result |
| --- | ---: |
| Accuracy | 84.32% |
| Precision | 49.91% |
| Recall | 61.19% |
| F1-score | 54.98% |
| ROC-AUC | 85.46% |

The positive class is rain tomorrow. In particular, recall and precision should
be considered together when discussing the classifier's detection behavior.
These scores should not be interpreted as a guarantee for future weather data.

### Preprocessing compatibility and leakage limitation

The original workflow performs imputation, feature engineering, categorical
encoding, Rainfall-IQR filtering, feature selection, and scaling before the
train/test split. In particular, the MinMaxScaler was fitted using the full
processed dataset. This can leak information about the held-out feature
distributions into preprocessing.

The deployment reconstruction preserves the original preprocessing behavior
for compatibility with the already-trained model. It does **not** correct the
leakage or retrain the classifier. A future model-development workflow should
fit all preprocessing steps on training data only and evaluate on an untouched
holdout set.

## Deployment architecture

```mermaid
flowchart LR
    User[User browser] --> UI[Streamlit dashboard :8501]
    UI -->|JSON request| API[FastAPI :8000]
    API --> Validate[Pydantic validation]
    Validate --> Order[Feature ordering]
    Order --> Scale[Saved MinMaxScaler]
    Scale --> RF[Saved Random Forest]
    RF -->|RainTomorrow and probability| API
    API -->|Prediction response| UI

    Prom[Prometheus :9090] -->|Scrape /metrics| API
    API -->|psutil CPU/RAM and app metrics| Prom
    Grafana[Grafana :3000] -->|PromQL queries| Prom
```

Docker Compose runs the four services on a private Compose network. Published
ports are bound to `127.0.0.1` for local use. Prometheus and Grafana use named
volumes for their data. The API and Streamlit containers receive the saved
model and scaler from `deployment/artifacts/`.

## API

FastAPI documentation is available at `/docs` when the service is running.

| Method and route | Purpose |
| --- | --- |
| `GET /health` | Reports whether the model and scaler loaded successfully; returns `503` if the API is not ready |
| `GET /model-info` | Returns the model name, ordered feature contract, target, saved metrics, scaler, and preprocessing metadata |
| `POST /predict` | Validates ten raw feature values, scales them, and returns a RainTomorrow prediction |
| `GET /metrics` | Exposes Prometheus-format service, inference, CPU, and memory metrics; excluded from request counters and latency histograms |
| `GET /docs` | Interactive Swagger UI |
| `GET /openapi.json` | OpenAPI schema |

Example request body (input example only):

```json
{
  "MinTemp": 17.9,
  "MaxTemp": 35.2,
  "Rainfall": 0.0,
  "Sunshine": 12.3,
  "WindGustSpeed": 48.0,
  "Humidity9am": 20.0,
  "Humidity3pm": 13.0,
  "Pressure3pm": 1004.4,
  "Cloud9am": 2.0,
  "Cloud3pm": 5.0
}
```

The response contains `rain_tomorrow` (`Yes` or `No`),
`prediction_probability` (confidence for the returned class, if supported),
`model_name`, and `inference_time_ms`. The probability is not presented as a
calibrated guarantee.

## CPU-only inference

WeatherAI runs inference on CPU using the existing scikit-learn
RandomForestClassifier. The Docker image is based on a slim Python image and
does not install CUDA, the NVIDIA Container Toolkit, or GPU-specific machine
learning packages. No GPU hardware is claimed or required.

The model-serving process remains responsible for prediction. `psutil`
collects CPU and memory values actually visible to the API process. With
Docker Desktop on Windows, these are the resources visible inside its Linux
container/VM; they are not Windows host counters outside that environment.
Process RSS is the actual API process resident memory.

## Monitoring architecture

The API defines Prometheus counters, histograms, and gauges. Prometheus scrapes
`/metrics` every 15 seconds. Grafana provisions the Prometheus data source and
the **WeatherAI Infrastructure and API** dashboard.

Metrics include:

- Prediction requests, successful predictions, failed predictions, and failed
  API requests.
- Model inference latency and end-to-end API request latency histograms.
- Actual system CPU utilization, RAM utilization, available and total memory.
- API process resident memory and application uptime.

Grafana visualizes CPU/RAM utilization, available RAM, API process memory,
request rate, prediction outcomes, p95 inference/API latency, failed requests,
and uptime. Request-path labels are bounded to avoid unbounded metric
cardinality; `/metrics` scrapes do not count as ordinary API traffic.

### MLOps terminology used here

| Term | Meaning in WeatherAI |
| --- | --- |
| **Model development** | The university coursework that prepared data, trained classifiers, and evaluated them |
| **AI model deployment** | Packaging the saved Random Forest and scaler behind FastAPI and making predictions available to the dashboard |
| **AI infrastructure** | The CPU-based runtime, Docker containers, Compose network, persistent monitoring volumes, and service configuration |
| **AI operations (AIOps/MLOps operations)** | Starting, checking, testing, and maintaining the inference service and its artifacts |
| **Monitoring** | Collecting and visualizing live resource, request, prediction, latency, and uptime telemetry through Prometheus and Grafana |

## Technologies

| Area | Technology |
| --- | --- |
| Model and preprocessing | Python, scikit-learn, pandas, NumPy, joblib |
| Inference API | FastAPI, Pydantic, Uvicorn |
| User interface | Streamlit |
| Application metrics | `prometheus-client`, `psutil` |
| Monitoring | Prometheus, Grafana |
| Containers | Docker, Docker Compose |
| Automated tests | pytest, FastAPI TestClient |

The saved model artifact records scikit-learn 1.9.1. The tested Python
environment is Python 3.14.3 with NumPy 2.5.5, pandas 3.1.2, joblib 1.6.0,
SciPy 1.18.1, scikit-learn 1.9.1, Streamlit 1.68.0,
`prometheus-client` 0.26.0, and psutil 7.2.2. Runtime dependencies are pinned
in [`deployment/requirements.txt`](./deployment/requirements.txt).

## Run locally with Docker Compose

Prerequisites:

- Windows with Docker Desktop running in Linux-container mode, or another
  Docker Engine with Docker Compose.
- The saved artifacts under `deployment/artifacts/`.

From PowerShell:

```powershell
cd .\deployment
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Edit `.env` and set a strong `GRAFANA_ADMIN_PASSWORD`. Do not commit `.env` or
publish its contents. Then build and start the services:

```powershell
docker compose up --build -d
docker compose ps
```

Local URLs:

| Service | URL |
| --- | --- |
| Streamlit prediction dashboard | `http://localhost:8501` |
| FastAPI Swagger docs | `http://localhost:8000/docs` |
| FastAPI metrics | `http://localhost:8000/metrics` |
| Prometheus | `http://localhost:9090` |
| Grafana | `http://localhost:3000` (user `admin`; password from `.env`) |

Stop or resume the containers:

```powershell
docker compose stop
docker compose start
```

`docker compose down` removes the containers and network but keeps named data
volumes. `docker compose down -v` also deletes Prometheus and Grafana data.

### Run the API and dashboard without Docker

From `deployment/`, using a compatible Python environment:

```powershell
cd .\deployment
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
cd .\deployment
$env:WEATHERAI_API_URL = "http://127.0.0.1:8000"
python -m streamlit run dashboard\streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

## Screenshots

No application screenshots are included yet. Add genuine captures from the
running dashboard and Grafana to `docs/screenshots/` before publishing, then
embed them here. Do not use sample or synthetic prediction results as
screenshots.

Suggested captures:

- WeatherAI input form and a real API-backed prediction.
- Historical model metrics, clearly separated from live inference.
- Grafana CPU/RAM and API/prediction monitoring panels.

## Tests

The pytest suite covers artifact loading, the fitted preprocessor, feature
ordering, valid predictions, invalid and missing inputs, API readiness and
metadata, response shape, API error handling, and the Prometheus metrics
endpoint. It uses CPU-only dependencies and does not require NVIDIA hardware.

Run from `deployment/`:

```powershell
python -m pip install -r requirements.txt
python -m pytest -v
```

The current suite contains 37 tests. A non-blocking Starlette deprecation
warning about its HTTPX TestClient integration may appear depending on the
installed FastAPI/Starlette versions.

## Limitations

- The original scaler and preprocessing were fitted before the train/test
  split; the deployment preserves this for model compatibility, including its
  data-leakage risk.
- No model retraining, drift detection, online learning, or prediction-history
  persistence is implemented.
- Streamlit prediction history is kept only in the current browser session.
- The classifier probability is confidence for the predicted class, not a
  calibrated probability guarantee.
- Docker Desktop resource metrics describe resources visible to the Linux
  container/VM, not Windows host-level telemetry.
- The Compose ports are loopback-only for local use. The API has no
  authentication and the stack is not hardened for direct public exposure.
- No GPU monitoring or GPU inference is implemented.

## Future improvements

- Retrain and evaluate a new model with a single persisted pipeline fitted
  only on training data, then compare it against the existing classifier.
- Add authentication, rate limiting, request-size limits, HTTPS termination,
  and deployment secrets management before any public API exposure.
- Add drift and data-quality monitoring using appropriately governed,
  privacy-aware telemetry.
- Persist prediction history and provide operational retention controls.
- Add CI for pytest, container builds, and dependency/security checks.
- Add Windows host telemetry through an appropriate host-level exporter if
  Windows-native CPU/RAM metrics are required.
- Capture and publish real dashboard and Grafana screenshots.

## Repository layout

```text
AIML Project/
├── data/                         # Existing university dataset
├── notebooks/                    # Original coursework notebooks
├── results/                      # Existing evaluation and processed outputs
├── group_pipeline.ipynb           # Original group preprocessing workflow
├── README.md                      # WeatherAI portfolio documentation
└── deployment/
    ├── app/                       # FastAPI, model loading, prediction, metrics
    ├── dashboard/                 # Streamlit UI
    ├── artifacts/                 # Saved model, scaler, metadata
    ├── monitoring/                # Prometheus and Grafana configuration
    ├── scripts/                   # Scaler export/verification
    ├── tests/                     # pytest suite
    ├── Dockerfile
    ├── docker-compose.yml
    └── README.md                  # Detailed deployment runbook
```
