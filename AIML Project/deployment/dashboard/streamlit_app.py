"""Portfolio dashboard for live WeatherAI FastAPI predictions."""

import math
import os
from datetime import datetime
from typing import Any

import httpx
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="WeatherAI | Rain Forecast",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_DEFAULT = os.getenv(
    "WEATHERAI_API_URL",
    os.getenv("API_BASE_URL", "http://127.0.0.1:8000"),
).rstrip("/")

FEATURES = (
    ("MinTemp", "Minimum temperature", "°C", 0.1),
    ("MaxTemp", "Maximum temperature", "°C", 0.1),
    ("Rainfall", "Rainfall", "mm", 0.1),
    ("Sunshine", "Sunshine duration", "hours", 0.1),
    ("WindGustSpeed", "Wind gust speed", "km/h", 0.1),
    ("Humidity9am", "Humidity at 9am", "%", 1.0),
    ("Humidity3pm", "Humidity at 3pm", "%", 1.0),
    ("Pressure3pm", "Pressure at 3pm", "hPa", 0.1),
    ("Cloud9am", "Cloud cover at 9am", "oktas", 1.0),
    ("Cloud3pm", "Cloud cover at 3pm", "oktas", 1.0),
)

st.markdown(
    """
    <style>
    :root {
        --weather-ink: #e8f0fb;
        --weather-muted: #9fb0c6;
        --weather-line: rgba(148, 174, 204, 0.18);
        --weather-panel: rgba(18, 32, 52, 0.78);
        --weather-accent: #38bdf8;
    }
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 85% 2%, rgba(14, 116, 144, .22), transparent 34%),
            linear-gradient(145deg, #08111f 0%, #0c1726 55%, #101c2d 100%);
        color: var(--weather-ink);
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3 { letter-spacing: -0.035em; }
    .weather-eyebrow {
        color: #7dd3fc; font-size: .76rem; font-weight: 750;
        letter-spacing: .16em; text-transform: uppercase;
    }
    .weather-subtitle { color: var(--weather-muted); margin-top: -.5rem; }
    .weather-panel {
        background: var(--weather-panel);
        border: 1px solid var(--weather-line);
        border-radius: 18px;
        padding: 1.15rem 1.3rem;
        margin-bottom: .85rem;
        box-shadow: 0 16px 40px rgba(0, 0, 0, .12);
    }
    .weather-status {
        display: inline-flex; align-items: center; gap: .55rem;
        border: 1px solid var(--weather-line); border-radius: 999px;
        padding: .48rem .8rem; color: var(--weather-ink);
        background: rgba(15, 29, 47, .78); font-size: .88rem;
    }
    .weather-dot { width: .55rem; height: .55rem; border-radius: 50%; display: inline-block; }
    .weather-dot-ok { background: #34d399; box-shadow: 0 0 12px rgba(52, 211, 153, .7); }
    .weather-dot-down { background: #fb7185; box-shadow: 0 0 12px rgba(251, 113, 133, .7); }
    [data-testid="stMetric"] {
        background: rgba(17, 31, 50, .78);
        border: 1px solid var(--weather-line);
        border-radius: 14px;
        padding: .85rem 1rem;
    }
    [data-testid="stMetricLabel"] { color: var(--weather-muted); }
    [data-testid="stForm"] {
        background: rgba(18, 32, 52, .66);
        border: 1px solid var(--weather-line);
        border-radius: 18px;
        padding: 1.15rem 1.25rem 1rem;
    }
    div.stButton > button, div.stFormSubmitButton > button {
        border-radius: 10px; font-weight: 700; min-height: 2.8rem;
    }
    [data-testid="stSidebar"] {
        background: rgba(8, 17, 31, .94);
        border-right: 1px solid var(--weather-line);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=8, show_spinner=False)
def get_api_health(api_base_url: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        response = httpx.get(
            f"{api_base_url}/health",
            timeout=httpx.Timeout(3.0, connect=2.0),
            trust_env=False,
        )
        response.raise_for_status()
        return response.json(), None
    except httpx.HTTPStatusError as exc:
        return None, f"API health endpoint returned HTTP {exc.response.status_code}."
    except httpx.RequestError as exc:
        return None, f"Unable to reach the API: {exc}"
    except ValueError as exc:
        return None, f"API returned invalid health JSON: {exc}"


@st.cache_data(ttl=60, show_spinner=False)
def get_model_info(api_base_url: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        response = httpx.get(
            f"{api_base_url}/model-info",
            timeout=httpx.Timeout(4.0, connect=2.0),
            trust_env=False,
        )
        response.raise_for_status()
        return response.json(), None
    except httpx.HTTPStatusError as exc:
        return None, f"Model information endpoint returned HTTP {exc.response.status_code}."
    except httpx.RequestError as exc:
        return None, f"Unable to load model information: {exc}"
    except ValueError as exc:
        return None, f"API returned invalid model information JSON: {exc}"


def describe_api_error(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail", "Request was rejected.")
    except ValueError:
        return f"API returned HTTP {response.status_code}."

    if isinstance(detail, list):
        messages = [
            str(item.get("message", item)) if isinstance(item, dict) else str(item)
            for item in detail
        ]
        return " ".join(messages)
    return str(detail)


def validate_prediction_response(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("The API prediction response must be a JSON object.")

    label = payload.get("rain_tomorrow")
    if label not in ("Yes", "No"):
        raise ValueError("The API response has an unsupported rain_tomorrow label.")

    model_name = payload.get("model_name")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("The API response is missing its model name.")

    try:
        inference_time = float(payload["inference_time_ms"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("The API response has an invalid inference time.") from exc
    if not math.isfinite(inference_time) or inference_time < 0:
        raise ValueError("The API response has an invalid inference time.")

    probability = payload.get("prediction_probability")
    if probability is not None:
        try:
            probability = float(probability)
        except (TypeError, ValueError) as exc:
            raise ValueError("The API response has an invalid probability.") from exc
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("The API response has an invalid probability.")

    return {
        "rain_tomorrow": label,
        "prediction_probability": probability,
        "model_name": model_name,
        "inference_time_ms": inference_time,
    }


if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

with st.sidebar:
    st.markdown("### 🌦️ WeatherAI")
    st.caption("Live inference console")
    api_base_url = st.text_input(
        "FastAPI base URL",
        value=API_DEFAULT,
        help="For local development use http://127.0.0.1:8000.",
        key="weatherai_api_base_url",
    ).strip().rstrip("/")
    st.caption("API status refreshes automatically after a short cache interval.")
    if st.button("Clear this session's history", width="stretch"):
        st.session_state.prediction_history = []
        st.rerun()

health, health_error = get_api_health(api_base_url)
api_connected = bool(health and health.get("model_loaded") is True)
model_info: dict[str, Any] | None = None
model_info_error: str | None = None
if api_connected:
    model_info, model_info_error = get_model_info(api_base_url)

header_left, header_right = st.columns([0.75, 0.25], vertical_alignment="center")
with header_left:
    st.markdown("<div class='weather-eyebrow'>Australian weather · ML inference</div>", unsafe_allow_html=True)
    st.title("WeatherAI")
    st.markdown(
        "<div class='weather-subtitle'>RainTomorrow prediction console</div>",
        unsafe_allow_html=True,
    )
with header_right:
    if api_connected:
        st.markdown(
            "<div class='weather-status'><span class='weather-dot weather-dot-ok'></span>"
            "API connected · model ready</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='weather-status'><span class='weather-dot weather-dot-down'></span>"
            "API unavailable</div>",
            unsafe_allow_html=True,
        )
        st.caption(health_error or "The model is not ready to serve predictions.")

st.divider()

if not api_connected:
    st.error(
        "Cannot reach a ready WeatherAI API. Start the FastAPI service and check "
        "the base URL in the sidebar before requesting a prediction."
    )
elif health_error:
    st.error(health_error)

if model_info_error:
    st.warning(model_info_error)

metrics = model_info.get("training_metrics") if model_info else None
st.subheader("Historical model evaluation")
st.caption(
    "Saved evaluation metrics for the trained model. These are historical "
    "holdout results, not live dashboard performance."
)
metric_fields = (
    ("Accuracy", "Accuracy"),
    ("Precision", "Precision"),
    ("Recall", "Recall"),
    ("F1-score", "F1_Score"),
    ("ROC-AUC", "ROC_AUC"),
)
metric_columns = st.columns(len(metric_fields))
for column, (label, key) in zip(metric_columns, metric_fields):
    value = metrics.get(key) if isinstance(metrics, dict) else None
    with column:
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            st.metric(label, f"{float(value):.1%}")
        else:
            st.metric(label, "N/A")

st.divider()

input_column, output_column = st.columns([1.15, 0.85], gap="large")
with input_column:
    st.subheader("Weather observation")
    st.caption("Enter the raw weather measurements. All ten values are required.")

    with st.form("weather_prediction_form", clear_on_submit=False):
        form_columns = st.columns(2)
        values: dict[str, float | None] = {}
        for index, (feature, label, unit, step) in enumerate(FEATURES):
            with form_columns[index % 2]:
                values[feature] = st.number_input(
                    f"{label} · {unit}",
                    value=None,
                    placeholder="Enter a value",
                    step=step,
                    format="%.2f",
                    key=f"weather_input_{feature}",
                    help=f"API feature name: {feature}",
                )
        submitted = st.form_submit_button(
            "Predict RainTomorrow",
            type="primary",
            width="stretch",
        )

    if submitted:
        missing = [feature for feature, value in values.items() if value is None]
        invalid = [
            feature
            for feature, value in values.items()
            if value is not None and not math.isfinite(float(value))
        ]
        if missing:
            st.error("Complete all fields before predicting: " + ", ".join(missing))
        elif invalid:
            st.error("Enter finite numeric values for: " + ", ".join(invalid))
        elif not api_base_url:
            st.error("Enter a FastAPI base URL in the sidebar.")
        else:
            try:
                response = httpx.post(
                    f"{api_base_url}/predict",
                    json={feature: float(value) for feature, value in values.items()},
                    timeout=httpx.Timeout(15.0, connect=3.0),
                    trust_env=False,
                )
                if response.is_error:
                    st.error(describe_api_error(response))
                else:
                    prediction = validate_prediction_response(response.json())
                    st.session_state.last_prediction = prediction
                    st.session_state.prediction_history.append(
                        {
                            "timestamp": datetime.now().astimezone().isoformat(
                                timespec="seconds"
                            ),
                            "rain_tomorrow": prediction["rain_tomorrow"],
                            "prediction_probability": prediction[
                                "prediction_probability"
                            ],
                            "inference_time_ms": prediction["inference_time_ms"],
                            "model_name": prediction["model_name"],
                        }
                    )
            except httpx.TimeoutException:
                st.error("The prediction request timed out. Check that the API is responsive.")
            except httpx.RequestError as exc:
                st.error(f"Could not connect to the prediction API: {exc}")
            except ValueError as exc:
                st.error(f"Invalid response from the prediction API: {exc}")

with output_column:
    st.subheader("Live prediction")
    st.caption("Results appear only after a successful response from FastAPI.")
    prediction = st.session_state.get("last_prediction")
    if prediction:
        if prediction["rain_tomorrow"] == "Yes":
            st.success("🌧️ Rain Expected")
        else:
            st.info("☀️ No Rain Expected")

        probability = prediction["prediction_probability"]
        if probability is not None:
            st.metric("Predicted class probability", f"{probability:.1%}")
        else:
            st.metric("Predicted class probability", "Not available")
        result_columns = st.columns(2)
        result_columns[0].metric("Model", prediction["model_name"])
        result_columns[1].metric(
            "Inference time",
            f"{prediction['inference_time_ms']:.2f} ms",
        )
        st.caption(
            "Probability is the model's confidence for the returned Yes/No class; "
            "it is not a calibrated guarantee."
        )
    else:
        st.info("Submit a valid observation to see a live result.")

st.divider()

st.subheader("Prediction history")
st.caption("Successful predictions from this browser session only; no sample or synthetic results.")
history = st.session_state.prediction_history
if history:
    history_frame = pd.DataFrame(history)
    chart_columns = st.columns(2)
    with chart_columns[0]:
        st.markdown("**Predicted-class probability**")
        probability_history = history_frame.dropna(
            subset=["prediction_probability"]
        ).set_index("timestamp")[["prediction_probability"]]
        if not probability_history.empty:
            st.line_chart(
                probability_history,
                y="prediction_probability",
                height=250,
                width="stretch",
            )
        else:
            st.info("The backend has not returned probabilities for this session.")
    with chart_columns[1]:
        st.markdown("**Observed predictions by class**")
        class_counts = history_frame["rain_tomorrow"].value_counts().rename("count")
        st.bar_chart(class_counts, height=250, width="stretch")
    st.dataframe(
        history_frame.rename(
            columns={
                "timestamp": "Time",
                "rain_tomorrow": "RainTomorrow",
                "prediction_probability": "Predicted-class probability",
                "inference_time_ms": "Inference time (ms)",
                "model_name": "Model",
            }
        ),
        width="stretch",
        hide_index=True,
    )
else:
    st.info("No predictions have been recorded in this session yet.")

with st.expander("Model information and feature contract", expanded=False):
    if model_info:
        st.markdown(f"**Model:** {model_info.get('model_name', 'Not reported')}")
        st.markdown(
            f"**Target:** `{model_info.get('target', 'RainTomorrow')}` · "
            f"`0 = No`, `1 = Yes`"
        )
        st.markdown(
            f"**Preprocessor:** {model_info.get('scaler_type', 'Not reported')} · "
            f"scikit-learn {model_info.get('scikit_learn_version', 'unknown')}"
        )
        st.markdown("**Expected features in model order**")
        features = model_info.get("features", [])
        if isinstance(features, list) and features:
            st.code(" → ".join(str(feature) for feature in features), language="text")
        else:
            st.warning("The API did not provide the feature contract.")
        leakage_note = model_info.get("data_leakage_note")
        if leakage_note:
            st.warning(leakage_note)
        preprocessing = model_info.get("preprocessing")
        if isinstance(preprocessing, dict):
            st.markdown("**Training preprocessing**")
            st.json(preprocessing, expanded=False)
    else:
        st.info("Model information is unavailable until the API is connected.")

st.caption(
    "WeatherAI · CPU inference · Live predictions come from the configured FastAPI backend."
)
