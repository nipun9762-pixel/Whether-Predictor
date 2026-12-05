"""Pydantic API contracts for WeatherAI predictions and model information."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class WeatherPredictionRequest(BaseModel):
    """Raw numeric weather measurements required by the trained classifier."""

    model_config = ConfigDict(extra="forbid")

    MinTemp: float = Field(description="Minimum temperature in Celsius.")
    MaxTemp: float = Field(description="Maximum temperature in Celsius.")
    Rainfall: float = Field(description="Rainfall in millimeters.")
    Sunshine: float = Field(description="Daily sunshine duration in hours.")
    WindGustSpeed: float = Field(description="Wind gust speed in km/h.")
    Humidity9am: float = Field(description="Relative humidity at 9am (percent).")
    Humidity3pm: float = Field(description="Relative humidity at 3pm (percent).")
    Pressure3pm: float = Field(description="Atmospheric pressure at 3pm (hPa).")
    Cloud9am: float = Field(description="Cloud cover at 9am, in oktas.")
    Cloud3pm: float = Field(description="Cloud cover at 3pm, in oktas.")

    @field_validator("*", mode="before")
    @classmethod
    def require_numeric_values(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Each weather feature must be a JSON number.")
        return value

    @field_validator("*")
    @classmethod
    def require_finite_values(cls, value: float) -> float:
        if not (-float("inf") < value < float("inf")):
            raise ValueError("Weather feature values must be finite.")
        return value


class WeatherPredictionResponse(BaseModel):
    """Prediction output; probability is confidence in the returned class."""

    rain_tomorrow: Literal["Yes", "No"]
    prediction_probability: float | None = Field(
        description="Probability of the predicted Yes/No class, when supported."
    )
    model_name: str
    inference_time_ms: float = Field(ge=0)


class HealthResponse(BaseModel):
    status: Literal["ok", "not_ready"]
    model_loaded: bool
    model_name: str | None = None
    detail: str | None = None
