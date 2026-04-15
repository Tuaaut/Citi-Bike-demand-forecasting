from fastapi import FastAPI
import gradio as gr
from pydantic import BaseModel, Field

from src.serving.inference import (
    MODEL_METADATA,
    STATION_MAPPING,
    build_feature_row,
    predict_demand,
)


app = FastAPI(
    title="Citi Bike Demand Forecasting API",
    description="Serve hourly station-level Citi Bike demand predictions",
    version="1.0.0",
)


@app.get("/")
def root():
    return {
        "status": "ok",
        "service": "citi-bike-demand-forecasting",
        "model_name": MODEL_METADATA["best_model"],
    }


@app.get("/model-info")
def model_info():
    return MODEL_METADATA


class PredictionInput(BaseModel):
    station_id: str = Field(..., description="Citi Bike station identifier")
    hour_of_day: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6)
    month: int = Field(..., ge=1, le=12)
    is_weekend: int = Field(..., ge=0, le=1)
    lag_1h: float
    lag_24h: float
    lag_168h: float
    rolling_mean_24h: float
    rolling_mean_168h: float
    rolling_std_24h: float


@app.post("/predict")
def predict(payload: PredictionInput):
    row = build_feature_row(payload.model_dump())
    prediction = predict_demand(row)
    return {
        "station_id": payload.station_id,
        "predicted_ride_count": prediction,
        "model_name": MODEL_METADATA["best_model"],
    }


def gradio_predict(
    station_id,
    hour_of_day,
    day_of_week,
    month,
    is_weekend,
    lag_1h,
    lag_24h,
    lag_168h,
    rolling_mean_24h,
    rolling_mean_168h,
    rolling_std_24h,
):
    payload = {
        "station_id": station_id,
        "hour_of_day": int(hour_of_day),
        "day_of_week": int(day_of_week),
        "month": int(month),
        "is_weekend": int(is_weekend),
        "lag_1h": float(lag_1h),
        "lag_24h": float(lag_24h),
        "lag_168h": float(lag_168h),
        "rolling_mean_24h": float(rolling_mean_24h),
        "rolling_mean_168h": float(rolling_mean_168h),
        "rolling_std_24h": float(rolling_std_24h),
    }
    row = build_feature_row(payload)
    prediction = predict_demand(row)
    return f"{prediction:.3f} predicted rides"


station_choices = sorted(STATION_MAPPING.keys())[:200]

hero_title = """
<div style="text-align:center; padding: 10px 0 4px 0;">
  <div style="font-size: 2.2rem; font-weight: 800; letter-spacing: -0.03em; margin-bottom: 0.35rem;">
    Citi Bike Demand Forecasting
  </div>
  <div style="font-size: 1.1rem; line-height: 1.6; max-width: 920px; margin: 0 auto;">
    Interactive demo for an <b>AutoML-selected demand forecasting model</b> that predicts
    hourly ride demand at the station level. This app is built to showcase the full machine
    learning workflow from <b>official Citi Bike trip data</b> through
    <b>feature engineering</b>, <b>time-based validation</b>, <b>MLflow tracking</b>,
    <b>FastAPI serving</b>, and a lightweight <b>Gradio UI</b>.
  </div>
</div>
"""

hero_description = """
### What this demo highlights

- **Objective:** forecast the expected number of rides starting from a station in a given hour
- **Problem type:** regression / demand forecasting
- **Model selection:** lightweight AutoML with time-based validation
- **Winning model:** currently the AutoML-selected model saved in `artifacts/model.pkl`
- **Experiment tracking:** MLflow logs parameters, metrics, runs, and artifacts
- **Serving layer:** FastAPI powers the API and Gradio provides the interactive UI

### Input guidance

Use the lag and rolling features as recent demand signals:

- **Lag 1 Hour:** ride count one hour earlier
- **Lag 24 Hours:** ride count one day earlier
- **Lag 168 Hours:** ride count one week earlier
- **Rolling Mean / Std:** recent average demand and variation

The prediction output is the model's estimated ride demand for the selected station-hour.
"""

hero_article = """
### Tech Stack Used In This Application

- **Data source:** Citi Bike monthly trip history + verified GBFS feeds
- **Data processing:** pandas + pyarrow
- **Feature engineering:** custom hourly panel and lag-based forecasting features
- **Modeling:** scikit-learn regressors with AutoML-style candidate comparison
- **Experiment tracking:** MLflow
- **API:** FastAPI
- **Demo UI:** Gradio
- **Packaging path:** Docker-ready structure for later deployment

### Why this interface exists

This UI is intentionally lightweight so the project can focus on:

- the forecasting objective
- the AutoML workflow
- MLflow experiment tracking
- deployment readiness
- future scheduled retraining
"""

demo_css = """
.gradio-container {
  max-width: 1180px !important;
}

h1, h2, h3 {
  letter-spacing: -0.02em;
}

.gr-box, .gr-panel {
  border-radius: 18px !important;
}

footer {
  display: none !important;
}
"""

demo = gr.Interface(
    fn=gradio_predict,
    inputs=[
        gr.Dropdown(
            choices=station_choices,
            value=station_choices[0] if station_choices else None,
            label="Station ID",
        ),
        gr.Slider(0, 23, value=8, step=1, label="Hour of Day"),
        gr.Slider(0, 6, value=2, step=1, label="Day of Week"),
        gr.Slider(1, 12, value=1, step=1, label="Month"),
        gr.Radio([0, 1], value=0, label="Is Weekend"),
        gr.Number(value=1.0, label="Lag 1 Hour"),
        gr.Number(value=0.0, label="Lag 24 Hours"),
        gr.Number(value=1.0, label="Lag 168 Hours"),
        gr.Number(value=0.25, label="Rolling Mean 24 Hours"),
        gr.Number(value=0.18, label="Rolling Mean 168 Hours"),
        gr.Number(value=0.50, label="Rolling Std 24 Hours"),
    ],
    outputs=gr.Textbox(label="Predicted Demand", lines=2, interactive=False),
    title=hero_title,
    description=hero_description,
    article=hero_article,
    examples=[
        [station_choices[0], 8, 2, 1, 0, 1.0, 0.0, 1.0, 0.25, 0.18, 0.50]
        if station_choices
        else None,
        [station_choices[0], 18, 5, 1, 1, 3.0, 2.0, 4.0, 2.10, 1.75, 1.20]
        if station_choices
        else None,
    ],
    flagging_mode="never",
    submit_btn="Predict Demand",
    clear_btn="Reset Inputs",
    fill_width=True,
)

if not station_choices:
    raise RuntimeError("No station IDs found in station mapping artifact.")

demo.examples = [example for example in demo.examples if example is not None]

app = gr.mount_gradio_app(app, demo, path="/ui")
