from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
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

BASE_DIR = Path(__file__).resolve().parents[2]
FAVICON_PATH = BASE_DIR / "docs" / "favicon.svg"
FAVICON_PNG_PATH = BASE_DIR / "docs" / "favicon.png"
page_title = "Citi Bike Demand Forecasting"
page_head = f"""
<title>{page_title}</title>
<meta name="application-name" content="{page_title}">
<meta name="apple-mobile-web-app-title" content="{page_title}">
<link rel="icon" href="/favicon.png?v=4" type="image/png" sizes="32x32">
<link rel="shortcut icon" href="/favicon.ico?v=4" type="image/png">
<link rel="apple-touch-icon" href="/favicon.png?v=4">
"""


@app.get("/")
def root():
    return {
        "status": "ok",
        "service": "citi-bike-demand-forecasting",
        "model_name": MODEL_METADATA["best_model"],
    }


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(FAVICON_PNG_PATH, media_type="image/png")


@app.get("/favicon.svg", include_in_schema=False)
def favicon_svg():
    return FileResponse(FAVICON_PATH, media_type="image/svg+xml")


@app.get("/favicon.png", include_in_schema=False)
def favicon_png():
    return FileResponse(FAVICON_PNG_PATH, media_type="image/png")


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

hero_intro = """
<div style="text-align:center; padding: 10px 0 4px 0;">
  <div style="font-size: 2.2rem; font-weight: 800; letter-spacing: -0.03em; margin-bottom: 0.75rem;">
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
<div class="info-grid">
  <section class="info-card">
    <h3>What this demo highlights</h3>
    <ul>
      <li><b>Objective:</b> forecast the expected number of rides starting from a station in a given hour</li>
      <li><b>Problem type:</b> regression / demand forecasting</li>
      <li><b>Model selection:</b> lightweight AutoML with time-based validation</li>
      <li><b>Winning model:</b> currently the AutoML-selected model saved in <code>artifacts/model.pkl</code></li>
      <li><b>Experiment tracking:</b> MLflow logs parameters, metrics, runs, and artifacts</li>
      <li><b>Serving layer:</b> FastAPI powers the API and Gradio provides the interactive UI</li>
    </ul>
  </section>
  <section class="info-card">
    <h3>Input guidance</h3>
    <p>Use the lag and rolling features as recent demand signals:</p>
    <ul>
      <li><b>Lag 1 Hour:</b> ride count one hour earlier</li>
      <li><b>Lag 24 Hours:</b> ride count one day earlier</li>
      <li><b>Lag 168 Hours:</b> ride count one week earlier</li>
      <li><b>Rolling Mean / Std:</b> recent average demand and variation</li>
    </ul>
    <p>The prediction output is the model's estimated ride demand for the selected station-hour.</p>
  </section>
</div>
"""

hero_article = """
<div class="info-grid info-grid-bottom">
  <section class="info-card">
    <h3>Tech Stack Used In This Application</h3>
    <ul>
      <li><b>Data source:</b> Citi Bike monthly trip history + verified GBFS feeds</li>
      <li><b>Data processing:</b> pandas + pyarrow</li>
      <li><b>Feature engineering:</b> custom hourly panel and lag-based forecasting features</li>
      <li><b>Modeling:</b> scikit-learn regressors with AutoML-style candidate comparison</li>
      <li><b>Experiment tracking:</b> MLflow</li>
      <li><b>API:</b> FastAPI</li>
      <li><b>Demo UI:</b> Gradio</li>
      <li><b>Packaging path:</b> Docker-ready structure for later deployment</li>
    </ul>
  </section>
  <section class="info-card">
    <h3>Why this interface exists</h3>
    <p>This UI is intentionally lightweight so the project can focus on:</p>
    <ul>
      <li>the forecasting objective</li>
      <li>the AutoML workflow</li>
      <li>MLflow experiment tracking</li>
      <li>deployment readiness</li>
      <li>future scheduled retraining</li>
    </ul>
  </section>
</div>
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

.info-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 18px;
  margin: 12px 0 6px 0;
}

.info-card {
  border: 1px solid rgba(255, 255, 255, 0.08);
  border-radius: 18px;
  padding: 18px 20px;
  background: rgba(255, 255, 255, 0.02);
}

.info-card h3 {
  margin: 0 0 12px 0;
}

.info-card p {
  margin: 0 0 12px 0;
}

.info-card ul {
  margin: 0;
  padding-left: 1.15rem;
}

.info-card li {
  margin: 0 0 10px 0;
}

@media (max-width: 900px) {
  .info-grid {
    grid-template-columns: 1fr;
  }
}
"""

if not station_choices:
    raise RuntimeError("No station IDs found in station mapping artifact.")

example_rows = [
    [station_choices[0], 8, 2, 1, 0, 1.0, 0.0, 1.0, 0.25, 0.18, 0.50],
    [station_choices[0], 18, 5, 1, 1, 3.0, 2.0, 4.0, 2.10, 1.75, 1.20],
]

with gr.Blocks(title="", css=demo_css, head=page_head, fill_width=True) as demo:
    gr.HTML(hero_intro)

    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            gr.HTML("""
            <section class="info-card">
              <h3>What this demo highlights</h3>
              <ul>
                <li><b>Objective:</b> forecast the expected number of rides starting from a station in a given hour</li>
                <li><b>Problem type:</b> regression / demand forecasting</li>
                <li><b>Model selection:</b> lightweight AutoML with time-based validation</li>
                <li><b>Winning model:</b> currently the AutoML-selected model saved in <code>artifacts/model.pkl</code></li>
                <li><b>Experiment tracking:</b> MLflow logs parameters, metrics, runs, and artifacts</li>
                <li><b>Serving layer:</b> FastAPI powers the API and Gradio provides the interactive UI</li>
              </ul>
            </section>
            """)
        with gr.Column(scale=1):
            gr.HTML("""
            <section class="info-card">
              <h3>Input guidance</h3>
              <p>Use the lag and rolling features as recent demand signals:</p>
              <ul>
                <li><b>Lag 1 Hour:</b> ride count one hour earlier</li>
                <li><b>Lag 24 Hours:</b> ride count one day earlier</li>
                <li><b>Lag 168 Hours:</b> ride count one week earlier</li>
                <li><b>Rolling Mean / Std:</b> recent average demand and variation</li>
              </ul>
              <p>The prediction output is the model's estimated ride demand for the selected station-hour.</p>
            </section>
            """)

    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            station_id = gr.Dropdown(
                choices=station_choices,
                value=station_choices[0],
                label="Station ID",
            )
            hour_of_day = gr.Slider(0, 23, value=8, step=1, label="Hour of Day")
            day_of_week = gr.Slider(0, 6, value=2, step=1, label="Day of Week")
            month = gr.Slider(1, 12, value=1, step=1, label="Month")
            is_weekend = gr.Radio([0, 1], value=0, label="Is Weekend")
            lag_1h = gr.Number(value=1.0, label="Lag 1 Hour")
            lag_24h = gr.Number(value=0.0, label="Lag 24 Hours")
            lag_168h = gr.Number(value=1.0, label="Lag 168 Hours")
            rolling_mean_24h = gr.Number(value=0.25, label="Rolling Mean 24 Hours")
            rolling_mean_168h = gr.Number(value=0.18, label="Rolling Mean 168 Hours")
            rolling_std_24h = gr.Number(value=0.50, label="Rolling Std 24 Hours")
        with gr.Column(scale=1):
            prediction_output = gr.Textbox(
                label="Predicted Demand",
                lines=2,
                interactive=False,
            )

    with gr.Row():
        reset_btn = gr.ClearButton(
            value="Reset Inputs",
            components=[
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
                prediction_output,
            ],
        )
        submit_btn = gr.Button("Predict Demand", variant="primary")

    submit_btn.click(
        fn=gradio_predict,
        inputs=[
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
        ],
        outputs=prediction_output,
    )

    gr.Examples(
        examples=example_rows,
        inputs=[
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
        ],
        outputs=prediction_output,
        fn=gradio_predict,
        cache_examples=False,
    )

    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            gr.HTML("""
            <section class="info-card">
              <h3>Tech Stack Used In This Application</h3>
              <ul>
                <li><b>Data source:</b> Citi Bike monthly trip history + verified GBFS feeds</li>
                <li><b>Data processing:</b> pandas + pyarrow</li>
                <li><b>Feature engineering:</b> custom hourly panel and lag-based forecasting features</li>
                <li><b>Modeling:</b> scikit-learn regressors with AutoML-style candidate comparison</li>
                <li><b>Experiment tracking:</b> MLflow</li>
                <li><b>API:</b> FastAPI</li>
                <li><b>Demo UI:</b> Gradio</li>
                <li><b>Packaging path:</b> Docker-ready structure for later deployment</li>
              </ul>
            </section>
            """)
        with gr.Column(scale=1):
            gr.HTML("""
            <section class="info-card">
              <h3>Why this interface exists</h3>
              <p>This UI is intentionally lightweight so the project can focus on:</p>
              <ul>
                <li>the forecasting objective</li>
                <li>the AutoML workflow</li>
                <li>MLflow experiment tracking</li>
                <li>deployment readiness</li>
                <li>future scheduled retraining</li>
              </ul>
            </section>
            """)

app = gr.mount_gradio_app(
    app,
    demo,
    path="/ui",
    favicon_path=str(FAVICON_PNG_PATH),
    footer_links=[],
)
