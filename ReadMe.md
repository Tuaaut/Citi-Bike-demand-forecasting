# Citi Bike Demand Forecasting

End-to-end machine learning demo for forecasting hourly Citi Bike demand at the
station level.

This project turns official Citi Bike trip data into a complete station-hour
demand panel, engineers lag-based forecasting features, compares regression
models with time-based AutoML validation, tracks experiments in MLflow, and
serves the promoted model through FastAPI with a Gradio UI.

## Why This Project Matters

This repository is designed to showcase an ML workflow that is easy to explain
and practical to extend:

- real public data source
- time-aware forecasting setup
- AutoML-based model selection
- MLflow experiment tracking
- FastAPI serving
- Gradio demo interface
- Docker packaging and Cloud Run deployment

## What The Model Predicts

The current target is:

- `ride_count`: expected number of rides starting from a station during a given
  hour

This is a:

- `regression` problem

It is not:

- classification
- clustering

## Current Promoted Model

The current promoted model is the AutoML-selected:

- `ExtraTreesRegressor`

The serving layer loads:

- `artifacts/model.pkl`
- `artifacts/station_id_mapping.json`
- `artifacts/automl_summary.json`

## UI Preview

The project includes a FastAPI-served Gradio interface at `/ui`.

Live application:

- Gradio UI: https://citi-bike-demand-forecasting-863751637669.asia-southeast1.run.app/ui
- API root: https://citi-bike-demand-forecasting-863751637669.asia-southeast1.run.app/
- OpenAPI docs: https://citi-bike-demand-forecasting-863751637669.asia-southeast1.run.app/docs

![Citi Bike Demand Forecasting UI](<docs/UI-Preview .png>)

## Architecture Summary

```text
Official Citi Bike Data
        |
        v
download_tripdata_sample.py
        |
        v
inspect_tripdata.py
        |
        v
build_hourly_station_demand.py
        |
        v
build_forecasting_features.py
        |
        v
train_automl_demand_model.py
        |
        +--> MLflow logs params, metrics, runs, artifacts
        |
        +--> artifacts/model.pkl
             artifacts/station_id_mapping.json
             artifacts/automl_summary.json
                    |
                    v
           FastAPI + Gradio UI
                    |
                    v
                 /predict
```

## Current Stack

- Data source: Citi Bike monthly trip history + verified GBFS feeds
- Processing: pandas, pyarrow
- Modeling: scikit-learn regressors
- Model selection: lightweight AutoML with expanding time-window validation
- Experiment tracking: MLflow
- API: FastAPI
- Interactive UI: Gradio
- Packaging: Docker
- Deployment: Google Cloud Run (`asia-southeast1`)
- GCP project: `retail-bigquery-project-webapp`

## Forecasting Features Used

The current model uses:

- `station_code`
- `hour_of_day`
- `day_of_week`
- `month`
- `is_weekend`
- `lag_1h`
- `lag_24h`
- `lag_168h`
- `rolling_mean_24h`
- `rolling_mean_168h`
- `rolling_std_24h`

These features combine:

- calendar context
- station identity
- short-term and weekly demand history
- recent demand variability

## Project Structure

```text
Citi-Bike-demand-forecasting/
├── artifacts/
├── data/
│   ├── raw/
│   └── processed/
├── mlruns/
├── scripts/
├── src/
│   ├── app/
│   └── serving/
├── dockerfile
├── PROJECT_OVERVIEW.md
├── ReadMe.md
└── requirements.txt
```

## Quick Start

Create and activate a virtual environment:

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

```powershell
# Windows PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If your local Python needs an explicit CA bundle for HTTPS requests:

```bash
# macOS / Linux
export SSL_CERT_FILE=$(python -m certifi)
```

```powershell
# Windows PowerShell
$env:SSL_CERT_FILE = python -m certifi
```

## Training Workflow

### 1. Check source connectivity

```bash
python scripts/check_citibike_sources.py
```

### 2. Download one monthly trip file

```bash
python scripts/download_tripdata_sample.py --month 2024-01
```

### 3. Inspect the raw dataset

```bash
python scripts/inspect_tripdata.py --path data/raw/202401-citibike-tripdata.zip
```

### 4. Build the complete hourly station-demand panel

```bash
python scripts/build_hourly_station_demand.py --input data/raw/202401-citibike-tripdata.zip
```

### 5. Build forecasting features

```bash
python scripts/build_forecasting_features.py
```

### 6. Run AutoML training

```bash
python scripts/train_automl_demand_model.py
```

This writes:

- `artifacts/model.pkl`
- `artifacts/station_id_mapping.json`
- `artifacts/automl_summary.json`

## Run The App Locally

Start the API and UI:

```bash
python -m uvicorn src.app.main:app --host 0.0.0.0 --port 8000
```

Then open:

- API root: `http://127.0.0.1:8000`
- OpenAPI docs: `http://127.0.0.1:8000/docs`
- Gradio UI: `http://127.0.0.1:8000/ui`

## Docker

Requires `artifacts/model.pkl`, `artifacts/station_id_mapping.json` and
`artifacts/automl_summary.json` to already exist locally (run the Training
Workflow above first) — `model.pkl` is gitignored (273 MB, and this repo is
public), so a fresh `git clone` does not include it and the container will
fail at startup without it.

Build:

```bash
docker build -t citi-bike-demand-forecasting .
```

Run:

```bash
docker run -p 8000:8000 citi-bike-demand-forecasting
```

## Cloud Deployment

Deployed via `gcloud run deploy --source .` (Cloud Build builds the image on
GCP directly from the local source, respecting `.gcloudignore`), not from a
locally built image pushed by hand. The Dockerized application runs on Google
Cloud Run:

- GCP project: `retail-bigquery-project-webapp`
- Cloud Run service: `citi-bike-demand-forecasting`
- Region: `asia-southeast1`
- Container registry: Artifact Registry repository `ml-apps`
- Live UI: https://citi-bike-demand-forecasting-863751637669.asia-southeast1.run.app/ui

The Cloud Run service hosts the FastAPI API and mounts the Gradio interface at
`/ui`. Model inference uses the packaged artifacts included in the container;
this application does not use BigQuery at runtime.

## End-to-End Verification

The current app has been verified locally and on Cloud Run for:

- `GET /`
- `GET /model-info`
- `POST /predict`
- `GET /ui`
- Dockerized runtime serving the same app successfully
- live Cloud Run UI returning HTTP `200`

## Notes

- MLflow is used for experiment tracking and comparison, not as the runtime
  inference dependency for the API
- FastAPI serves the saved local artifact from `artifacts/model.pkl`
- The UI stays intentionally lightweight so the project emphasizes forecasting,
  AutoML, MLflow, and future retraining automation rather than heavy frontend
  engineering

## More Detail

For a fuller explanation of the objective, dataset, pipeline, features, and
results, see:

- [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md)
