# Citi Bike Demand Forecasting

End-to-end machine learning demo for forecasting hourly Citi Bike demand at the
station level.

This project uses official Citi Bike trip history data, builds a complete
station-hour demand panel, engineers lag-based forecasting features, compares
multiple regression models with time-based AutoML validation, tracks the runs in
MLflow, and serves the winning model through FastAPI with a Gradio UI.

## What This Project Predicts

The current target is:

- `ride_count`: expected number of rides starting from a station during a given
  hour

This is a regression problem, not classification or clustering.

## Current Stack

- Data source: Citi Bike monthly trip history + verified GBFS feeds
- Processing: pandas, pyarrow
- Modeling: scikit-learn regressors
- Model selection: lightweight AutoML with expanding time-window validation
- Experiment tracking: MLflow
- API: FastAPI
- Interactive UI: Gradio
- Packaging: Docker

## Current Promoted Model

The current deployed artifact is the AutoML-selected:

- `ExtraTreesRegressor`

The serving app loads:

- `artifacts/model.pkl`
- `artifacts/station_id_mapping.json`
- `artifacts/automl_summary.json`

## Project Structure

```text
Citi-Bike-demand-forecasting/
├── artifacts/
├── data/
│   ├── raw/
│   └── processed/
├── mlruns/
├── notebooks/
├── scripts/
├── src/
│   ├── app/
│   └── serving/
├── dockerfile
├── PROJECT_OVERVIEW.md
├── ReadMe.md
└── requirements.txt
```

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If your local Python needs an explicit CA bundle for HTTPS requests:

```bash
export SSL_CERT_FILE=$(python -m certifi)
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

## End-to-End Verification

The current app has been verified locally for:

- `GET /`
- `GET /model-info`
- `POST /predict`
- `GET /ui`

## Docker

Build:

```bash
docker build -t citi-bike-demand-forecasting .
```

Run:

```bash
docker run -p 8000:8000 citi-bike-demand-forecasting
```

## Notes

- MLflow is used for tracking and comparison, not as the runtime inference
  dependency for the API.
- FastAPI serves the saved local artifact from `artifacts/model.pkl`.
- The UI stays intentionally lightweight so the project emphasizes forecasting,
  AutoML, MLflow, and future retraining automation rather than heavy frontend
  engineering.
