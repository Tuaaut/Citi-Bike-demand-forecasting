# Citi Bike Demand Forecasting Project Overview

## Objective

This project builds a machine learning pipeline to forecast Citi Bike demand at
the station-hour level.

The current prediction target is:

- `ride_count`: the number of bike rides expected to start from a specific
  station during a specific hour

This is a forecasting-style regression problem. In practical terms, the model
answers the question:

- "How many rides are likely to start at this station in the next hour?"

The project is being built in phases:

1. connect to the official data source
2. download and inspect historical trip data
3. build a trainable demand dataset
4. engineer forecasting features
5. train and evaluate models locally
6. serve the promoted model through FastAPI and Gradio
7. package the application with Docker and deploy it to Google Cloud Run
8. later add scheduled retraining

## Data Source

The project uses official Citi Bike data from two source families:

### 1. Historical trip data

Used for model training.

- Source page: https://citibikenyc.com/system-data
- Download bucket: https://s3.amazonaws.com/tripdata/index.html

For the current development stage, the project uses a monthly trip-history ZIP
file:

- `data/raw/202401-citibike-tripdata.zip`

This is the January 2024 Citi Bike trip dataset.

### 2. Real-time GBFS feeds

These were connected and verified but are not yet used in the training
pipeline.

- Manifest: https://gbfs.citibikenyc.com/gbfs/2.3/gbfs.json
- Important feeds:
  - `station_information`
  - `station_status`

These feeds can later be used for live enrichment, real-time dashboards, or
future online prediction workflows.

## Dataset Description

The raw Citi Bike trip dataset is event-level data, meaning each row
represents an individual ride.

From the inspection step, the key columns we observed include:

- `ride_id`
- `rideable_type`
- `started_at`
- `ended_at`
- `start_station_name`
- `start_station_id`
- `end_station_name`
- `end_station_id`
- `start_lat`
- `start_lng`
- `end_lat`
- `end_lng`
- `member_casual`

### What the raw dataset represents

At the raw level, the dataset records:

- when a ride started
- when a ride ended
- where it started
- where it ended
- what bike type was used
- whether the rider was a member or casual user

This raw trip table is not directly used for training. Instead, it is
transformed into a time-series demand table.

## Current Target Variable

The project currently predicts:

- hourly demand per station

After aggregation, the target column becomes:

- `ride_count`

This is calculated as:

- the number of rides that started at a given `station_id`
- during a given `hour_timestamp`

## Problem Type

This project is currently a:

- `regression` problem

It is not:

- classification
- clustering

Why it is regression:

- the output is a numeric value
- the model predicts a count of rides, not a class label

## Current Modeling Approach

The project now uses a lightweight AutoML workflow with time-based validation.

### Baseline model

The first working baseline was:

- `RandomForestRegressor`

This was used to prove the end-to-end pipeline before model selection.

### Current promoted model

The current promoted model is the AutoML-selected:

- `ExtraTreesRegressor`

Why this approach was used:

- it keeps the workflow simple and local-first
- it compares multiple candidate regressors instead of hard-coding one choice
- it respects time order through expanding-window validation
- it logs the full search process in MLflow

The model selection stage currently compares multiple scikit-learn regressors
and promotes the candidate with the best time-based validation performance.

## Current Data Processing Pipeline

The pipeline implemented so far is:

1. **Source connectivity check**
   - script: `scripts/check_citibike_sources.py`
   - verifies that official Citi Bike endpoints are reachable

2. **Raw monthly data download**
   - script: `scripts/download_tripdata_sample.py`
   - downloads one Citi Bike monthly trip ZIP into `data/raw/`

3. **Dataset inspection**
   - script: `scripts/inspect_tripdata.py`
   - reads the ZIP directly and prints schema, nulls, and sample rows

4. **Hourly demand panel creation**
   - script: `scripts/build_hourly_station_demand.py`
   - reads all supported files inside the monthly ZIP
   - extracts:
     - `started_at`
     - `start_station_id`
   - aggregates rides to hourly station demand
   - builds a complete station-by-hour panel
   - fills missing station-hour combinations with `0`

5. **Feature engineering**
   - script: `scripts/build_forecasting_features.py`
   - creates time and lag features from the hourly demand panel

6. **Baseline model training**
   - script: `scripts/train_demand_model.py`
   - performs a chronological train/test split
   - trains a baseline regression model
   - logs results with MLflow
   - saves the trained model artifact locally

7. **AutoML model selection**
   - script: `scripts/train_automl_demand_model.py`
   - uses expanding-window time-based validation
   - compares multiple regression candidates
   - logs nested runs in MLflow
   - saves the winning model and summary artifacts

## Why the Complete Hourly Panel Was Important

An important correction was made during development.

Initially, the hourly dataset only contained station-hour rows where rides
actually happened. That caused two problems:

- missing station-hours were not represented as zero demand
- lag features such as `lag_24h` and `lag_168h` were not true hourly lags

To fix this, the pipeline was updated to build a full station-hour grid across
the full observed time range, then fill missing demand values with `0`.

This makes the problem a much more realistic forecasting setup.

## Current Feature Set

The current engineered features are:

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

### Feature descriptions

- `station_code`
  - integer-encoded version of `station_id`

- `hour_of_day`
  - hour extracted from the timestamp

- `day_of_week`
  - day index from the timestamp

- `month`
  - month extracted from the timestamp

- `is_weekend`
  - indicator for Saturday or Sunday

- `lag_1h`
  - ride count one hour earlier at the same station

- `lag_24h`
  - ride count one day earlier at the same station

- `lag_168h`
  - ride count one week earlier at the same station

- `rolling_mean_24h`
  - average hourly demand over the prior 24 hours

- `rolling_mean_168h`
  - average hourly demand over the prior 168 hours

- `rolling_std_24h`
  - short-term demand variability over the prior 24 hours

## Train/Test Strategy

The project uses a chronological split, not a random split.

Why:

- this is a forecasting problem
- training should use older data
- testing should use newer data

Current logic:

- reserve the last `7` days as the test window
- use all earlier observations as the training set

This is the correct pattern for time-dependent prediction problems.

## Current Outputs

The main generated outputs so far are:

### Raw data

- `data/raw/202401-citibike-tripdata.zip`

### Processed data

- `data/processed/hourly_station_demand.parquet`
- `data/processed/station_demand_features.parquet`

### Model artifacts

- `artifacts/model.pkl`
- `artifacts/station_id_mapping.json`

### ML experiment tracking

- `mlruns/`

## Current Results

After fixing the ZIP loader and rebuilding the pipeline, the current data split
is:

- Train rows: `953,667`
- Test rows: `375,687`
- Train share: `71.7%`
- Test share: `28.3%`

### Baseline result

The baseline `RandomForestRegressor` produced approximately:

- MAE: `0.7917`
- RMSE: `1.5132`

### Current promoted AutoML result

The current promoted AutoML-selected model produced approximately:

- Holdout MAE: `0.7929`
- Holdout RMSE: `1.5050`

Its time-based cross-validation summary in `artifacts/automl_summary.json`
includes:

- `best_model`: `extra_trees`
- `cv_mae_mean`: about `0.6579`
- `cv_rmse_mean`: about `1.2478`

These results confirm that the end-to-end demand forecasting workflow is
functioning and that the project now includes model comparison, API and UI
serving, and a live Cloud Run deployment.

## Tools and Libraries Currently Used

- Python
- pandas
- pyarrow
- scikit-learn
- MLflow
- certifi

- FastAPI
- Docker
- Gradio
- Google Cloud Run
- Google Artifact Registry

## Current Project Status

The project has successfully completed:

- official data source connectivity
- historical data download
- schema inspection
- hourly demand aggregation
- time-series feature engineering
- local baseline model training
- local AutoML model comparison with time-based validation
- MLflow tracking
- FastAPI inference service
- Gradio demo UI
- Dockerized serving workflow
- Cloud Run deployment in GCP project `retail-bigquery-project-webapp`
- live UI at
  `https://citi-bike-demand-forecasting-863751637669.asia-southeast1.run.app/ui`

The project has not yet completed:

- scheduled retraining

## Recommended Next Steps

The next logical phase is to automate model maintenance:

1. define a retraining schedule and data window
2. automate feature generation and model evaluation
3. promote and redeploy a new model only after validation
4. add deployment monitoring and rollback guidance

## Summary

At this stage, the project is a working end-to-end machine learning forecasting
pipeline for Citi Bike demand. It transforms official Citi Bike trip data into
an hourly station-level demand dataset, engineers forecasting features, trains
and compares regression models, tracks results with MLflow, serves predictions
through FastAPI and Gradio, and runs as a Dockerized application on Google Cloud
Run in `asia-southeast1`.

The remaining major automation step is scheduled retraining and controlled
model promotion.
