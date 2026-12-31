# AeroStream-AI

Real-time Remaining Useful Life (RUL) prediction for turbofan engines using the NASA C-MAPSS dataset, scikit-learn pipelines, XGBoost/RandomForest/MLP models, MLflow tracking, and a FastAPI streaming inference service.

## Project Structure

```text
AeroStream-AI/
├── app/
│   ├── main.py                # FastAPI streaming prediction server
│   └── schemas.py             # Pydantic request/response schemas
├── data/
│   └── feature_engineering.py # Sensor selection, rolling features, regime scaling
├── src/
│   ├── metrics.py             # RMSE, MAE, R2, and C-MAPSS NASA score
│   ├── model.py               # Multi-model pipeline (xgboost, random_forest, mlp)
│   ├── tuner.py               # Validation-based Optuna hyperparameter tuning
│   └── utils.py               # Data loading, unit-grouped train/val split, RUL prep
├── tests/                     # Unit & streaming parity tests (unittest / pytest)
├── .github/workflows/ci.yml   # GitHub Actions CI running tests
├── config.py                  # Pipeline & MLflow configuration
├── train.py                   # Baseline XGBoost + optional validation-based tuning
├── compare.py                 # Multi-seed, multi-model benchmark across FD001-FD004
├── benchmark_latency.py       # /stream_predict p50/p95 latency load test
├── simulator.py               # Streaming telemetry simulator
├── Dockerfile                 # Production inference container
├── docker-compose.yml         # Local MLflow + API stack
└── pyproject.toml             # Dependencies (managed with uv)
```

## Setup

Install dependencies with `uv`:

```bash
uv sync
```

Place the C-MAPSS files (`train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`, ..., `FD004`) in `./datasets/`.

## Training

`train.py` creates a unit-grouped train/validation split (keeping the official C-MAPSS test set untouched), trains a baseline XGBoost model, optionally runs Optuna tuning against validation data, selects the better model by validation RMSE, and registers the final pipeline in MLflow.

```bash
# Baseline XGBoost only
python train.py --dataset FD001

# Baseline with custom split/window/threshold
python train.py --dataset FD001 --val_size 0.2 --window 20 --threshold 125

# Baseline + Optuna tuning on validation data
python train.py --dataset FD001 --tune --n_trials 20
```

## Multi-Seed & Multi-Model Benchmark

`compare.py` compares `xgboost`, `random_forest`, and `mlp` across multiple random seeds and C-MAPSS datasets, logging to MLflow (`CMAPSS_Benchmark`) and saving raw and aggregated (`mean`/`std`) CSV reports to `./reports/`.

```bash
# Run all models across FD001-FD004 with default seeds (42, 67, 14, 99)
python compare.py

# Run a custom subset without MLflow
python compare.py --datasets FD001 FD003 --models xgboost mlp --seeds 42 67 --no_mlflow
```

### Tracked Metrics

| Metric | Description | Direction |
|---|---|---|
| `RMSE` | Root mean squared error (cycles) | Lower is better |
| `MAE` | Mean absolute error (cycles) | Lower is better |
| `R2` | Coefficient of determination | Higher is better |
| `NASA_Score` | C-MAPSS asymmetric score (penalizes late predictions more heavily) | Lower is better |

### Benchmark Results (`FD001`–`FD004`, seeds `42, 67, 14, 99`)

Generated with `python compare.py --tracking_uri sqlite:///mlflow.db --output_dir reports` (`window=20`, `threshold=125`, `val_size=0.2`). Full tables are saved to `reports/benchmark_results.csv` and `reports/benchmark_summary.csv`, and all runs are logged to the `CMAPSS_Benchmark` experiment in MLflow.

| Dataset | Model | Test RMSE (mean ± std) | Test MAE | Test R² | Test NASA Score |
|---|---|---:|---:|---:|---:|
| `FD001` | `xgboost` | 17.68 ± 0.33 | 12.59 | 0.805 | 1131.5 |
| `FD001` | `mlp` | 19.10 ± 0.14 | 14.08 | 0.773 | 1190.1 |
| `FD001` | `random_forest` | 19.76 ± 0.50 | 14.02 | 0.757 | 1733.0 |
| `FD002` | `mlp` | 17.45 ± 0.11 | 13.18 | 0.835 | 3036.2 |
| `FD002` | `xgboost` | 17.81 ± 0.05 | 13.48 | 0.828 | 2864.9 |
| `FD002` | `random_forest` | 18.08 ± 0.25 | 13.58 | 0.823 | 3335.7 |
| `FD003` | `xgboost` | 18.33 ± 1.01 | 12.89 | 0.780 | 1322.1 |
| `FD003` | `random_forest` | 19.27 ± 1.23 | 13.02 | 0.757 | 2125.2 |
| `FD003` | `mlp` | 19.55 ± 0.92 | 13.94 | 0.751 | 1581.7 |
| `FD004` | `mlp` | 19.89 ± 0.31 | 14.88 | 0.786 | 2694.2 |
| `FD004` | `xgboost` | 20.04 ± 0.11 | 14.74 | 0.783 | 3705.2 |
| `FD004` | `random_forest` | 20.20 ± 0.20 | 14.78 | 0.779 | 3236.4 |

## Serving API

Start MLflow (if not already running) and the FastAPI server:

```bash
mlflow ui --host 0.0.0.0 --port 8080
uv run fastapi run app/main.py --host 0.0.0.0 --port 8000
```

Optional streaming test:

```bash
python simulator.py
```

### Endpoints

- `GET /` — Service welcome message
- `GET /health` — Model load health check
- `POST /stream_predict` — Ingests one cycle of telemetry (`unit_number`, `cycle`, `setting1..3`, `sensors`) and returns the predicted RUL once the rolling window buffer is filled

## Configuration

Key environment variables (read in `config.py`):

- `MLFLOW_TRACKING_URI` — MLflow tracking server URI (default: `http://172.17.0.1:8080`)
- `MLFLOW_MODEL_NAME` / `MODEL_NAME` — Registered model name (default: `RUL_Pipeline_{dataset_name}`)
- `MLFLOW_MODEL_VERSION` — Model version to load (default: `1`)

## Tests & Streaming Parity

Run the full unit and streaming parity test suite (`tests/test_parity.py` streams synthetic engines through `/stream_predict` and checks exact match against offline predictions). GitHub Actions runs this suite automatically on push and pull requests via [.github/workflows/ci.yml](.github/workflows/ci.yml).

```bash
uv run python -m unittest discover -s tests -v
```

## Latency (`/stream_predict`)

Measure `p50`, `p95`, and `p99` inference latency after warming up the rolling window:

```bash
# In-process TestClient benchmark
python benchmark_latency.py --n_requests 200 --window 20 --dataset FD001

# Against a running server
python benchmark_latency.py --url http://localhost:8000 --n_requests 200
```

Measured in-process (`TestClient`, `FD001` XGBoost baseline, `window=20`, `n=200` post-warmup requests):

| Metric | Latency |
|---|---:|
| `mean` | 19.47 ms |
| `p50` | 16.29 ms |
| `p95` | 32.60 ms |
| `p99` | 111.73 ms |

## Docker

### Quick start with Docker Compose (MLflow + API)

Starts both the MLflow tracking server and the FastAPI inference service in one command (no external MLflow server required):

```bash
docker compose up --build
```

By default `api` connects to `http://mlflow:8080` and loads `RUL_Pipeline_FD001` version `1`. Override with `MLFLOW_MODEL_NAME` and `MLFLOW_MODEL_VERSION` as needed.

### Standalone API container

The image is built for inference only: it runs as a non-root user, includes a `/health` check, and loads registered models from MLflow over `MLFLOW_TRACKING_URI`.

```bash
# Build image
docker build -t aerostream-ai:latest .

# Run on Linux against a local MLflow server
docker run --rm --network host \
  -e MLFLOW_TRACKING_URI=http://localhost:8080 \
  -e MLFLOW_MODEL_NAME=RUL_Pipeline_FD003 \
  -e MLFLOW_MODEL_VERSION=1 \
  aerostream-ai:latest
```

## Datasets

| Dataset | Operating Conditions | Fault Modes |
|---|---|---|
| `FD001` | 1 (Sea level) | 1 (HPC degradation) |
| `FD002` | 6 | 1 (HPC degradation) |
| `FD003` | 1 (Sea level) | 2 (HPC + Fan degradation) |
| `FD004` | 6 | 2 (HPC + Fan degradation) |
