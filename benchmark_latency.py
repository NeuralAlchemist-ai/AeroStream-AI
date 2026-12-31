import argparse
import time
import numpy as np
import pandas as pd
import requests
from fastapi.testclient import TestClient

import app.main as app_main
from config import PipelineConfig
from src.model import PredictiveModel
from src.utils import load_data, prepare_data


def _make_payload(row, sensor_cols):
    return {
        "unit_number": int(row["unit_number"]),
        "cycle": int(row["cycle"]),
        "setting1": float(row["setting1"]),
        "setting2": float(row["setting2"]),
        "setting3": float(row["setting3"]),
        "sensors": {col: float(row[col]) for col in sensor_cols},
    }


def _make_synthetic_df(n_units=8, cycles_per_unit=30, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for unit in range(1, n_units + 1):
        for cycle in range(1, cycles_per_unit + 1):
            row = {
                "unit_number": unit,
                "cycle": cycle,
                "setting1": float(rng.normal(0.0, 0.1)),
                "setting2": float(rng.normal(0.0, 0.1)),
                "setting3": 100.0,
            }
            for i in range(1, 22):
                row[f"sensor{i}"] = float(rng.normal(0.0, 0.5) + 0.1 * cycle)
            rows.append(row)
    return pd.DataFrame(rows)


def _send_request(client, url: str | None, payload: dict):
    if url:
        response = requests.post(f"{url.rstrip('/')}/stream_predict", json=payload, timeout=10)
    else:
        response = client.post("/stream_predict", json=payload)
    if response.status_code != 200:
        raise RuntimeError(f"Request failed ({response.status_code}): {response.text}")
    return response.json()


def run_latency_benchmark(
    n_requests: int = 200,
    window: int = 20,
    dataset: str = "FD001",
    url: str | None = None,
) -> dict[str, float]:
    config = PipelineConfig(dataset_name=dataset, window_size=window)
    sensor_cols = config.sensor_cols
    client = None

    if url is None:
        try:
            train_df, test_df, _ = load_data(config.data_path, dataset)
            stream_df = test_df[test_df["unit_number"] == 1].sort_values("cycle").reset_index(drop=True)
        except FileNotFoundError:
            train_df = _make_synthetic_df(n_units=8, cycles_per_unit=30)
            stream_df = _make_synthetic_df(n_units=1, cycles_per_unit=window + 5, seed=99)

        X_train, y_train = prepare_data(train_df, threshold=125)
        pm = PredictiveModel(config, model_type="xgboost")
        pm.fit(X_train, y_train)

        app_main.model = pm.pipeline
        app_main.WINDOW = window
        app_main.STATE_STORE.clear()
        client = TestClient(app_main.app)
    else:
        try:
            _, test_df, _ = load_data(config.data_path, dataset)
            stream_df = test_df[test_df["unit_number"] == 1].sort_values("cycle").reset_index(drop=True)
        except FileNotFoundError:
            stream_df = _make_synthetic_df(n_units=1, cycles_per_unit=window + 5, seed=99)

    warmup_rows = stream_df.head(window)
    for _, row in warmup_rows.iterrows():
        _send_request(client, url, _make_payload(row, sensor_cols))

    base_row = stream_df.iloc[min(window, len(stream_df) - 1)]
    latencies_ms = []
    for i in range(n_requests):
        payload = _make_payload(base_row, sensor_cols)
        payload["cycle"] = window + 1 + i
        start = time.perf_counter()
        body = _send_request(client, url, payload)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if body.get("status") != "predicted":
            raise RuntimeError(f"Expected 'predicted' status after warmup, got: {body}")
        latencies_ms.append(elapsed_ms)

    arr = np.asarray(latencies_ms, dtype=float)
    stats = {
        "n_requests": float(n_requests),
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
    }
    mode = f"live ({url})" if url else "in-process TestClient"
    print(
        f"/stream_predict latency [{mode}, n={n_requests}, window={window}] -> "
        f"mean={stats['mean_ms']:.2f} ms | p50={stats['p50_ms']:.2f} ms | "
        f"p95={stats['p95_ms']:.2f} ms | p99={stats['p99_ms']:.2f} ms"
    )
    return stats


def parse_args():
    parser = argparse.ArgumentParser(description="Measure /stream_predict p50/p95 latency.")
    parser.add_argument("--n_requests", type=int, default=200, help="Number of post-warmup requests (default: 200)")
    parser.add_argument("--window", type=int, default=20, help="Rolling window size (default: 20)")
    parser.add_argument("--dataset", type=str, default="FD001", help="Dataset used for in-process mode (default: FD001)")
    parser.add_argument("--url", type=str, default=None, help="Optional live server base URL (e.g. http://localhost:8000)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_latency_benchmark(
        n_requests=args.n_requests,
        window=args.window,
        dataset=args.dataset,
        url=args.url,
    )
