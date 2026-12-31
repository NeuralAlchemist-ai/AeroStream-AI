import unittest
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import app.main as app_main
from config import PipelineConfig
from src.model import PredictiveModel
from src.utils import prepare_data


def _make_synthetic_engines(n_units=6, cycles_per_unit=25, seed=42):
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


def _row_to_payload(row, sensor_cols):
    return {
        "unit_number": int(row["unit_number"]),
        "cycle": int(row["cycle"]),
        "setting1": float(row["setting1"]),
        "setting2": float(row["setting2"]),
        "setting3": float(row["setting3"]),
        "sensors": {col: float(row[col]) for col in sensor_cols},
    }


class TestStreamingParity(unittest.TestCase):
    def setUp(self):
        self.window = 5
        self.config = PipelineConfig(num_clusters=2, window_size=self.window, random_state=42)
        train_df = _make_synthetic_engines(n_units=6, cycles_per_unit=20, seed=42)
        X_train, y_train = prepare_data(train_df, threshold=15)

        self.predictive_model = PredictiveModel(
            self.config,
            model_type="xgboost",
            model_params={"n_estimators": 20, "max_depth": 3},
            random_state=42,
        )
        self.predictive_model.fit(X_train, y_train)

        self._orig_model = app_main.model
        self._orig_window = app_main.WINDOW
        app_main.model = self.predictive_model.pipeline
        app_main.WINDOW = self.window
        app_main.STATE_STORE.clear()

        self.client = TestClient(app_main.app)

    def tearDown(self):
        app_main.model = self._orig_model
        app_main.WINDOW = self._orig_window
        app_main.STATE_STORE.clear()

    def test_health_reports_healthy_when_model_loaded(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "healthy")

    def test_stream_predictions_match_offline_predictions(self):
        test_df = _make_synthetic_engines(n_units=3, cycles_per_unit=12, seed=99)
        sensor_cols = self.config.sensor_cols

        for unit_id, unit_df in test_df.groupby("unit_number"):
            unit_df = unit_df.sort_values("cycle").reset_index(drop=True)
            for idx, row in unit_df.iterrows():
                payload = _row_to_payload(row, sensor_cols)
                response = self.client.post("/stream_predict", json=payload)
                self.assertEqual(response.status_code, 200, msg=response.text)
                body = response.json()

                if idx + 1 < self.window:
                    self.assertIsNone(body["prediction"])
                    self.assertIn("Buffering", body["status"])
                else:
                    self.assertEqual(body["status"], "predicted")
                    window_df = unit_df.iloc[idx + 1 - self.window : idx + 1].copy()
                    offline_pred = float(self.predictive_model.pipeline.predict(window_df)[-1])
                    api_pred = float(body["prediction"])
                    np.testing.assert_allclose(
                        api_pred,
                        offline_pred,
                        rtol=1e-5,
                        atol=1e-5,
                        err_msg=f"Parity mismatch for unit={unit_id}, cycle={int(row['cycle'])}",
                    )


if __name__ == "__main__":
    unittest.main()
