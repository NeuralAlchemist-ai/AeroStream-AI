import unittest
import numpy as np
import pandas as pd

from config import PipelineConfig
from src.model import PredictiveModel, SUPPORTED_MODELS, build_estimator
from src.utils import prepare_data, split_train_val


def _make_synthetic_df(n_units=10, cycles_per_unit=20, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for unit in range(1, n_units + 1):
        for cycle in range(1, cycles_per_unit + 1):
            row = {
                "unit_number": unit,
                "cycle": cycle,
                "setting1": rng.normal(0.0, 0.1),
                "setting2": rng.normal(0.0, 0.1),
                "setting3": 100.0,
            }
            for i in range(1, 22):
                row[f"sensor{i}"] = rng.normal(0.0, 0.5) + 0.1 * cycle
            rows.append(row)
    return pd.DataFrame(rows)


class TestModel(unittest.TestCase):
    def test_build_estimator_invalid_type(self):
        with self.assertRaises(ValueError):
            build_estimator("unknown_model")

    def test_all_supported_models_fit_and_evaluate(self):
        df = _make_synthetic_df(n_units=10, cycles_per_unit=20)
        train_df, val_df = split_train_val(df, val_size=0.2, random_state=42)
        X_tr, y_tr = prepare_data(train_df, threshold=15)
        X_val, y_val = prepare_data(val_df, threshold=15)
        y_val_last = y_val[X_val.groupby("unit_number").cumcount(ascending=False) == 0]

        for model_type in SUPPORTED_MODELS:
            with self.subTest(model_type=model_type):
                config = PipelineConfig(num_clusters=2, window_size=5, random_state=42)
                params = {"max_iter": 20, "hidden_layer_sizes": (16,)} if model_type == "mlp" else {"n_estimators": 10}
                model = PredictiveModel(
                    config,
                    model_params=params,
                    model_type=model_type,
                    random_state=42,
                )
                model.fit(X_tr, y_tr)

                _, preds_all, metrics_all = model.evaluate_metrics(X_val, y_val, last_cycle_only=False)
                self.assertEqual(len(preds_all), len(y_val))
                self.assertTrue(np.isfinite(metrics_all["rmse"]))
                self.assertTrue(np.isfinite(metrics_all["mae"]))
                self.assertTrue(np.isfinite(metrics_all["r2"]))
                self.assertTrue(np.isfinite(metrics_all["nasa_score"]))

                _, preds_last, metrics_last = model.evaluate_metrics(X_val, y_val_last, last_cycle_only=True)
                self.assertEqual(len(preds_last), val_df["unit_number"].nunique())
                self.assertTrue(np.isfinite(metrics_last["rmse"]))


if __name__ == "__main__":
    unittest.main()
