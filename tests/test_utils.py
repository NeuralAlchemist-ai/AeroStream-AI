import unittest
import numpy as np
import pandas as pd

from src.utils import prepare_data, split_train_val


def _make_synthetic_df(n_units=10, cycles_per_unit=15, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for unit in range(1, n_units + 1):
        for cycle in range(1, cycles_per_unit + 1):
            row = {
                "unit_number": unit,
                "cycle": cycle,
                "setting1": rng.normal(),
                "setting2": rng.normal(),
                "setting3": 100.0,
            }
            for i in range(1, 22):
                row[f"sensor{i}"] = rng.normal() + 0.05 * cycle
            rows.append(row)
    return pd.DataFrame(rows)


class TestUtils(unittest.TestCase):
    def test_split_train_val_disjoint_units_and_size(self):
        df = _make_synthetic_df(n_units=10, cycles_per_unit=12)
        train_df, val_df = split_train_val(df, val_size=0.2, random_state=42)

        train_units = set(train_df["unit_number"].unique())
        val_units = set(val_df["unit_number"].unique())
        self.assertTrue(train_units.isdisjoint(val_units))
        self.assertEqual(len(train_units), 8)
        self.assertEqual(len(val_units), 2)
        self.assertEqual(len(train_df) + len(val_df), len(df))

    def test_split_train_val_reproducible(self):
        df = _make_synthetic_df(n_units=10, cycles_per_unit=10)
        tr1, va1 = split_train_val(df, val_size=0.3, random_state=123)
        tr2, va2 = split_train_val(df, val_size=0.3, random_state=123)
        pd.testing.assert_frame_equal(tr1, tr2)
        pd.testing.assert_frame_equal(va1, va2)

    def test_prepare_data_rul_and_clipping(self):
        df = _make_synthetic_df(n_units=2, cycles_per_unit=10)
        X, y = prepare_data(df, threshold=6)
        self.assertNotIn("RUL", X.columns)
        self.assertNotIn("max_cycle", X.columns)
        self.assertEqual(len(X), len(y))
        self.assertEqual(y.max(), 6)
        self.assertEqual(y.min(), 0)


if __name__ == "__main__":
    unittest.main()
