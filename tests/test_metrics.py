import unittest
import numpy as np

from src.metrics import compute_metrics, nasa_score


class TestMetrics(unittest.TestCase):
    def test_nasa_score_zero_error(self):
        y = np.array([10.0, 50.0, 125.0])
        self.assertEqual(nasa_score(y, y), 0.0)

    def test_nasa_score_penalizes_late_more_than_early(self):
        y_true = np.array([50.0])
        early_score = nasa_score(y_true, np.array([40.0]))
        late_score = nasa_score(y_true, np.array([60.0]))
        self.assertGreater(late_score, early_score)

    def test_nasa_score_handles_large_errors_without_overflow(self):
        score = nasa_score(np.array([0.0]), np.array([10000.0]))
        self.assertTrue(np.isfinite(score))

    def test_compute_metrics_perfect_prediction(self):
        y = np.array([0.0, 25.0, 50.0, 100.0])
        metrics = compute_metrics(y, y)
        self.assertEqual(set(metrics.keys()), {"rmse", "mae", "r2", "nasa_score"})
        self.assertAlmostEqual(metrics["rmse"], 0.0)
        self.assertAlmostEqual(metrics["mae"], 0.0)
        self.assertAlmostEqual(metrics["r2"], 1.0)
        self.assertAlmostEqual(metrics["nasa_score"], 0.0)


if __name__ == "__main__":
    unittest.main()
