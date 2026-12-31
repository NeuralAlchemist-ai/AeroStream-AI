import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def nasa_score(y_true, y_pred) -> float:
    """Compute the C-MAPSS asymmetric PHM scoring function.
    Late predictions (y_pred >= y_true) are penalized more heavily than early ones.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    diff = np.clip(y_pred - y_true, -500.0, 500.0)
    scores = np.where(diff < 0, np.exp(-diff / 13.0) - 1.0, np.exp(diff / 10.0) - 1.0)
    return float(np.sum(scores))


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    """Compute RMSE, MAE, R2, and NASA asymmetric score."""
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "nasa_score": nasa_score(y_true, y_pred),
    }
