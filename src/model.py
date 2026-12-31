from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
from data.feature_engineering import DynamicSensorSelector, RegimeBasedScaler, TimeSeriesFeatureGenerator, FeatureSelector
from src.metrics import compute_metrics


SUPPORTED_MODELS = ("xgboost", "random_forest", "mlp")


def build_estimator(model_type: str, random_state: int = 42, model_params=None):
    """Build a regression estimator by name with sensible baseline defaults."""
    params = dict(model_params) if model_params else {}
    model_type = model_type.lower()

    if model_type == "xgboost":
        defaults = {
            "n_estimators": 100,
            "learning_rate": 0.05,
            "max_depth": 5,
            "random_state": random_state,
            "n_jobs": -1,
        }
        defaults.update(params)
        return XGBRegressor(**defaults)

    if model_type == "random_forest":
        defaults = {
            "n_estimators": 100,
            "max_depth": 12,
            "random_state": random_state,
            "n_jobs": -1,
        }
        defaults.update(params)
        return RandomForestRegressor(**defaults)

    if model_type == "mlp":
        defaults = {
            "hidden_layer_sizes": (64, 32),
            "activation": "relu",
            "learning_rate_init": 1e-3,
            "max_iter": 200,
            "early_stopping": True,
            "random_state": random_state,
        }
        defaults.update(params)
        return MLPRegressor(**defaults)

    raise ValueError(
        f"Unsupported model_type '{model_type}'. Expected one of: {SUPPORTED_MODELS}"
    )


class PredictiveModel:
    def __init__(self, config, model_params=None, model_type="xgboost", random_state=None):
        self.config = config
        self.model_type = model_type
        self.random_state = config.random_state if random_state is None else random_state
        self.window = config.window_size
        self.model = build_estimator(
            model_type=self.model_type,
            random_state=self.random_state,
            model_params=model_params,
        )

        self.pipeline = Pipeline([
            ('selector_dynamic', DynamicSensorSelector(config, threshold=1e-4)),
            ('feature_gen', TimeSeriesFeatureGenerator(window=self.window)),
            ('regime_scaler', RegimeBasedScaler(config)),
            ('final_drop', FeatureSelector()),
            ('model', self.model)
        ])

    def fit(self, X_train, y_train):
        self.pipeline.set_params(feature_gen__window=self.window)
        self.pipeline.fit(X_train, y_train)
        return self

    def evaluate_metrics(self, X, y, last_cycle_only=False):
        all_predictions = self.pipeline.predict(X)
        if last_cycle_only:
            last_cycle_mask = X.groupby('unit_number').cumcount(ascending=False) == 0
            y_pred = all_predictions[last_cycle_mask]
        else:
            y_pred = all_predictions

        return y, y_pred, compute_metrics(y, y_pred)

    def evaluate(self, X, y, last_cycle_only=False):
        y, y_pred, metrics = self.evaluate_metrics(X, y, last_cycle_only=last_cycle_only)
        return y, y_pred, metrics["rmse"]

    def train_and_evaluate(self, X_train, y_train, X_test, y_test):
        self.fit(X_train, y_train)
        y_test, y_pred, rmse = self.evaluate(X_test, y_test, last_cycle_only=True)
        print(f'Pipeline Complete! Test RMSE: {rmse:.2f} cycles')

        return y_test, y_pred, rmse
