import argparse
import mlflow
from config import PipelineConfig
from src.model import PredictiveModel
from src.tuner import HyperparameterTuner
from src.utils import load_data, prepare_data, split_train_val


def parse_args():
    parser = argparse.ArgumentParser(description='Run the predictive maintenance pipeline.')
    parser.add_argument('--dataset', type=str, default='FD001', help='Dataset name (default: FD001)')
    parser.add_argument('--val_size', type=float, default=0.2, help='Fraction of training units for validation (default: 0.2)')
    parser.add_argument('--window', type=int, default=20, help='Rolling window size for baseline model (default: 20)')
    parser.add_argument('--threshold', type=int, default=125, help='RUL clip threshold for baseline model (default: 125)')
    parser.add_argument('--tune', action='store_true', help='Run Optuna hyperparameter tuning on validation data')
    parser.add_argument('--n_trials', type=int, default=20, help='Number of trials for Tuner (default: 20)')
    return parser.parse_args()


def log_production_model(pipeline, dataset_name):
    mlflow.sklearn.log_model(
        sk_model=pipeline,
        name="model",
        registered_model_name=f"RUL_Pipeline_{dataset_name}",
        skops_trusted_types=[
            'config.PipelineConfig',
            'data.feature_engineering.DynamicSensorSelector',
            'data.feature_engineering.FeatureSelector',
            'data.feature_engineering.RegimeBasedScaler',
            'data.feature_engineering.TimeSeriesFeatureGenerator',
            'sklearn.cluster._kmeans.KMeans',
            'sklearn.preprocessing._data.StandardScaler',
            'xgboost.core.Booster',
            'xgboost.sklearn.XGBRegressor',
        ],
    )


if __name__ == "__main__":
    args = parse_args()
    DATASET_NAME = args.dataset
    config = PipelineConfig(dataset_name=DATASET_NAME)
    DATA_PATH = config.data_path
    URL = config.url

    mlflow.set_tracking_uri(URL)
    mlflow.set_experiment(f"CMAPSS_{DATASET_NAME}")

    raw_train_df, X_test, act_df = load_data(DATA_PATH, DATASET_NAME)
    train_split_df, val_split_df = split_train_val(
        raw_train_df, val_size=args.val_size, random_state=config.random_state
    )
    print(
        f"Dataset {DATASET_NAME} split -> "
        f"Train: {train_split_df['unit_number'].nunique()} units ({len(train_split_df)} rows) | "
        f"Val: {val_split_df['unit_number'].nunique()} units ({len(val_split_df)} rows) | "
        f"Test: {X_test['unit_number'].nunique()} units ({len(X_test)} rows)"
    )

    baseline_window = args.window
    baseline_threshold = args.threshold
    config.window_size = baseline_window
    baseline_params = {
        'window': baseline_window,
        'threshold': baseline_threshold,
    }

    with mlflow.start_run(run_name='Baseline XGBoost'):
        mlflow.set_tags({"framework": "XGBoost", "phase": "baseline", "dataset": DATASET_NAME})
        mlflow.log_params({
            'val_size': args.val_size,
            'window': baseline_window,
            'threshold': baseline_threshold,
        })

        X_tr, y_tr = prepare_data(train_split_df, threshold=baseline_threshold)
        X_val, y_val = prepare_data(val_split_df, threshold=baseline_threshold)
        y_test_baseline = act_df.clip(upper=baseline_threshold).values.ravel()

        baseline_pipeline = PredictiveModel(config)
        baseline_pipeline.fit(X_tr, y_tr)
        _, _, baseline_val_metrics = baseline_pipeline.evaluate_metrics(X_val, y_val, last_cycle_only=False)
        _, _, baseline_test_metrics = baseline_pipeline.evaluate_metrics(X_test, y_test_baseline, last_cycle_only=True)
        baseline_val_rmse = baseline_val_metrics["rmse"]
        baseline_test_rmse = baseline_test_metrics["rmse"]

        mlflow.log_params({
            k: v for k, v in baseline_pipeline.model.get_params().items()
            if k in ['n_estimators', 'learning_rate', 'max_depth', 'random_state']
        })
        mlflow.log_metrics({
            'Val_RMSE': baseline_val_metrics['rmse'],
            'Val_MAE': baseline_val_metrics['mae'],
            'Val_R2': baseline_val_metrics['r2'],
            'Val_NASA_Score': baseline_val_metrics['nasa_score'],
            'Test_RMSE': baseline_test_metrics['rmse'],
            'Test_MAE': baseline_test_metrics['mae'],
            'Test_R2': baseline_test_metrics['r2'],
            'Test_NASA_Score': baseline_test_metrics['nasa_score'],
        })
        print(
            f"Baseline XGBoost -> Val RMSE: {baseline_val_rmse:.2f} | "
            f"Test RMSE: {baseline_test_rmse:.2f} | "
            f"MAE: {baseline_test_metrics['mae']:.2f} | "
            f"R2: {baseline_test_metrics['r2']:.3f} | "
            f"NASA: {baseline_test_metrics['nasa_score']:.1f}"
        )

    selected_phase = 'baseline'
    best_params = baseline_params
    best_val_rmse = baseline_val_rmse
    best_window = baseline_window
    best_threshold = baseline_threshold
    best_model_params = {}

    if args.tune:
        tuner = HyperparameterTuner(config)
        with mlflow.start_run(run_name='Tuning with Optuna'):
            mlflow.set_tags({"framework": "XGBoost", "phase": "tuning", "dataset": DATASET_NAME})
            mlflow.log_param('val_size', args.val_size)
            mlflow.log_param('n_trials', args.n_trials)

            tuned_params = tuner.tune(train_split_df, val_split_df, n_trials=args.n_trials)
            tuned_val_rmse = tuner.best_value_
            mlflow.log_metric('Best_Val_RMSE', tuned_val_rmse)
            mlflow.log_params(tuned_params)
            print(f"Best Tuned XGBoost -> Val RMSE: {tuned_val_rmse:.2f}")

        if tuned_val_rmse < baseline_val_rmse:
            selected_phase = 'tuned'
            best_params = tuned_params
            best_val_rmse = tuned_val_rmse
            best_window = best_params.get('window', baseline_window)
            best_threshold = best_params.get('threshold', baseline_threshold)
            best_model_params = {k: v for k, v in best_params.items() if k not in ['window', 'threshold']}
            print("Selected tuned model based on validation RMSE.")
        else:
            print("Baseline model performed better on validation data; keeping baseline.")

    config.window_size = best_window

    with mlflow.start_run(run_name='Production Model'):
        mlflow.set_tags({
            "framework": "Scikit-Learn",
            "phase": "production",
            "selected_phase": selected_phase,
            "dataset": DATASET_NAME,
        })
        mlflow.log_params({**best_params, 'val_size': args.val_size})
        mlflow.log_metric('Val_RMSE', best_val_rmse)

        X_train_full, y_train_full = prepare_data(raw_train_df, threshold=best_threshold)
        y_test = act_df.clip(upper=best_threshold).values.ravel()

        final_pipeline = PredictiveModel(config, model_params=best_model_params)
        _, _, test_rmse = final_pipeline.train_and_evaluate(
            X_train_full, y_train_full, X_test, y_test
        )

        mlflow.log_metric('Test_RMSE', test_rmse)
        log_production_model(final_pipeline.pipeline, DATASET_NAME)


