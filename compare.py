import argparse
from pathlib import Path
import mlflow
import pandas as pd

from config import PipelineConfig
from src.model import PredictiveModel, SUPPORTED_MODELS
from src.utils import load_data, prepare_data, split_train_val


ALL_DATASETS = ("FD001", "FD002", "FD003", "FD004")
DEFAULT_SEEDS = (42, 67, 14, 99)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run multi-seed, multi-model comparison across C-MAPSS datasets."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(ALL_DATASETS),
        help="Datasets to evaluate (default: FD001 FD002 FD003 FD004)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(SUPPORTED_MODELS),
        choices=list(SUPPORTED_MODELS),
        help=f"Models to compare (default: {' '.join(SUPPORTED_MODELS)})",
    )

    parser.add_argument(
        "--val_size",
        type=float,
        default=0.2,
        help="Fraction of training units for validation (default: 0.2)",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=20,
        help="Rolling window size (default: 20)",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=125,
        help="RUL clipping threshold (default: 125)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="reports",
        help="Directory to write CSV benchmark reports (default: reports)",
    )
    parser.add_argument(
        "--tracking_uri",
        type=str,
        default=None,
        help="Optional MLflow tracking URI override",
    )
    parser.add_argument(
        "--no_mlflow",
        action="store_true",
        help="Disable MLflow logging and only print/save CSV results",
    )
    return parser.parse_args()


def _log_metrics_to_mlflow(prefix: str, metrics: dict[str, float]):
    mlflow.log_metrics({
        f"{prefix}_RMSE": metrics["rmse"],
        f"{prefix}_MAE": metrics["mae"],
        f"{prefix}_R2": metrics["r2"],
        f"{prefix}_NASA_Score": metrics["nasa_score"],
    })


def summarize_results(results_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate mean and std of validation and test metrics across seeds."""
    metric_cols = [
        "val_rmse", "val_mae", "val_r2", "val_nasa_score",
        "test_rmse", "test_mae", "test_r2", "test_nasa_score",
    ]
    summary = (
        results_df.groupby(["dataset", "model"], as_index=False)[metric_cols]
        .agg(["mean", "std"])
    )
    summary.columns = [
        f"{col}_{stat}" if stat else col
        for col, stat in summary.columns.to_flat_index()
    ]
    return summary.sort_values(["dataset", "test_rmse_mean"]).reset_index(drop=True)


def run_benchmark(
    datasets=ALL_DATASETS,
    models=SUPPORTED_MODELS,
    seeds=DEFAULT_SEEDS,
    val_size: float = 0.2,
    window: int = 20,
    threshold: int = 125,
    output_dir: str = "reports",
    tracking_uri: str | None = None,
    use_mlflow: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all (dataset, model, seed) combinations and return raw + summary tables."""
    if use_mlflow:
        base_config = PipelineConfig()
        mlflow.set_tracking_uri(tracking_uri or base_config.url)
        mlflow.set_experiment("CMAPSS_Benchmark")

    rows = []

    for dataset_name in datasets:
        base_config = PipelineConfig(dataset_name=dataset_name)
        raw_train_df, X_test, act_df = load_data(base_config.data_path, dataset_name)
        y_test = act_df.clip(upper=threshold).values.ravel()

        for seed in seeds:
            train_split_df, val_split_df = split_train_val(
                raw_train_df, val_size=val_size, random_state=seed
            )
            X_tr, y_tr = prepare_data(train_split_df, threshold=threshold)
            X_val, y_val = prepare_data(val_split_df, threshold=threshold)

            for model_type in models:
                config = PipelineConfig(
                    dataset_name=dataset_name,
                    random_state=seed,
                    window_size=window,
                )
                pipeline = PredictiveModel(
                    config,
                    model_type=model_type,
                    random_state=seed,
                )
                pipeline.fit(X_tr, y_tr)

                _, _, val_metrics = pipeline.evaluate_metrics(X_val, y_val, last_cycle_only=False)
                _, _, test_metrics = pipeline.evaluate_metrics(X_test, y_test, last_cycle_only=True)

                if use_mlflow:
                    run_name = f"{dataset_name}_{model_type}_seed{seed}"
                    with mlflow.start_run(run_name=run_name):
                        mlflow.set_tags({
                            "phase": "benchmark",
                            "dataset": dataset_name,
                            "model": model_type,
                            "seed": str(seed),
                        })
                        mlflow.log_params({
                            "dataset": dataset_name,
                            "model": model_type,
                            "seed": seed,
                            "val_size": val_size,
                            "window": window,
                            "threshold": threshold,
                        })
                        _log_metrics_to_mlflow("Val", val_metrics)
                        _log_metrics_to_mlflow("Test", test_metrics)

                row = {
                    "dataset": dataset_name,
                    "model": model_type,
                    "seed": seed,
                    "val_rmse": val_metrics["rmse"],
                    "val_mae": val_metrics["mae"],
                    "val_r2": val_metrics["r2"],
                    "val_nasa_score": val_metrics["nasa_score"],
                    "test_rmse": test_metrics["rmse"],
                    "test_mae": test_metrics["mae"],
                    "test_r2": test_metrics["r2"],
                    "test_nasa_score": test_metrics["nasa_score"],
                }
                rows.append(row)
                print(
                    f"[{dataset_name}] {model_type:13s} | seed={seed:<4d} | "
                    f"Val RMSE={val_metrics['rmse']:5.2f} MAE={val_metrics['mae']:5.2f} R2={val_metrics['r2']:.3f} | "
                    f"Test RMSE={test_metrics['rmse']:5.2f} MAE={test_metrics['mae']:5.2f} "
                    f"R2={test_metrics['r2']:.3f} NASA={test_metrics['nasa_score']:8.1f}"
                )

    results_df = pd.DataFrame(rows)
    summary_df = summarize_results(results_df)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results_file = out_path / "benchmark_results.csv"
    summary_file = out_path / "benchmark_summary.csv"
    results_df.to_csv(results_file, index=False)
    summary_df.to_csv(summary_file, index=False)

    print("\nSummary (mean +/- std across seeds):")
    print(
        summary_df[
            [
                "dataset",
                "model",
                "test_rmse_mean",
                "test_rmse_std",
                "test_mae_mean",
                "test_r2_mean",
                "test_nasa_score_mean",
            ]
        ].to_string(index=False, float_format=lambda v: f"{v:.3f}")
    )
    print(f"\nSaved raw results to {results_file}")
    print(f"Saved summary to {summary_file}")

    return results_df, summary_df


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        datasets=args.datasets,
        models=args.models,
        seeds=args.seeds,
        val_size=args.val_size,
        window=args.window,
        threshold=args.threshold,
        output_dir=args.output_dir,
        tracking_uri=args.tracking_uri,
        use_mlflow=not args.no_mlflow,
    )
