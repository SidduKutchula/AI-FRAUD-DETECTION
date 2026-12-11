"""End-to-end training and model comparison pipeline for Task 2."""

from pathlib import Path
from typing import Any

import pandas as pd

from src.data.load_data import DEFAULT_PROCESSED_DATA_PATH
from src.evaluation.evaluate import (
    DEFAULT_COMPARISON_CSV_PATH,
    DEFAULT_CONFUSION_MATRIX_PATH,
    evaluate_and_save_reports,
)
from src.features.feature_engineering import (
    DEFAULT_FEATURE_COLUMNS_PATH,
    DEFAULT_SCALER_PATH,
    load_and_prepare_data,
    save_feature_artifacts,
)
from src.training import (
    DEFAULT_ISOLATION_FOREST_MODEL_PATH,
    DEFAULT_LOGISTIC_MODEL_PATH,
    DEFAULT_RANDOM_FOREST_MODEL_PATH,
    save_model,
)
from src.training.train_isolation_forest import train_isolation_forest
from src.training.train_logistic import train_logistic_regression
from src.training.train_random_forest import train_random_forest


def _resolve_artifact_paths(
    models_dir: str | Path | None,
    reports_dir: str | Path | None,
) -> tuple[dict[str, Path], dict[str, Path]]:
    """Resolve model and report artifact paths, allowing custom base directories."""
    if models_dir is None:
        model_paths = {
            "scaler": DEFAULT_SCALER_PATH,
            "features": DEFAULT_FEATURE_COLUMNS_PATH,
            "logistic": DEFAULT_LOGISTIC_MODEL_PATH,
            "random_forest": DEFAULT_RANDOM_FOREST_MODEL_PATH,
            "isolation_forest": DEFAULT_ISOLATION_FOREST_MODEL_PATH,
        }
    else:
        m_dir = Path(models_dir)
        model_paths = {
            "scaler": m_dir / "scaler.pkl",
            "features": m_dir / "feature_columns.pkl",
            "logistic": m_dir / "logistic_regression.pkl",
            "random_forest": m_dir / "random_forest.pkl",
            "isolation_forest": m_dir / "isolation_forest.pkl",
        }

    if reports_dir is None:
        report_paths = {
            "comparison_csv": DEFAULT_COMPARISON_CSV_PATH,
            "confusion_matrix": DEFAULT_CONFUSION_MATRIX_PATH,
        }
    else:
        r_dir = Path(reports_dir)
        report_paths = {
            "comparison_csv": r_dir / "model_comparison.csv",
            "confusion_matrix": r_dir / "confusion_matrix.png",
        }

    return model_paths, report_paths


def run_training_pipeline(
    data_path: str | Path = DEFAULT_PROCESSED_DATA_PATH,
    models_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Prepare splits, train all three ML models, persist artifacts, and compare metrics."""
    X_train, X_test, y_train, y_test, scaler, feature_columns = load_and_prepare_data(
        data_path=data_path,
        test_size=test_size,
        random_state=random_state,
        apply_feature_engineering=True,
    )
    model_paths, report_paths = _resolve_artifact_paths(models_dir, reports_dir)

    save_feature_artifacts(
        scaler,
        feature_columns,
        scaler_path=model_paths["scaler"],
        feature_columns_path=model_paths["features"],
    )

    models = {
        "Logistic Regression": train_logistic_regression(
            X_train, y_train, random_state=random_state
        ),
        "Random Forest": train_random_forest(
            X_train, y_train, random_state=random_state
        ),
        "Isolation Forest": train_isolation_forest(
            X_train, y_train=y_train, random_state=random_state
        ),
    }

    save_model(models["Logistic Regression"], model_paths["logistic"])
    save_model(models["Random Forest"], model_paths["random_forest"])
    save_model(models["Isolation Forest"], model_paths["isolation_forest"])

    comparison_df = evaluate_and_save_reports(
        models,
        X_test,
        y_test,
        comparison_csv_path=report_paths["comparison_csv"],
        confusion_matrix_path=report_paths["confusion_matrix"],
    )
    return models, comparison_df


if __name__ == "__main__":
    _, comparison = run_training_pipeline()
    print("Task 2 Model Comparison Results:")
    print(comparison.to_string(index=False))
