"""Model evaluation and performance comparison for fraud detection models."""

import os
import tempfile
from pathlib import Path
from typing import Any

# Ensure Matplotlib has a writable cache directory in restricted environments.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.data.load_data import DEFAULT_PROCESSED_DATA_PATH, PROJECT_ROOT
from src.features.feature_engineering import (
    DEFAULT_FEATURE_COLUMNS_PATH,
    DEFAULT_SCALER_PATH,
    load_test_split,
)
from src.training import (
    DEFAULT_ISOLATION_FOREST_MODEL_PATH,
    DEFAULT_LOGISTIC_MODEL_PATH,
    DEFAULT_RANDOM_FOREST_MODEL_PATH,
    load_model,
)

DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_COMPARISON_CSV_PATH = DEFAULT_REPORTS_DIR / "model_comparison.csv"
DEFAULT_CONFUSION_MATRIX_PATH = DEFAULT_REPORTS_DIR / "confusion_matrix.png"

ModelPredictions = dict[str, tuple[np.ndarray, np.ndarray]]


def predict_labels_and_scores(
    model: Any,
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Return binary fraud predictions ({0, 1}) and continuous fraud risk scores.

    For IsolationForest, `-1` (outlier) maps to `1` (fraud), `+1` maps to `0`,
    and `-decision_function(X)` provides higher scores for stronger anomalies.
    """
    if isinstance(model, IsolationForest):
        raw_preds = model.predict(X)
        y_pred = (raw_preds == -1).astype(int)
        y_score = -model.decision_function(X)
        return y_pred, y_score

    y_pred = np.asarray(model.predict(X), dtype=int)
    if hasattr(model, "predict_proba"):
        y_score = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    elif hasattr(model, "decision_function"):
        y_score = np.asarray(model.decision_function(X), dtype=float)
    else:
        y_score = y_pred.astype(float)
    return y_pred, y_score


def predict_all(
    models: dict[str, Any],
    X_test: pd.DataFrame,
) -> ModelPredictions:
    """Compute binary predictions and risk scores once for each model."""
    return {
        name: predict_labels_and_scores(model, X_test)
        for name, model in models.items()
    }


def _compute_metrics_from_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, Any]:
    """Compute classification metrics and confusion matrix counts from predictions."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    has_both_classes = len(np.unique(y_true)) >= 2

    roc_auc = float(roc_auc_score(y_true, y_score)) if has_both_classes else float("nan")
    pr_auc = (
        float(average_precision_score(y_true, y_score))
        if has_both_classes
        else float("nan")
    )

    return {
        "model": model_name,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "roc_auc": round(roc_auc, 6) if np.isfinite(roc_auc) else roc_auc,
        "pr_auc": round(pr_auc, 6) if np.isfinite(pr_auc) else pr_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_model(
    model_name: str,
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Compute fraud classification metrics and confusion matrix counts for one model."""
    y_true = np.asarray(y_test, dtype=int)
    y_pred, y_score = predict_labels_and_scores(model, X_test)
    return _compute_metrics_from_predictions(model_name, y_true, y_pred, y_score)


def compute_confusion_matrix(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> np.ndarray:
    """Return the 2x2 confusion matrix [[TN, FP], [FN, TP]] for a model."""
    y_true = np.asarray(y_test, dtype=int)
    y_pred, _ = predict_labels_and_scores(model, X_test)
    return confusion_matrix(y_true, y_pred, labels=[0, 1])


def compute_roc_curve(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_score: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (fpr, tpr, roc_auc) for a model on the test set."""
    y_true = np.asarray(y_test, dtype=int)
    if len(np.unique(y_true)) < 2:
        raise ValueError("ROC curve requires both positive and negative classes in y_test.")
    scores = y_score if y_score is not None else predict_labels_and_scores(model, X_test)[1]
    fpr, tpr, _ = roc_curve(y_true, scores)
    auc = float(roc_auc_score(y_true, scores))
    return fpr, tpr, auc


def compare_models(
    models: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save_csv_path: str | Path | None = DEFAULT_COMPARISON_CSV_PATH,
    predictions: ModelPredictions | None = None,
) -> pd.DataFrame:
    """Evaluate all models on the test set and optionally save comparison CSV."""
    y_true = np.asarray(y_test, dtype=int)
    preds = predictions if predictions is not None else predict_all(models, X_test)

    rows = [
        _compute_metrics_from_predictions(name, y_true, y_pred, y_score)
        for name, (y_pred, y_score) in preds.items()
    ]
    comparison_df = (
        pd.DataFrame(rows)
        .sort_values(by=["f1_score", "pr_auc"], ascending=False)
        .reset_index(drop=True)
    )

    if save_csv_path is not None:
        csv_path = Path(save_csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        comparison_df.to_csv(csv_path, index=False)

    return comparison_df


def save_confusion_matrix_plot(
    models: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_path: str | Path = DEFAULT_CONFUSION_MATRIX_PATH,
    predictions: ModelPredictions | None = None,
) -> Path:
    """Render and save side-by-side confusion matrices for all compared models."""
    y_true = np.asarray(y_test, dtype=int)
    preds = predictions if predictions is not None else predict_all(models, X_test)
    n_models = len(preds)
    fig, axes = plt.subplots(1, n_models, figsize=(5.2 * n_models, 4.4))
    if n_models == 1:
        axes = [axes]

    labels = ["Legit (0)", "Fraud (1)"]
    for ax, (name, (y_pred, _)) in zip(axes, preds.items()):
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        rec = recall_score(y_true, y_pred, zero_division=0)
        prec = precision_score(y_true, y_pred, zero_division=0)

        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
        )
        ax.set_title(f"{name}\nPrecision: {prec:.3f} | Recall: {rec:.3f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def evaluate_and_save_reports(
    models: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    comparison_csv_path: str | Path = DEFAULT_COMPARISON_CSV_PATH,
    confusion_matrix_path: str | Path = DEFAULT_CONFUSION_MATRIX_PATH,
) -> pd.DataFrame:
    """Evaluate all models in one inference pass and write CSV & confusion matrix reports."""
    preds = predict_all(models, X_test)
    comparison_df = compare_models(
        models,
        X_test,
        y_test,
        save_csv_path=comparison_csv_path,
        predictions=preds,
    )
    save_confusion_matrix_plot(
        models,
        X_test,
        y_test,
        output_path=confusion_matrix_path,
        predictions=preds,
    )
    return comparison_df


def evaluate_saved_models(
    data_path: str | Path = DEFAULT_PROCESSED_DATA_PATH,
    scaler_path: str | Path = DEFAULT_SCALER_PATH,
    feature_columns_path: str | Path = DEFAULT_FEATURE_COLUMNS_PATH,
    logistic_path: str | Path = DEFAULT_LOGISTIC_MODEL_PATH,
    random_forest_path: str | Path = DEFAULT_RANDOM_FOREST_MODEL_PATH,
    isolation_forest_path: str | Path = DEFAULT_ISOLATION_FOREST_MODEL_PATH,
    comparison_csv_path: str | Path = DEFAULT_COMPARISON_CSV_PATH,
    confusion_matrix_path: str | Path = DEFAULT_CONFUSION_MATRIX_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> pd.DataFrame:
    """Load saved artifacts and evaluate all three models on the held-out test split."""
    X_test_scaled, y_test = load_test_split(
        data_path=data_path,
        scaler_path=scaler_path,
        feature_columns_path=feature_columns_path,
        test_size=test_size,
        random_state=random_state,
    )

    models = {
        "Logistic Regression": load_model(logistic_path),
        "Random Forest": load_model(random_forest_path),
        "Isolation Forest": load_model(isolation_forest_path),
    }
    return evaluate_and_save_reports(
        models,
        X_test_scaled,
        y_test,
        comparison_csv_path=comparison_csv_path,
        confusion_matrix_path=confusion_matrix_path,
    )


if __name__ == "__main__":
    results = evaluate_saved_models()
    print("=== Task 3: Model Evaluation Metrics ===")
    print(results.to_string(index=False))
    print("\n=== Confusion Matrices [[TN, FP], [FN, TP]] ===")
    for row in results.to_dict(orient="records"):
        print(f"{row['model']}: [[{row['tn']}, {row['fp']}], [{row['fn']}, {row['tp']}]]")
