"""Logistic Regression trainer for credit card fraud detection."""

import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.training import DEFAULT_LOGISTIC_MODEL_PATH, run_single_model_cli


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    alpha: float = 1.0,
    max_iter: int = 1000,
    class_weight: str | dict[int, float] | None = "balanced",
    random_state: int = 42,
) -> LogisticRegression:
    """Fit a class-weighted Logistic Regression classifier."""
    model = LogisticRegression(
        alpha=alpha,
        max_iter=max_iter,
        class_weight=class_weight,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


if __name__ == "__main__":
    run_single_model_cli(
        train_logistic_regression,
        DEFAULT_LOGISTIC_MODEL_PATH,
        "Logistic Regression",
    )
