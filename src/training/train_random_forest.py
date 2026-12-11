"""Random Forest trainer for credit card fraud detection."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.training import DEFAULT_RANDOM_FOREST_MODEL_PATH, run_single_model_cli


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = 100,
    max_depth: int | None = 16,
    min_samples_leaf: int = 2,
    class_weight: str | dict[int, float] | None = "balanced_subsample",
    random_state: int = 42,
    n_jobs: int = -1,
) -> RandomForestClassifier:
    """Fit a Random Forest classifier tailored for imbalanced fraud detection."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    model.fit(X_train, y_train)
    return model


if __name__ == "__main__":
    run_single_model_cli(
        train_random_forest,
        DEFAULT_RANDOM_FOREST_MODEL_PATH,
        "Random Forest",
    )
