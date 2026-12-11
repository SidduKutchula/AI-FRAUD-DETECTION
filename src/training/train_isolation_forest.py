"""Isolation Forest anomaly detector trainer for fraud detection."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.training import DEFAULT_ISOLATION_FOREST_MODEL_PATH, run_single_model_cli


def resolve_contamination(
    y_train: pd.Series | None,
    contamination: float | str = "auto",
) -> float | str:
    """Resolve Isolation Forest contamination from observed fraud prevalence when auto."""
    if contamination != "auto" or y_train is None:
        return contamination
    positive_rate = float(np.mean(y_train))
    if 0.0 < positive_rate <= 0.5:
        return positive_rate
    return "auto"


def train_isolation_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series | None = None,
    n_estimators: int = 200,
    max_samples: int | float | str = 256,
    contamination: float | str = "auto",
    random_state: int = 42,
    n_jobs: int = -1,
) -> IsolationForest:
    """Fit an unsupervised Isolation Forest anomaly detector on transaction features."""
    resolved_contamination = resolve_contamination(y_train, contamination)
    resolved_max_samples: int | float | str = (
        min(max_samples, len(X_train))
        if isinstance(max_samples, int) and not isinstance(max_samples, bool)
        else max_samples
    )
    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=resolved_max_samples,
        contamination=resolved_contamination,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    model.fit(X_train)
    return model


if __name__ == "__main__":
    run_single_model_cli(
        train_isolation_forest,
        DEFAULT_ISOLATION_FOREST_MODEL_PATH,
        "Isolation Forest",
    )
