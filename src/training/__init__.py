"""Model training helpers and artifact persistence utilities."""

from importlib import import_module
from pathlib import Path
from typing import Any, Callable

import joblib

from src.features.feature_engineering import (
    DEFAULT_MODELS_DIR,
    load_and_prepare_data,
    save_feature_artifacts,
)

DEFAULT_LOGISTIC_MODEL_PATH = DEFAULT_MODELS_DIR / "logistic_regression.pkl"
DEFAULT_RANDOM_FOREST_MODEL_PATH = DEFAULT_MODELS_DIR / "random_forest.pkl"
DEFAULT_ISOLATION_FOREST_MODEL_PATH = DEFAULT_MODELS_DIR / "isolation_forest.pkl"

__all__ = [
    "DEFAULT_ISOLATION_FOREST_MODEL_PATH",
    "DEFAULT_LOGISTIC_MODEL_PATH",
    "DEFAULT_RANDOM_FOREST_MODEL_PATH",
    "load_model",
    "run_single_model_cli",
    "run_training_pipeline",
    "save_model",
    "train_isolation_forest",
    "train_logistic_regression",
    "train_random_forest",
]

_LAZY_EXPORTS = {
    "train_logistic_regression": (
        "src.training.train_logistic",
        "train_logistic_regression",
    ),
    "train_random_forest": (
        "src.training.train_random_forest",
        "train_random_forest",
    ),
    "train_isolation_forest": (
        "src.training.train_isolation_forest",
        "train_isolation_forest",
    ),
    "run_training_pipeline": (
        "src.training.train",
        "run_training_pipeline",
    ),
}


def save_model(model: Any, filepath: str | Path) -> Path:
    """Persist a trained model to disk with joblib."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(filepath: str | Path) -> Any:
    """Load a persisted model from disk with joblib."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at: {path}")
    return joblib.load(path)


def run_single_model_cli(
    trainer: Callable[..., Any],
    model_path: str | Path,
    model_label: str,
) -> Path:
    """Load data, persist feature artifacts, fit one model, and save it to disk."""
    X_train, _, y_train, _, scaler, feature_columns = load_and_prepare_data()
    save_feature_artifacts(scaler, feature_columns)
    model = trainer(X_train, y_train)
    saved_path = save_model(model, model_path)
    print(f"Saved {model_label} model to: {saved_path}")
    return saved_path


def __getattr__(name: str) -> Any:
    """Lazily expose trainers so `python -m src.training.*` runs without runpy warnings."""
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        return getattr(import_module(module_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
