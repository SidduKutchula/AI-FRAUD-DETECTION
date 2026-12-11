"""Model evaluation and comparison utilities."""

from importlib import import_module
from typing import Any

__all__ = [
    "DEFAULT_COMPARISON_CSV_PATH",
    "DEFAULT_CONFUSION_MATRIX_PATH",
    "DEFAULT_REPORTS_DIR",
    "compare_models",
    "compute_confusion_matrix",
    "compute_roc_curve",
    "evaluate_and_save_reports",
    "evaluate_model",
    "evaluate_saved_models",
    "predict_all",
    "predict_labels_and_scores",
    "save_confusion_matrix_plot",
]

_EXPORTS = set(__all__)


def __getattr__(name: str) -> Any:
    """Lazily expose evaluation helpers so `python -m src.evaluation.evaluate` runs cleanly."""
    if name in _EXPORTS:
        return getattr(import_module("src.evaluation.evaluate"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
