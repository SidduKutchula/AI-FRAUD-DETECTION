"""Data loading, cleaning, and exploratory summary utilities."""

from typing import Any

from src.data.load_data import (
    DEFAULT_PROCESSED_DATA_PATH,
    DEFAULT_RAW_DATA_PATH,
    EXPECTED_COLUMNS,
    PCA_COLUMNS,
    TARGET_COLUMN,
    load_transaction_data,
    save_transaction_data,
    validate_transaction_columns,
)

__all__ = [
    "DEFAULT_PROCESSED_DATA_PATH",
    "DEFAULT_RAW_DATA_PATH",
    "EXPECTED_COLUMNS",
    "PCA_COLUMNS",
    "TARGET_COLUMN",
    "handle_missing_values",
    "inspect_data_quality",
    "load_transaction_data",
    "preprocess_transactions",
    "remove_duplicates",
    "save_transaction_data",
    "summarize_eda",
    "validate_transaction_columns",
]

_PREPROCESSING_EXPORTS = {
    "handle_missing_values",
    "inspect_data_quality",
    "preprocess_transactions",
    "remove_duplicates",
    "summarize_eda",
}


def __getattr__(name: str) -> Any:
    """Lazily expose preprocessing helpers so `python -m src.data.preprocessing` runs cleanly."""
    if name in _PREPROCESSING_EXPORTS:
        from src.data import preprocessing

        return getattr(preprocessing, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
