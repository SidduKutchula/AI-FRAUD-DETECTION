"""Utilities for loading and saving transaction datasets."""

from pathlib import Path
from typing import Iterable

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
DEFAULT_PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "processed_transactions.csv"
)

TARGET_COLUMN = "Class"
PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
EXPECTED_COLUMNS = ["Time", *PCA_COLUMNS, "Amount", TARGET_COLUMN]


def validate_transaction_columns(
    df: pd.DataFrame,
    expected_columns: Iterable[str] = EXPECTED_COLUMNS,
) -> None:
    """Validate that a transaction DataFrame is non-empty and has required columns."""
    if df.empty:
        raise ValueError("Loaded transaction dataset is empty.")

    missing_cols = [col for col in expected_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Transaction dataset is missing required columns: {missing_cols}"
        )


def load_transaction_data(
    filepath: str | Path = DEFAULT_RAW_DATA_PATH,
    validate_schema: bool = True,
) -> pd.DataFrame:
    """Load a transaction dataset from CSV.

    Args:
        filepath: Path to the CSV file.
        validate_schema: If True, verify the dataset is non-empty and contains
            the expected transaction columns.

    Returns:
        Loaded transactions DataFrame.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Transaction dataset not found at: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Transaction dataset file is empty: {path}")

    df = pd.read_csv(path)
    if validate_schema:
        validate_transaction_columns(df)
    return df


def save_transaction_data(
    df: pd.DataFrame,
    filepath: str | Path = DEFAULT_PROCESSED_DATA_PATH,
) -> Path:
    """Save a transaction DataFrame to CSV, creating parent directories if needed."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
