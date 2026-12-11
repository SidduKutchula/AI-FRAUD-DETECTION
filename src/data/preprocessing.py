"""Data cleaning, quality inspection, and EDA helpers for transaction data."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.load_data import (
    DEFAULT_PROCESSED_DATA_PATH,
    DEFAULT_RAW_DATA_PATH,
    TARGET_COLUMN,
    load_transaction_data,
    save_transaction_data,
)

VALID_MISSING_STRATEGIES = {"drop", "median", "mean", "zero"}


def inspect_data_quality(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    check_duplicates: bool = True,
) -> dict[str, Any]:
    """Inspect dataset shape, missing values, duplicates, and class balance."""
    missing_per_column = {
        col: int(count) for col, count in df.isna().sum().items() if count > 0
    }
    duplicate_rows = 0
    duplicate_by_class: dict[Any, int] = {}
    duplicate_mask: pd.Series | None = None
    if check_duplicates:
        duplicate_mask = df.duplicated(keep="first")
        duplicate_rows = int(duplicate_mask.sum())

    class_distribution: dict[Any, int] = {}
    if target_col in df.columns:
        class_distribution = {
            int(k) if pd.notna(k) else "NaN": int(v)
            for k, v in df[target_col].value_counts(dropna=False).items()
        }
        if duplicate_mask is not None and duplicate_rows > 0:
            duplicate_by_class = {
                int(k) if pd.notna(k) else "NaN": int(v)
                for k, v in df.loc[duplicate_mask, target_col]
                .value_counts(dropna=False)
                .items()
            }

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "total_missing": int(df.isna().sum().sum()),
        "missing_per_column": missing_per_column,
        "duplicate_rows": duplicate_rows,
        "duplicate_by_class": duplicate_by_class,
        "class_distribution": class_distribution,
    }


def handle_missing_values(
    df: pd.DataFrame,
    strategy: str = "median",
    target_col: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Handle missing and infinite values in transaction data.

    Rows missing the target label are always dropped because labels cannot be
    reliably imputed. Numeric feature columns are handled according to `strategy`.

    Args:
        df: Input transactions DataFrame.
        strategy: One of {"drop", "median", "mean", "zero"}.
        target_col: Name of the target label column.

    Returns:
        DataFrame with missing values resolved.
    """
    if strategy not in VALID_MISSING_STRATEGIES:
        raise ValueError(
            f"Unsupported missing-value strategy '{strategy}'. "
            f"Expected one of {sorted(VALID_MISSING_STRATEGIES)}."
        )

    has_na = bool(df.isna().to_numpy().any())
    numeric_df = df.select_dtypes(include=[np.number])
    has_inf = bool(
        not numeric_df.empty and np.isinf(numeric_df.to_numpy(copy=False)).any()
    )

    cleaned = df.copy()
    if not has_na and not has_inf:
        return cleaned

    if has_inf:
        cleaned.replace([np.inf, -np.inf], np.nan, inplace=True)

    if target_col in cleaned.columns:
        cleaned = cleaned.dropna(subset=[target_col])

    if strategy == "drop":
        cleaned = cleaned.dropna()
        return cleaned.reset_index(drop=True)

    feature_cols = [col for col in cleaned.columns if col != target_col]
    numeric_cols = cleaned[feature_cols].select_dtypes(include=[np.number]).columns
    non_numeric_cols = [col for col in feature_cols if col not in numeric_cols]

    if strategy == "median":
        fill_values = cleaned[numeric_cols].median()
    elif strategy == "mean":
        fill_values = cleaned[numeric_cols].mean()
    else:
        fill_values = 0.0

    cleaned[numeric_cols] = cleaned[numeric_cols].fillna(fill_values)

    for col in non_numeric_cols:
        if cleaned[col].isna().any():
            mode = cleaned[col].mode(dropna=True)
            if not mode.empty:
                cleaned[col] = cleaned[col].fillna(mode.iloc[0])

    # Drop any rows still containing NaN (e.g. an all-NaN column under mean/median).
    cleaned = cleaned.dropna()
    return cleaned.reset_index(drop=True)


def remove_duplicates(
    df: pd.DataFrame,
    subset: list[str] | None = None,
    keep: str = "first",
) -> pd.DataFrame:
    """Remove duplicate transaction records and reset the index."""
    return df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)


def summarize_eda(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    top_n_corr: int = 10,
    duplicate_rows: int | None = None,
) -> dict[str, Any]:
    """Compute core Exploratory Data Analysis statistics for the dataset."""
    summary: dict[str, Any] = {
        "shape": (int(df.shape[0]), int(df.shape[1])),
        "total_missing": int(df.isna().sum().sum()),
        "duplicate_rows": (
            int(duplicate_rows)
            if duplicate_rows is not None
            else int(df.duplicated().sum())
        ),
    }

    if "Amount" in df.columns:
        summary["amount_stats"] = {
            k: round(float(v), 4) for k, v in df["Amount"].describe().to_dict().items()
        }

    if "Time" in df.columns:
        summary["time_stats"] = {
            k: round(float(v), 4) for k, v in df["Time"].describe().to_dict().items()
        }

    if target_col in df.columns:
        counts = df[target_col].value_counts().to_dict()
        total = len(df)
        summary["class_counts"] = {int(k): int(v) for k, v in counts.items()}
        summary["class_percentages"] = {
            int(k): round((int(v) / total) * 100.0, 4) for k, v in counts.items()
        }

        if "Amount" in df.columns:
            by_class = df.groupby(target_col)["Amount"].agg(
                ["count", "mean", "median", "std", "min", "max"]
            )
            summary["amount_by_class"] = {
                int(cls): {stat: round(float(val), 4) for stat, val in row.items()}
                for cls, row in by_class.to_dict(orient="index").items()
            }

        numeric_df = df.select_dtypes(include=[np.number])
        if target_col in numeric_df.columns:
            corr = numeric_df.corr(numeric_only=True)[target_col].drop(
                labels=[target_col], errors="ignore"
            )
            top_corr = corr.reindex(
                corr.abs().sort_values(ascending=False).head(top_n_corr).index
            )
            summary["top_target_correlations"] = {
                col: round(float(val), 4) for col, val in top_corr.items()
            }

    return summary


def preprocess_transactions(
    raw_path: str | Path = DEFAULT_RAW_DATA_PATH,
    output_path: str | Path = DEFAULT_PROCESSED_DATA_PATH,
    missing_strategy: str = "median",
    save_output: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Task 1 data processing: load, clean missing values, deduplicate, and save.

    Returns:
        Tuple of (cleaned_df, processing_report).
    """
    raw_df = load_transaction_data(raw_path, validate_schema=True)
    raw_quality = inspect_data_quality(raw_df)

    no_missing_df = handle_missing_values(raw_df, strategy=missing_strategy)
    missing_removed_rows = len(raw_df) - len(no_missing_df)

    cleaned_df = remove_duplicates(no_missing_df)
    duplicates_removed = len(no_missing_df) - len(cleaned_df)
    cleaned_quality = inspect_data_quality(cleaned_df, check_duplicates=False)

    saved_path: str | None = None
    if save_output:
        saved_path = str(save_transaction_data(cleaned_df, output_path))

    report: dict[str, Any] = {
        "raw_quality": raw_quality,
        "missing_strategy": missing_strategy,
        "rows_dropped_for_missing": int(missing_removed_rows),
        "duplicates_removed": int(duplicates_removed),
        "cleaned_quality": cleaned_quality,
        "eda_summary": summarize_eda(cleaned_df, duplicate_rows=0),
        "output_path": saved_path,
    }
    return cleaned_df, report


if __name__ == "__main__":
    _, processing_report = preprocess_transactions()
    raw_q = processing_report["raw_quality"]
    clean_q = processing_report["cleaned_quality"]
    print(f"Raw rows: {raw_q['rows']}, missing: {raw_q['total_missing']}, duplicates: {raw_q['duplicate_rows']}")
    print(f"Cleaned rows: {clean_q['rows']}, missing: {clean_q['total_missing']}, duplicates: {clean_q['duplicate_rows']}")
    print(f"Class distribution (cleaned): {clean_q['class_distribution']}")
    print(f"Saved processed dataset to: {processing_report['output_path']}")
