"""Unit tests for Task 1 data loading, cleaning, and EDA utilities."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load_data import (
    EXPECTED_COLUMNS,
    load_transaction_data,
    save_transaction_data,
)
from src.data.preprocessing import (
    handle_missing_values,
    inspect_data_quality,
    preprocess_transactions,
    remove_duplicates,
    summarize_eda,
)


def _make_sample_transactions() -> pd.DataFrame:
    """Create a small valid transaction DataFrame with all expected columns."""
    rng = np.random.default_rng(42)
    rows = 6
    data: dict[str, list[float] | np.ndarray] = {
        "Time": [0.0, 10.0, 20.0, 30.0, 40.0, 50.0],
    }
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(0, 1, size=rows)
    data["Amount"] = [10.0, 25.5, 100.0, 5.0, 250.0, 12.0]
    data["Class"] = [0, 0, 1, 0, 1, 0]
    return pd.DataFrame(data, columns=EXPECTED_COLUMNS)


class TestDataProcessing(unittest.TestCase):
    def test_load_and_save_transaction_data(self) -> None:
        df = _make_sample_transactions()
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sample.csv"
            save_transaction_data(df, csv_path)
            loaded = load_transaction_data(csv_path)
            self.assertEqual(loaded.shape, df.shape)
            self.assertEqual(list(loaded.columns), EXPECTED_COLUMNS)

    def test_load_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_transaction_data("non_existent_transactions.csv")

    def test_load_missing_required_columns_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = Path(tmpdir) / "bad.csv"
            pd.DataFrame({"Time": [1.0], "Amount": [2.0]}).to_csv(bad_path, index=False)
            with self.assertRaises(ValueError):
                load_transaction_data(bad_path, validate_schema=True)

    def test_handle_missing_values_median_and_target_drop(self) -> None:
        df = _make_sample_transactions()
        df.loc[0, "Amount"] = np.nan
        df.loc[1, "V1"] = np.inf
        df.loc[5, "Class"] = np.nan  # Missing label row must be dropped.

        cleaned = handle_missing_values(df, strategy="median")
        self.assertEqual(len(cleaned), 5)
        self.assertEqual(int(cleaned.isna().sum().sum()), 0)
        self.assertTrue(np.isfinite(cleaned["V1"]).all())

    def test_handle_missing_values_drop_strategy(self) -> None:
        df = _make_sample_transactions()
        df.loc[0, "Amount"] = np.nan
        cleaned = handle_missing_values(df, strategy="drop")
        self.assertEqual(len(cleaned), 5)
        self.assertEqual(int(cleaned.isna().sum().sum()), 0)

    def test_handle_missing_values_invalid_strategy(self) -> None:
        df = _make_sample_transactions()
        with self.assertRaises(ValueError):
            handle_missing_values(df, strategy="invalid")

    def test_remove_duplicates(self) -> None:
        df = _make_sample_transactions()
        dup_df = pd.concat([df, df.iloc[[0, 2]]], ignore_index=True)
        self.assertEqual(len(dup_df), 8)

        deduped = remove_duplicates(dup_df)
        self.assertEqual(len(deduped), 6)
        self.assertEqual(int(deduped.duplicated().sum()), 0)

    def test_preprocess_transactions_end_to_end(self) -> None:
        df = _make_sample_transactions()
        df.loc[1, "Amount"] = np.nan
        df_with_dups = pd.concat([df, df.iloc[[0]]], ignore_index=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            raw_path = Path(tmpdir) / "raw.csv"
            out_path = Path(tmpdir) / "processed.csv"
            save_transaction_data(df_with_dups, raw_path)

            cleaned_df, report = preprocess_transactions(
                raw_path=raw_path,
                output_path=out_path,
                missing_strategy="median",
                save_output=True,
            )

            self.assertTrue(out_path.exists())
            self.assertEqual(report["raw_quality"]["rows"], 7)
            self.assertEqual(report["raw_quality"]["total_missing"], 1)
            self.assertEqual(report["duplicates_removed"], 1)
            self.assertEqual(len(cleaned_df), 6)
            self.assertEqual(report["cleaned_quality"]["total_missing"], 0)
            self.assertEqual(report["cleaned_quality"]["duplicate_rows"], 0)

    def test_inspect_and_summarize_eda(self) -> None:
        df = _make_sample_transactions()
        quality = inspect_data_quality(df)
        summary = summarize_eda(df)
        self.assertEqual(quality["rows"], 6)
        self.assertEqual(summary["class_counts"], {0: 4, 1: 2})
        self.assertIn("top_target_correlations", summary)


if __name__ == "__main__":
    unittest.main()
