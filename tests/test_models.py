"""Unit and integration tests for Task 2 feature prep, ML models, and evaluation."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load_data import EXPECTED_COLUMNS, save_transaction_data
from src.evaluation.evaluate import (
    compare_models,
    compute_confusion_matrix,
    compute_roc_curve,
    evaluate_and_save_reports,
    evaluate_model,
    predict_all,
    predict_labels_and_scores,
    save_confusion_matrix_plot,
)
from src.features.feature_engineering import (
    engineer_features,
    load_test_split,
    prepare_train_test_data,
    save_feature_artifacts,
)
from src.training.train import run_training_pipeline
from src.training.train_isolation_forest import train_isolation_forest
from src.training.train_logistic import train_logistic_regression
from src.training.train_random_forest import train_random_forest


def _make_synthetic_dataset(n_legit: int = 80, n_fraud: int = 20) -> pd.DataFrame:
    """Create a separable synthetic transaction dataset with all expected columns."""
    rng = np.random.default_rng(7)
    total = n_legit + n_fraud
    y = np.array([0] * n_legit + [1] * n_fraud, dtype=int)

    data: dict[str, np.ndarray] = {
        "Time": rng.uniform(0, 172800, size=total),
    }
    for i in range(1, 29):
        shift = -3.0 if i in (14, 17) else 0.0
        values = rng.normal(0.0, 1.0, size=total)
        values[y == 1] += shift
        data[f"V{i}"] = values

    amounts = rng.lognormal(mean=3.0, sigma=0.8, size=total)
    amounts[y == 1] *= 2.0
    data["Amount"] = amounts
    data["Class"] = y
    return pd.DataFrame(data, columns=EXPECTED_COLUMNS)


class TestMachineLearningModels(unittest.TestCase):
    def test_engineer_features_and_stratified_scaling(self) -> None:
        df = _make_synthetic_dataset()
        featured = engineer_features(df)
        self.assertIn("Hour", featured.columns)
        self.assertIn("LogAmount", featured.columns)

        X_train, X_test, y_train, y_test, scaler, cols = prepare_train_test_data(
            df, test_size=0.2, random_state=42
        )
        self.assertEqual(len(X_train), 80)
        self.assertEqual(len(X_test), 20)
        self.assertEqual(int(y_train.sum()), 16)
        self.assertEqual(int(y_test.sum()), 4)
        self.assertEqual(len(cols), len(scaler.mean_))
        self.assertTrue(np.allclose(X_train.mean().values, 0.0, atol=1e-7))

    def test_individual_trainers_and_evaluation(self) -> None:
        df = _make_synthetic_dataset()
        X_train, X_test, y_train, y_test, _, _ = prepare_train_test_data(df)

        lr = train_logistic_regression(X_train, y_train)
        rf = train_random_forest(X_train, y_train, n_estimators=20, n_jobs=1)
        iso = train_isolation_forest(
            X_train, y_train=y_train, n_estimators=50, max_samples=64, n_jobs=1
        )

        iso_preds, iso_scores = predict_labels_and_scores(iso, X_test)
        self.assertTrue(set(np.unique(iso_preds)).issubset({0, 1}))
        self.assertEqual(len(iso_scores), len(X_test))

        lr_metrics = evaluate_model("Logistic Regression", lr, X_test, y_test)
        self.assertGreaterEqual(lr_metrics["roc_auc"], 0.8)

        cm = compute_confusion_matrix(lr, X_test, y_test)
        self.assertEqual(cm.shape, (2, 2))
        self.assertEqual(int(cm.sum()), len(y_test))

        fpr, tpr, auc = compute_roc_curve(lr, X_test, y_test)
        self.assertEqual(len(fpr), len(tpr))
        self.assertAlmostEqual(auc, lr_metrics["roc_auc"], places=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "comparison.csv"
            png_path = Path(tmpdir) / "cm.png"
            models = {
                "Logistic Regression": lr,
                "Random Forest": rf,
                "Isolation Forest": iso,
            }
            preds = predict_all(models, X_test)
            self.assertEqual(set(preds.keys()), set(models.keys()))

            comp_df = compare_models(
                models, X_test, y_test, save_csv_path=csv_path, predictions=preds
            )
            save_confusion_matrix_plot(
                models, X_test, y_test, output_path=png_path, predictions=preds
            )

            self.assertEqual(len(comp_df), 3)
            self.assertTrue(csv_path.exists())
            self.assertTrue(png_path.exists())
            self.assertGreater(png_path.stat().st_size, 0)

    def test_load_test_split_reconstructs_scaled_test_set(self) -> None:
        df = _make_synthetic_dataset(n_legit=60, n_fraud=15)
        X_train, X_test, y_train, y_test, scaler, cols = prepare_train_test_data(
            df, test_size=0.2, random_state=42
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            csv_path = root / "processed.csv"
            scaler_path = root / "scaler.pkl"
            cols_path = root / "feature_columns.pkl"
            save_transaction_data(df, csv_path)
            save_feature_artifacts(scaler, cols, scaler_path=scaler_path, feature_columns_path=cols_path)

            loaded_X_test, loaded_y_test = load_test_split(
                data_path=csv_path,
                scaler_path=scaler_path,
                feature_columns_path=cols_path,
                test_size=0.2,
                random_state=42,
            )
            self.assertTrue(np.allclose(loaded_X_test.to_numpy(), X_test.to_numpy()))
            self.assertEqual(loaded_y_test.tolist(), y_test.tolist())

    def test_run_training_pipeline_end_to_end(self) -> None:
        df = _make_synthetic_dataset(n_legit=100, n_fraud=25)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            csv_path = root / "processed.csv"
            models_dir = root / "models"
            reports_dir = root / "reports"
            save_transaction_data(df, csv_path)

            models, comp_df = run_training_pipeline(
                data_path=csv_path,
                models_dir=models_dir,
                reports_dir=reports_dir,
                test_size=0.2,
                random_state=42,
            )

            self.assertEqual(set(models.keys()), {
                "Logistic Regression",
                "Random Forest",
                "Isolation Forest",
            })
            self.assertEqual(len(comp_df), 3)
            for fname in (
                "scaler.pkl",
                "feature_columns.pkl",
                "logistic_regression.pkl",
                "random_forest.pkl",
                "isolation_forest.pkl",
            ):
                self.assertTrue((models_dir / fname).exists(), f"Missing {fname}")
            self.assertTrue((reports_dir / "model_comparison.csv").exists())
            self.assertTrue((reports_dir / "confusion_matrix.png").exists())


if __name__ == "__main__":
    unittest.main()
