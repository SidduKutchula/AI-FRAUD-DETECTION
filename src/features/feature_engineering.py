"""Feature engineering, stratified splitting, and scaling utilities."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data.load_data import (
    DEFAULT_PROCESSED_DATA_PATH,
    PROJECT_ROOT,
    TARGET_COLUMN,
    load_transaction_data,
)

DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_SCALER_PATH = DEFAULT_MODELS_DIR / "scaler.pkl"
DEFAULT_FEATURE_COLUMNS_PATH = DEFAULT_MODELS_DIR / "feature_columns.pkl"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic domain features from raw transaction columns.

    Adds:
    - `Hour`: hour of day derived from elapsed seconds (`(Time % 86400) / 3600.0`).
    - `LogAmount`: `log1p(Amount)` clipped at 0 to dampen heavy right skew.
    """
    featured = df.copy()
    if "Time" in featured.columns and "Hour" not in featured.columns:
        featured["Hour"] = (featured["Time"] % 86400.0) / 3600.0
    if "Amount" in featured.columns and "LogAmount" not in featured.columns:
        featured["LogAmount"] = np.log1p(featured["Amount"].clip(lower=0.0))
    return featured


def get_feature_columns(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> list[str]:
    """Return ordered feature column names excluding the target column."""
    return [col for col in df.columns if col != target_col]


def scale_features(
    X: pd.DataFrame,
    scaler: StandardScaler,
    feature_columns: list[str],
    fit: bool = False,
) -> pd.DataFrame:
    """Scale features with `scaler`, preserving DataFrame column names and index."""
    ordered = X[feature_columns]
    transformed = scaler.fit_transform(ordered) if fit else scaler.transform(ordered)
    return pd.DataFrame(transformed, columns=feature_columns, index=ordered.index)


def split_features_and_target(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    test_size: float = 0.2,
    random_state: int = 42,
    apply_feature_engineering: bool = True,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """Apply feature engineering and perform a stratified train/test split."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    working_df = engineer_features(df) if apply_feature_engineering else df
    cols = (
        feature_columns
        if feature_columns is not None
        else get_feature_columns(working_df, target_col=target_col)
    )

    X = working_df[cols]
    y = working_df[target_col].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test, cols


def prepare_train_test_data(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    test_size: float = 0.2,
    random_state: int = 42,
    apply_feature_engineering: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler, list[str]]:
    """Split data with stratification and fit StandardScaler on training features only."""
    X_train, X_test, y_train, y_test, feature_columns = split_features_and_target(
        df,
        target_col=target_col,
        test_size=test_size,
        random_state=random_state,
        apply_feature_engineering=apply_feature_engineering,
    )

    scaler = StandardScaler()
    X_train_scaled = scale_features(X_train, scaler, feature_columns, fit=True)
    X_test_scaled = scale_features(X_test, scaler, feature_columns, fit=False)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_columns


def save_feature_artifacts(
    scaler: StandardScaler,
    feature_columns: list[str],
    scaler_path: str | Path = DEFAULT_SCALER_PATH,
    feature_columns_path: str | Path = DEFAULT_FEATURE_COLUMNS_PATH,
) -> tuple[Path, Path]:
    """Persist fitted scaler and ordered feature column names."""
    s_path = Path(scaler_path)
    f_path = Path(feature_columns_path)
    s_path.parent.mkdir(parents=True, exist_ok=True)
    f_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, s_path)
    joblib.dump(feature_columns, f_path)
    return s_path, f_path


def load_and_prepare_data(
    data_path: str | Path = DEFAULT_PROCESSED_DATA_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
    apply_feature_engineering: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler, list[str]]:
    """Load processed transactions and return scaled train/test splits."""
    df = load_transaction_data(data_path, validate_schema=True)
    return prepare_train_test_data(
        df,
        test_size=test_size,
        random_state=random_state,
        apply_feature_engineering=apply_feature_engineering,
    )


def load_test_split(
    data_path: str | Path = DEFAULT_PROCESSED_DATA_PATH,
    scaler_path: str | Path = DEFAULT_SCALER_PATH,
    feature_columns_path: str | Path = DEFAULT_FEATURE_COLUMNS_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load saved scaler & feature list and recreate the held-out scaled test split."""
    df = load_transaction_data(data_path, validate_schema=True)
    scaler = joblib.load(scaler_path)
    feature_columns = joblib.load(feature_columns_path)

    _, X_test, _, y_test, _ = split_features_and_target(
        df,
        test_size=test_size,
        random_state=random_state,
        apply_feature_engineering=True,
        feature_columns=feature_columns,
    )
    X_test_scaled = scale_features(X_test, scaler, feature_columns, fit=False)
    return X_test_scaled, y_test
