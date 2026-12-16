"""Dataset loading, validation, and stratified splitting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple
from urllib.request import urlretrieve

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    LEAKAGE_COLS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    RAW_TO_CANONICAL,
    TARGET_COL,
    UCI_DATASET_URL,
)


def download_dataset(
    dest_path: Path = RAW_DATA_PATH,
    url: str = UCI_DATASET_URL,
    overwrite: bool = False,
) -> Path:
    """Download the AI4I 2020 dataset from UCI if not already present."""
    dest_path = Path(dest_path)
    if dest_path.exists() and not overwrite:
        return dest_path
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(url, dest_path)
    return dest_path


def load_raw_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load and validate the raw AI4I 2020 predictive maintenance CSV."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run download_dataset() or place ai4i2020.csv there."
        )
    df = pd.read_csv(path)
    required_cols = set(RAW_TO_CANONICAL.keys()) | {TARGET_COL}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return df


def summarize_dataset(df: pd.DataFrame) -> dict:
    """Return key dataset health and class imbalance summary statistics."""
    n_rows = len(df)
    n_failures = int(df[TARGET_COL].sum())
    failure_rate = float(n_failures / n_rows) if n_rows else 0.0
    failure_modes = {
        col: int(df[col].sum()) for col in LEAKAGE_COLS if col in df.columns
    }
    return {
        "n_rows": n_rows,
        "n_failures": n_failures,
        "n_healthy": int(n_rows - n_failures),
        "failure_rate": failure_rate,
        "majority_rate": 1.0 - failure_rate,
        "imbalance_ratio": (
            float((n_rows - n_failures) / n_failures) if n_failures > 0 else float("inf")
        ),
        "failure_modes": failure_modes,
    }


def make_stratified_splits(
    df: pd.DataFrame,
    test_size: float = 0.20,
    val_size: float = 0.20,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data into stratified train / validation / test DataFrames.

    Validation set is kept strictly separate from model fitting so that
    cost-sensitive threshold moving does not leak test set labels.
    """
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[TARGET_COL],
        random_state=random_state,
    )
    relative_val_size = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val_size,
        stratify=train_val_df[TARGET_COL],
        random_state=random_state,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )
