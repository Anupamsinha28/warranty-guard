"""Domain feature engineering and leakage-safe preprocessing for telemetry data."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import numpy as np
import pandas as pd

from src.config import (
    CANONICAL_NUMERIC_FEATURES,
    ID_COLS,
    LEAKAGE_COLS,
    MODEL_FEATURES,
    RAW_TO_CANONICAL,
    TARGET_COL,
    VALID_DEVICE_TYPES,
)


def standardize_telemetry_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize either raw UCI column names or canonical snake_case names."""
    out = df.copy()
    rename_map = {
        raw: canonical
        for raw, canonical in RAW_TO_CANONICAL.items()
        if raw in out.columns and canonical not in out.columns
    }
    if rename_map:
        out = out.rename(columns=rename_map)

    if "type" in out.columns and "device_type" not in out.columns:
        out = out.rename(columns={"type": "device_type"})

    expected = ("device_type",) + CANONICAL_NUMERIC_FEATURES
    missing = [col for col in expected if col not in out.columns]
    if missing:
        raise ValueError(f"Missing required telemetry features: {missing}")
    return out


def engineer_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create physics-informed telemetry features without target leakage.

    Engineered signals correspond to physical failure mechanisms:
    - ``temp_diff_k`` & ``temp_ratio``: thermal dissipation gradient (heat failures)
    - ``power_w``: shaft mechanical power = torque * angular velocity (power failures)
    - ``wear_torque_product``: cumulative mechanical overstrain proxy (overstrain failures)
    """
    standardized = standardize_telemetry_columns(df)

    # Drop identifiers and failure sub-mode flags if present to enforce leakage safety.
    drop_cols = [
        col for col in (*ID_COLS, *LEAKAGE_COLS) if col in standardized.columns
    ]
    if drop_cols:
        standardized = standardized.drop(columns=drop_cols)

    standardized["device_type"] = standardized["device_type"].astype(str).str.upper()
    invalid_types = set(standardized["device_type"].unique()) - set(VALID_DEVICE_TYPES)
    if invalid_types:
        raise ValueError(
            f"Invalid device_type values {sorted(invalid_types)}; expected one of {VALID_DEVICE_TYPES}."
        )

    for col in CANONICAL_NUMERIC_FEATURES:
        standardized[col] = pd.to_numeric(standardized[col], errors="raise")

    angular_velocity_rad_s = (
        standardized["rotational_speed_rpm"] * (2.0 * np.pi) / 60.0
    )
    standardized["temp_diff_k"] = (
        standardized["process_temperature_k"] - standardized["air_temperature_k"]
    )
    standardized["temp_ratio"] = (
        standardized["process_temperature_k"] / standardized["air_temperature_k"]
    )
    standardized["power_w"] = standardized["torque_nm"] * angular_velocity_rad_s
    standardized["wear_torque_product"] = (
        standardized["tool_wear_min"] * standardized["torque_nm"]
    )
    return standardized


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return ordered feature matrix matching the trained CatBoost schema."""
    engineered = engineer_physics_features(df)
    return engineered[list(MODEL_FEATURES)].copy()


def prepare_training_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Extract leakage-free feature matrix X and binary target y."""
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in DataFrame.")
    X = build_feature_matrix(df)
    y = df[TARGET_COL].astype(int).copy()
    return X, y


def payload_to_dataframe(payload: Mapping[str, Any]) -> pd.DataFrame:
    """Convert a single telemetry JSON/dict payload into a 1-row DataFrame."""
    if not isinstance(payload, Mapping):
        raise TypeError("Telemetry payload must be a mapping/dictionary.")
    normalized: Dict[str, Any] = dict(payload)
    return build_feature_matrix(pd.DataFrame([normalized]))
