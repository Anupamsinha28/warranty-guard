"""Central configuration constants and paths for WarrantyGuard."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "ai4i2020.csv"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
)

TARGET_COL = "Machine failure"
ID_COLS = ("UDI", "Product ID")
LEAKAGE_COLS = ("TWF", "HDF", "PWF", "OSF", "RNF")

RAW_TO_CANONICAL = {
    "Type": "device_type",
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}

CANONICAL_NUMERIC_FEATURES = (
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
)

ENGINEERED_FEATURES = (
    "temp_diff_k",
    "temp_ratio",
    "power_w",
    "wear_torque_product",
)

CAT_FEATURES = ("device_type",)
MODEL_FEATURES = CAT_FEATURES + CANONICAL_NUMERIC_FEATURES + ENGINEERED_FEATURES

VALID_DEVICE_TYPES = ("L", "M", "H")

DEFAULT_INSPECTION_COST = 100.0
DEFAULT_FAILURE_COST = 1500.0
RANDOM_STATE = 42
