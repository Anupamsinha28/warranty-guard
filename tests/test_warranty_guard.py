"""Unit and integration tests for WarrantyGuard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import LEAKAGE_COLS, MODEL_FEATURES
from src.cost_engine import (
    CostConfig,
    compare_threshold_policies,
    evaluate_at_threshold,
    find_optimal_threshold,
)
from src.features import build_feature_matrix, payload_to_dataframe


def test_leakage_columns_stripped_and_physics_features_computed() -> None:
    raw_df = pd.DataFrame(
        [
            {
                "UDI": 1,
                "Product ID": "M14860",
                "Type": "M",
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 310.0,
                "Rotational speed [rpm]": 1500,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 50,
                "Machine failure": 0,
                "TWF": 0,
                "HDF": 0,
                "PWF": 0,
                "OSF": 0,
                "RNF": 0,
            }
        ]
    )
    X = build_feature_matrix(raw_df)
    assert list(X.columns) == list(MODEL_FEATURES)
    for leak_col in LEAKAGE_COLS:
        assert leak_col not in X.columns
    assert np.isclose(X["temp_diff_k"].iloc[0], 10.0)
    expected_power = 40.0 * (1500.0 * 2.0 * np.pi / 60.0)
    assert np.isclose(X["power_w"].iloc[0], expected_power)
    assert np.isclose(X["wear_torque_product"].iloc[0], 2000.0)


def test_payload_to_dataframe_validates_device_type() -> None:
    valid = payload_to_dataframe(
        {
            "device_type": "l",
            "air_temperature_k": 298.5,
            "process_temperature_k": 308.5,
            "rotational_speed_rpm": 1450,
            "torque_nm": 45.0,
            "tool_wear_min": 20,
        }
    )
    assert valid["device_type"].iloc[0] == "L"

    with pytest.raises(ValueError):
        payload_to_dataframe(
            {
                "device_type": "X",
                "air_temperature_k": 298.5,
                "process_temperature_k": 308.5,
                "rotational_speed_rpm": 1450,
                "torque_nm": 45.0,
                "tool_wear_min": 20,
            }
        )


def test_cost_engine_bayes_threshold_and_savings() -> None:
    cfg = CostConfig(
        inspection_cost=100.0,
        failure_replacement_cost=1500.0,
        preventive_tp_cost=100.0,
    )
    assert np.isclose(cfg.theoretical_bayes_threshold, 100.0 / 1500.0)

    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_prob = np.array([0.02, 0.04, 0.12, 0.03, 0.25, 0.70])

    eval_050 = evaluate_at_threshold(y_true, y_prob, 0.50, cfg)
    # 1 TP ($100), 1 FN ($1500), 0 FP -> $1600
    assert eval_050.total_cost == 1600.0

    best, _ = find_optimal_threshold(y_true, y_prob, cfg)
    # At threshold ~0.20: 2 TP ($200), 0 FN, 0 FP -> $200
    assert best.total_cost <= 300.0

    comp = compare_threshold_policies(y_true, y_prob, best.threshold, cfg)
    assert comp["savings_vs_default_050"] > 0.0


def test_inference_predictor_single_and_batch() -> None:
    from src.config import MODELS_DIR
    from src.inference import WarrantyRiskPredictor

    if not (MODELS_DIR / "warranty_catboost.cbm").exists():
        pytest.skip("Model artifact not generated yet.")

    predictor = WarrantyRiskPredictor.from_artifacts(MODELS_DIR)
    nominal_res = predictor.predict_single(
        {
            "device_type": "M",
            "air_temperature_k": 298.5,
            "process_temperature_k": 309.0,
            "rotational_speed_rpm": 1520,
            "torque_nm": 40.0,
            "tool_wear_min": 65,
        }
    )
    high_risk_res = predictor.predict_single(
        {
            "device_type": "L",
            "air_temperature_k": 299.0,
            "process_temperature_k": 309.2,
            "rotational_speed_rpm": 1360,
            "torque_nm": 61.0,
            "tool_wear_min": 215,
        }
    )
    assert 0.0 <= nominal_res.failure_probability <= 1.0
    assert high_risk_res.failure_probability > nominal_res.failure_probability
    assert high_risk_res.predicted_failure is True
    assert high_risk_res.recommended_action == "DISPATCH_INSPECTION"

    batch_df = pd.DataFrame(
        [
            {
                "Type": "M",
                "Air temperature [K]": 298.5,
                "Process temperature [K]": 309.0,
                "Rotational speed [rpm]": 1520,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 65,
            },
            {
                "Type": "L",
                "Air temperature [K]": 299.0,
                "Process temperature [K]": 309.2,
                "Rotational speed [rpm]": 1360,
                "Torque [Nm]": 61.0,
                "Tool wear [min]": 215,
            },
        ]
    )
    scored = predictor.predict_batch(batch_df)
    assert len(scored) == 2
    assert "failure_probability" in scored.columns
    assert "recommended_action" in scored.columns

