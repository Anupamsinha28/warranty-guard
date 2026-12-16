"""End-to-end training pipeline for WarrantyGuard CatBoost predictive maintenance."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CANONICAL_NUMERIC_FEATURES,
    CAT_FEATURES,
    DEFAULT_FAILURE_COST,
    DEFAULT_INSPECTION_COST,
    MODEL_FEATURES,
    MODELS_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
)
from src.cost_engine import (
    CostConfig,
    compare_threshold_policies,
    compute_ranking_metrics,
    find_optimal_threshold,
)
from src.data_loader import (
    download_dataset,
    load_raw_dataset,
    make_stratified_splits,
    summarize_dataset,
)
from src.features import prepare_training_xy, standardize_telemetry_columns


def train_logistic_baseline(
    X_train: pd.DataFrame, y_train: pd.Series
) -> Pipeline:
    """Train a simple linear baseline to benchmark non-linear CatBoost gains."""
    numeric_cols = [c for c in MODEL_FEATURES if c not in CAT_FEATURES]
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(CAT_FEATURES)),
            ("num", StandardScaler(), numeric_cols),
        ]
    )
    clf = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    pipeline = Pipeline([("prep", preprocessor), ("clf", clf)])
    pipeline.fit(X_train, y_train)
    return pipeline


def train_catboost_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    auto_class_weights: str | None = None,
) -> CatBoostClassifier:
    """Train a CatBoost binary classifier optimized for PR-AUC with early stopping."""
    train_pool = Pool(X_train, y_train, cat_features=list(CAT_FEATURES))
    val_pool = Pool(X_val, y_val, cat_features=list(CAT_FEATURES))

    params: Dict[str, Any] = {
        "iterations": 1200,
        "learning_rate": 0.04,
        "depth": 6,
        "l2_leaf_reg": 5.0,
        "loss_function": "Logloss",
        "eval_metric": "PRAUC",
        "random_seed": RANDOM_STATE,
        "verbose": False,
        "use_best_model": True,
        "early_stopping_rounds": 100,
        "allow_writing_files": False,
    }
    if auto_class_weights is not None:
        params["auto_class_weights"] = auto_class_weights

    model = CatBoostClassifier(**params)
    model.fit(train_pool, eval_set=val_pool)
    return model


def _build_pr_curve_points(
    y_true: np.ndarray, y_prob: np.ndarray, max_points: int = 120
) -> Dict[str, list[float]]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(precision) > max_points:
        idx = np.linspace(0, len(precision) - 1, max_points, dtype=int)
        precision = precision[idx]
        recall = recall[idx]
    return {
        "precision": [float(x) for x in precision],
        "recall": [float(x) for x in recall],
        "n_thresholds": int(len(thresholds)),
    }


def run_training_pipeline(
    data_path: Path = RAW_DATA_PATH,
    models_dir: Path = MODELS_DIR,
    inspection_cost: float = DEFAULT_INSPECTION_COST,
    failure_cost: float = DEFAULT_FAILURE_COST,
) -> Dict[str, Any]:
    """Execute full data prep, model training, threshold tuning, and artifact export."""
    download_dataset(dest_path=data_path)
    raw_df = load_raw_dataset(path=data_path)
    dataset_summary = summarize_dataset(raw_df)

    train_df, val_df, test_df = make_stratified_splits(raw_df)
    X_train, y_train = prepare_training_xy(train_df)
    X_val, y_val = prepare_training_xy(val_df)
    X_test, y_test = prepare_training_xy(test_df)

    cost_cfg = CostConfig(
        inspection_cost=inspection_cost,
        failure_replacement_cost=failure_cost,
        preventive_tp_cost=inspection_cost,
    )

    # 1. Benchmark models (including raw-sensor CatBoost ablation)
    raw_cols = list(CAT_FEATURES) + list(CANONICAL_NUMERIC_FEATURES)
    X_train_raw = standardize_telemetry_columns(train_df)[raw_cols]
    X_val_raw = standardize_telemetry_columns(val_df)[raw_cols]
    X_test_raw = standardize_telemetry_columns(test_df)[raw_cols]

    logreg = train_logistic_baseline(X_train, y_train)
    cb_raw = train_catboost_model(
        X_train_raw, y_train, X_val_raw, y_val, auto_class_weights=None
    )
    cb_unweighted = train_catboost_model(
        X_train, y_train, X_val, y_val, auto_class_weights=None
    )
    cb_balanced = train_catboost_model(
        X_train, y_train, X_val, y_val, auto_class_weights="Balanced"
    )

    candidates: Dict[str, Tuple[Any, np.ndarray, np.ndarray]] = {
        "logistic_balanced": (
            logreg,
            logreg.predict_proba(X_val)[:, 1],
            logreg.predict_proba(X_test)[:, 1],
        ),
        "catboost_raw_sensors": (
            cb_raw,
            cb_raw.predict_proba(X_val_raw)[:, 1],
            cb_raw.predict_proba(X_test_raw)[:, 1],
        ),
        "catboost_physics_unweighted": (
            cb_unweighted,
            cb_unweighted.predict_proba(X_val)[:, 1],
            cb_unweighted.predict_proba(X_test)[:, 1],
        ),
        "catboost_physics_balanced": (
            cb_balanced,
            cb_balanced.predict_proba(X_val)[:, 1],
            cb_balanced.predict_proba(X_test)[:, 1],
        ),
    }

    benchmark_results: Dict[str, Any] = {}
    for name, (_, val_prob, test_prob) in candidates.items():
        val_best, _ = find_optimal_threshold(y_val, val_prob, cost_cfg)
        val_ranking = compute_ranking_metrics(y_val, val_prob)
        test_ranking = compute_ranking_metrics(y_test, test_prob)
        test_comparison = compare_threshold_policies(
            y_test, test_prob, val_best.threshold, cost_cfg
        )
        benchmark_results[name] = {
            "val_ranking": val_ranking,
            "val_optimal_threshold": val_best.threshold,
            "val_optimal_cost": val_best.total_cost,
            "test_ranking": test_ranking,
            "test_cost_comparison": test_comparison,
        }

    # Select best full-feature CatBoost variant by lowest validation cost (tie-break by validation PR-AUC)
    cb_names = ["catboost_physics_unweighted", "catboost_physics_balanced"]
    best_name = min(
        cb_names,
        key=lambda n: (
            benchmark_results[n]["val_optimal_cost"],
            -benchmark_results[n]["val_ranking"]["pr_auc"],
        ),
    )
    best_model, best_val_prob, best_test_prob = candidates[best_name]
    val_best_eval, val_sweep = find_optimal_threshold(y_val, best_val_prob, cost_cfg)
    _, test_sweep = find_optimal_threshold(y_test, best_test_prob, cost_cfg)

    optimal_threshold = float(val_best_eval.threshold)
    test_policy_comparison = compare_threshold_policies(
        y_test, best_test_prob, optimal_threshold, cost_cfg
    )

    # Feature importances from winning CatBoost model
    importances = best_model.get_feature_importance(
        Pool(X_val, y_val, cat_features=list(CAT_FEATURES))
    )
    feature_importance = sorted(
        [
            {"feature": feat, "importance": float(imp)}
            for feat, imp in zip(MODEL_FEATURES, importances)
        ],
        key=lambda row: row["importance"],
        reverse=True,
    )

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "warranty_catboost.cbm"
    best_model.save_model(str(model_path))

    metadata: Dict[str, Any] = {
        "project": "WarrantyGuard",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_model": best_name,
        "model_file": model_path.name,
        "best_iteration": int(best_model.get_best_iteration() or 0),
        "features": list(MODEL_FEATURES),
        "cat_features": list(CAT_FEATURES),
        "cost_config": {
            "inspection_cost": cost_cfg.inspection_cost,
            "failure_replacement_cost": cost_cfg.failure_replacement_cost,
            "preventive_tp_cost": cost_cfg.preventive_tp_cost,
            "theoretical_bayes_threshold": cost_cfg.theoretical_bayes_threshold,
        },
        "optimal_threshold": optimal_threshold,
        "dataset_summary": dataset_summary,
        "split_sizes": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "benchmarks": benchmark_results,
        "test_evaluation": {
            "ranking": compute_ranking_metrics(y_test, best_test_prob),
            "policy_comparison": test_policy_comparison,
            "pr_curve": _build_pr_curve_points(y_test.to_numpy(), best_test_prob),
            "threshold_sweep": [ev.to_dict() for ev in test_sweep],
        },
        "validation_threshold_sweep": [ev.to_dict() for ev in val_sweep],
        "feature_importance": feature_importance,
    }

    metadata_path = models_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train WarrantyGuard CatBoost model and optimize cost threshold."
    )
    parser.add_argument(
        "--inspection-cost",
        type=float,
        default=DEFAULT_INSPECTION_COST,
        help="Preventive inspection cost in USD (default: 100.0)",
    )
    parser.add_argument(
        "--failure-cost",
        type=float,
        default=DEFAULT_FAILURE_COST,
        help="Catastrophic failure replacement cost in USD (default: 1500.0)",
    )
    args = parser.parse_args()

    metadata = run_training_pipeline(
        inspection_cost=args.inspection_cost,
        failure_cost=args.failure_cost,
    )
    test_comp = metadata["test_evaluation"]["policy_comparison"]
    ranking = metadata["test_evaluation"]["ranking"]
    print(f"Selected Model: {metadata['selected_model']}")
    print(
        f"Test PR-AUC: {ranking['pr_auc']:.4f} | Test ROC-AUC: {ranking['roc_auc']:.4f}"
    )
    print(f"Validation Optimal Threshold: {metadata['optimal_threshold']:.4f}")
    print(
        f"Test Cost @ 0.50: ${test_comp['default_050']['total_cost']:,.0f} "
        f"| Test Cost @ Optimal: ${test_comp['optimal_cutoff']['total_cost']:,.0f}"
    )
    print(
        f"Savings vs Default 0.50: ${test_comp['savings_vs_default_050']:,.0f} "
        f"({test_comp['savings_pct_vs_default_050']:.2f}%)"
    )
    print(
        f"Savings vs Reactive Baseline: ${test_comp['savings_vs_reactive']:,.0f} "
        f"({test_comp['savings_pct_vs_reactive']:.2f}%)"
    )


if __name__ == "__main__":
    main()
