"""Standalone evaluation report generator for WarrantyGuard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from src.config import MODELS_DIR


def load_metadata(models_dir: Path = MODELS_DIR) -> Dict[str, Any]:
    """Load saved training and evaluation metadata."""
    meta_path = Path(models_dir) / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found at {meta_path}. Run `python -m src.train` first."
        )
    return json.loads(meta_path.read_text(encoding="utf-8"))


def format_evaluation_summary(metadata: Dict[str, Any]) -> str:
    """Render a human-readable cost & PR-AUC comparison summary."""
    ds = metadata["dataset_summary"]
    test_eval = metadata["test_evaluation"]
    comp = test_eval["policy_comparison"]
    default_050 = comp["default_050"]
    optimal = comp["optimal_cutoff"]
    ranking = test_eval["ranking"]

    lines = [
        "=== WarrantyGuard Evaluation Summary ===",
        f"Dataset Rows: {ds['n_rows']:,} | Failures: {ds['n_failures']:,} ({ds['failure_rate'] * 100:.2f}%)",
        f"Selected Model: {metadata['selected_model']} (best_iter={metadata['best_iteration']})",
        f"Test PR-AUC: {ranking['pr_auc']:.4f} | Test ROC-AUC: {ranking['roc_auc']:.4f}",
        f"Cost Model: Inspection=${metadata['cost_config']['inspection_cost']:.0f} vs Failure=${metadata['cost_config']['failure_replacement_cost']:.0f}",
        f"Theoretical Bayes Threshold: {metadata['cost_config']['theoretical_bayes_threshold']:.4f}",
        f"Validation-Tuned Threshold: {metadata['optimal_threshold']:.4f}",
        "",
        "--- Held-Out Test Set Business Impact ---",
        f"Reactive Baseline Cost (no model): ${comp['reactive_baseline_cost']:,.0f}",
        (
            f"Default 0.50 Cutoff -> Cost: ${default_050['total_cost']:,.0f} | "
            f"TP={default_050['tp']}, FP={default_050['fp']}, FN={default_050['fn']} | "
            f"Recall={default_050['recall']:.3f}, Precision={default_050['precision']:.3f}"
        ),
        (
            f"Optimal {optimal['threshold']:.4f} Cutoff -> Cost: ${optimal['total_cost']:,.0f} | "
            f"TP={optimal['tp']}, FP={optimal['fp']}, FN={optimal['fn']} | "
            f"Recall={optimal['recall']:.3f}, Precision={optimal['precision']:.3f}"
        ),
        (
            f"Loss Reduction vs Default 0.50: ${comp['savings_vs_default_050']:,.0f} "
            f"({comp['savings_pct_vs_default_050']:.2f}%)"
        ),
        (
            f"Loss Reduction vs Reactive Baseline: ${comp['savings_vs_reactive']:,.0f} "
            f"({comp['savings_pct_vs_reactive']:.2f}%)"
        ),
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_evaluation_summary(load_metadata()))
