"""Cost-sensitive evaluation and threshold-moving optimization for WarrantyGuard."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


@dataclass(frozen=True)
class CostConfig:
    """Asymmetric business cost parameters (in USD)."""

    inspection_cost: float = 100.0
    failure_replacement_cost: float = 1500.0
    preventive_tp_cost: float = 100.0

    @property
    def theoretical_bayes_threshold(self) -> float:
        """Return Bayes-optimal probability cutoff under calibrated probabilities.

        Predicting positive incurs ``preventive_tp_cost`` when truly failing and
        ``inspection_cost`` when healthy. Predicting negative incurs
        ``failure_replacement_cost`` when truly failing and 0 when healthy.
        Assuming ``preventive_tp_cost == inspection_cost``, inspecting is optimal
        whenever ``p * failure_replacement_cost > inspection_cost``.
        """
        denominator = (
            self.failure_replacement_cost
            - self.preventive_tp_cost
            + self.inspection_cost
        )
        if denominator <= 0:
            return 0.5
        return float(np.clip(self.inspection_cost / denominator, 0.0, 1.0))


@dataclass(frozen=True)
class ThresholdEvaluation:
    """Confusion matrix, business cost, and classification metrics at one cutoff."""

    threshold: float
    tn: int
    fp: int
    fn: int
    tp: int
    total_cost: float
    avg_cost_per_unit: float
    reactive_baseline_cost: float
    savings_vs_reactive: float
    savings_pct_vs_reactive: float
    precision: float
    recall: float
    f1: float
    false_positive_rate: float

    def to_dict(self) -> Dict[str, float | int]:
        return asdict(self)


def compute_confusion_counts(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Tuple[int, int, int, int]:
    """Return ``(tn, fp, fn, tp)`` safely even if one class is absent in predictions."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    return tn, fp, fn, tp


def evaluate_at_threshold(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    threshold: float,
    cost_config: CostConfig | None = None,
) -> ThresholdEvaluation:
    """Compute cost and predictive metrics at a given probability threshold."""
    cfg = cost_config or CostConfig()
    y_true_arr = np.asarray(list(y_true), dtype=int)
    y_prob_arr = np.asarray(list(y_prob), dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = compute_confusion_counts(y_true_arr, y_pred)
    n_samples = len(y_true_arr)

    total_cost = (
        fp * cfg.inspection_cost
        + tp * cfg.preventive_tp_cost
        + fn * cfg.failure_replacement_cost
    )
    reactive_baseline_cost = (tp + fn) * cfg.failure_replacement_cost
    savings_vs_reactive = reactive_baseline_cost - total_cost
    savings_pct_vs_reactive = (
        (savings_vs_reactive / reactive_baseline_cost) * 100.0
        if reactive_baseline_cost > 0
        else 0.0
    )

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return ThresholdEvaluation(
        threshold=float(threshold),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        total_cost=float(total_cost),
        avg_cost_per_unit=float(total_cost / n_samples) if n_samples > 0 else 0.0,
        reactive_baseline_cost=float(reactive_baseline_cost),
        savings_vs_reactive=float(savings_vs_reactive),
        savings_pct_vs_reactive=float(savings_pct_vs_reactive),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        false_positive_rate=float(fpr),
    )


def find_optimal_threshold(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    cost_config: CostConfig | None = None,
    thresholds: np.ndarray | None = None,
) -> Tuple[ThresholdEvaluation, List[ThresholdEvaluation]]:
    """Sweep probability thresholds to minimize expected warranty payout loss.

    Returns the best ``ThresholdEvaluation`` along with the full sweep curve.
    Ties in minimum cost prefer higher recall (lower FN) and then moderate thresholds.
    """
    cfg = cost_config or CostConfig()
    y_true_arr = np.asarray(list(y_true), dtype=int)
    y_prob_arr = np.asarray(list(y_prob), dtype=float)

    if thresholds is None:
        fine = np.linspace(0.01, 0.25, 49)
        coarse = np.linspace(0.26, 0.99, 74)
        thresholds = np.unique(np.round(np.concatenate([fine, coarse]), 4))

    evaluations = [
        evaluate_at_threshold(y_true_arr, y_prob_arr, float(t), cfg)
        for t in thresholds
    ]
    best = min(
        evaluations,
        key=lambda ev: (ev.total_cost, ev.fn, -ev.threshold),
    )
    return best, evaluations


def compute_ranking_metrics(
    y_true: Iterable[int], y_prob: Iterable[float]
) -> Dict[str, float]:
    """Compute imbalance-aware ranking metrics (PR-AUC primary, ROC-AUC secondary)."""
    y_true_arr = np.asarray(list(y_true), dtype=int)
    y_prob_arr = np.asarray(list(y_prob), dtype=float)
    return {
        "pr_auc": float(average_precision_score(y_true_arr, y_prob_arr)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_prob_arr)),
        "positive_rate": float(np.mean(y_true_arr)),
    }


def compare_threshold_policies(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    optimal_threshold: float,
    cost_config: CostConfig | None = None,
) -> Dict[str, float | int | Dict[str, float | int]]:
    """Compare reactive baseline, default 0.50 cutoff, and optimal cost cutoff."""
    cfg = cost_config or CostConfig()
    y_true_arr = np.asarray(list(y_true), dtype=int)
    y_prob_arr = np.asarray(list(y_prob), dtype=float)

    default_eval = evaluate_at_threshold(y_true_arr, y_prob_arr, 0.50, cfg)
    optimal_eval = evaluate_at_threshold(
        y_true_arr, y_prob_arr, optimal_threshold, cfg
    )

    savings_vs_default = default_eval.total_cost - optimal_eval.total_cost
    savings_pct_vs_default = (
        (savings_vs_default / default_eval.total_cost) * 100.0
        if default_eval.total_cost > 0
        else 0.0
    )

    return {
        "default_050": default_eval.to_dict(),
        "optimal_cutoff": optimal_eval.to_dict(),
        "reactive_baseline_cost": optimal_eval.reactive_baseline_cost,
        "savings_vs_default_050": float(savings_vs_default),
        "savings_pct_vs_default_050": float(savings_pct_vs_default),
        "savings_vs_reactive": optimal_eval.savings_vs_reactive,
        "savings_pct_vs_reactive": optimal_eval.savings_pct_vs_reactive,
    }
