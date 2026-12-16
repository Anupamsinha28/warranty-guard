"""Decoupled, stateless telemetry inference service ready for REST microservice integration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd
from catboost import CatBoostClassifier

from src.config import MODELS_DIR
from src.cost_engine import CostConfig
from src.features import build_feature_matrix, payload_to_dataframe


@dataclass(frozen=True)
class PredictionResult:
    """Structured inference response schema suitable for REST JSON serialization."""

    failure_probability: float
    predicted_failure: bool
    risk_tier: str
    recommended_action: str
    threshold_used: float
    expected_reactive_cost_usd: float
    expected_mitigated_cost_usd: float
    estimated_expected_savings_usd: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class WarrantyRiskPredictor:
    """Stateless inference wrapper decoupling model loading/scoring from UI or HTTP layers."""

    def __init__(
        self,
        model: CatBoostClassifier,
        threshold: float,
        cost_config: CostConfig,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model = model
        self.threshold = float(threshold)
        self.cost_config = cost_config
        self.metadata = metadata or {}

    @classmethod
    def from_artifacts(
        cls,
        models_dir: Path = MODELS_DIR,
        threshold_override: Optional[float] = None,
    ) -> "WarrantyRiskPredictor":
        """Load serialized CatBoost model and calibrated business threshold from disk."""
        models_dir = Path(models_dir)
        model_path = models_dir / "warranty_catboost.cbm"
        metadata_path = models_dir / "metadata.json"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {model_path}. Run `python -m src.train` first."
            )

        model = CatBoostClassifier()
        model.load_model(str(model_path))

        metadata: Dict[str, Any] = {}
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        cost_raw = metadata.get("cost_config", {})
        cost_config = CostConfig(
            inspection_cost=float(cost_raw.get("inspection_cost", 100.0)),
            failure_replacement_cost=float(
                cost_raw.get("failure_replacement_cost", 1500.0)
            ),
            preventive_tp_cost=float(cost_raw.get("preventive_tp_cost", 100.0)),
        )
        threshold = (
            float(threshold_override)
            if threshold_override is not None
            else float(metadata.get("optimal_threshold", cost_config.theoretical_bayes_threshold))
        )
        return cls(
            model=model,
            threshold=threshold,
            cost_config=cost_config,
            metadata=metadata,
        )

    def _classify_risk_tier(self, probability: float, threshold: float) -> str:
        if probability >= max(0.50, threshold * 3.0):
            return "CRITICAL"
        if probability >= threshold:
            return "ELEVATED"
        if probability >= threshold * 0.5:
            return "WATCH"
        return "NORMAL"

    def _build_result(
        self, probability: float, threshold: Optional[float] = None
    ) -> PredictionResult:
        cutoff = float(self.threshold if threshold is None else threshold)
        flagged = probability >= cutoff
        tier = self._classify_risk_tier(probability, cutoff)

        expected_reactive = probability * self.cost_config.failure_replacement_cost
        if flagged:
            expected_mitigated = self.cost_config.inspection_cost
            action = "DISPATCH_INSPECTION"
        else:
            expected_mitigated = expected_reactive
            action = "CONTINUE_MONITORING"

        expected_savings = max(0.0, expected_reactive - expected_mitigated)

        return PredictionResult(
            failure_probability=round(float(probability), 6),
            predicted_failure=bool(flagged),
            risk_tier=tier,
            recommended_action=action,
            threshold_used=round(cutoff, 4),
            expected_reactive_cost_usd=round(expected_reactive, 2),
            expected_mitigated_cost_usd=round(expected_mitigated, 2),
            estimated_expected_savings_usd=round(expected_savings, 2),
        )

    def predict_single(
        self,
        telemetry_payload: Mapping[str, Any],
        threshold: Optional[float] = None,
    ) -> PredictionResult:
        """Score a single telemetry JSON/dict payload."""
        X = payload_to_dataframe(telemetry_payload)
        prob = float(self.model.predict_proba(X)[0, 1])
        return self._build_result(prob, threshold=threshold)

    def predict_batch(
        self,
        df: pd.DataFrame,
        threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """Score a batch telemetry DataFrame and append risk & cost columns."""
        cutoff = float(self.threshold if threshold is None else threshold)
        X = build_feature_matrix(df)
        probs = self.model.predict_proba(X)[:, 1]
        results: List[Dict[str, Any]] = [
            self._build_result(float(p), threshold=cutoff).to_dict() for p in probs
        ]
        result_df = pd.DataFrame(results)
        return pd.concat([df.reset_index(drop=True), result_df], axis=1)
