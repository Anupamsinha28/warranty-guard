"""Streamlit real-time diagnostic dashboard for WarrantyGuard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import MODELS_DIR, RAW_DATA_PATH
from src.cost_engine import CostConfig
from src.features import engineer_physics_features
from src.inference import WarrantyRiskPredictor

st.set_page_config(
    page_title="WarrantyGuard | Cost-Sensitive Predictive Maintenance",
    page_icon="🛡️",
    layout="wide",
)

PRESETS: Dict[str, Dict[str, Any]] = {
    "Healthy Nominal Operation": {
        "device_type": "M",
        "air_temperature_k": 298.5,
        "process_temperature_k": 309.0,
        "rotational_speed_rpm": 1520,
        "torque_nm": 40.0,
        "tool_wear_min": 65,
    },
    "Thermal Dissipation Risk (HDF Profile)": {
        "device_type": "L",
        "air_temperature_k": 302.6,
        "process_temperature_k": 310.5,
        "rotational_speed_rpm": 1330,
        "torque_nm": 47.0,
        "tool_wear_min": 110,
    },
    "Mechanical Overstrain Risk (OSF Profile)": {
        "device_type": "L",
        "air_temperature_k": 299.0,
        "process_temperature_k": 309.2,
        "rotational_speed_rpm": 1360,
        "torque_nm": 61.0,
        "tool_wear_min": 215,
    },
    "Power Overload Risk (PWF Profile)": {
        "device_type": "H",
        "air_temperature_k": 300.0,
        "process_temperature_k": 310.1,
        "rotational_speed_rpm": 2450,
        "torque_nm": 41.5,
        "tool_wear_min": 95,
    },
}


@st.cache_resource
def load_predictor() -> WarrantyRiskPredictor:
    return WarrantyRiskPredictor.from_artifacts(models_dir=MODELS_DIR)


def _render_cost_curve(metadata: Dict[str, Any], active_threshold: float) -> go.Figure:
    sweep_df = pd.DataFrame(metadata["test_evaluation"]["threshold_sweep"])
    opt_t = metadata["optimal_threshold"]
    bayes_t = metadata["cost_config"]["theoretical_bayes_threshold"]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sweep_df["threshold"],
            y=sweep_df["total_cost"],
            mode="lines",
            name="Simulated Warranty Cost ($)",
            line=dict(color="#1f77b4", width=3),
        )
    )
    fig.add_vline(
        x=0.50,
        line_dash="dash",
        line_color="#d62728",
        annotation_text="Default 0.50",
        annotation_position="top right",
    )
    fig.add_vline(
        x=opt_t,
        line_dash="solid",
        line_color="#2ca02c",
        annotation_text=f"Optimal Cutoff ({opt_t:.3f})",
        annotation_position="top left",
    )
    fig.add_vline(
        x=bayes_t,
        line_dash="dot",
        line_color="#ff7f0e",
        annotation_text=f"Bayes Ratio ({bayes_t:.3f})",
        annotation_position="bottom right",
    )
    fig.add_vline(
        x=active_threshold,
        line_dash="dashdot",
        line_color="#9467bd",
    )
    fig.update_layout(
        title="Held-Out Test Set Warranty Payout Loss vs. Decision Threshold",
        xaxis_title="Failure Probability Threshold",
        yaxis_title="Total Warranty Cost (USD)",
        height=400,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def _render_pr_curve(metadata: Dict[str, Any]) -> go.Figure:
    pr = metadata["test_evaluation"]["pr_curve"]
    pr_auc = metadata["test_evaluation"]["ranking"]["pr_auc"]
    baseline = metadata["dataset_summary"]["failure_rate"]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pr["recall"],
            y=pr["precision"],
            mode="lines",
            name=f"CatBoost (PR-AUC = {pr_auc:.3f})",
            line=dict(color="#2ca02c", width=3),
            fill="tozeroy",
        )
    )
    fig.add_hline(
        y=baseline,
        line_dash="dash",
        line_color="#7f7f7f",
        annotation_text=f"Random Baseline ({baseline:.3f})",
    )
    fig.update_layout(
        title="Precision-Recall Curve (Imbalance-Aware Evaluation)",
        xaxis_title="Recall (Failures Caught)",
        yaxis_title="Precision (Inspection Efficiency)",
        height=400,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def main() -> None:
    st.title("🛡️ WarrantyGuard — Cost-Sensitive Predictive Maintenance Engine")
    st.caption(
        "CatBoost multi-sensor failure risk scoring with PR-AUC ranking and asymmetric warranty cost optimization."
    )

    try:
        predictor = load_predictor()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Run `python -m src.train` from the project root to generate model artifacts.")
        return

    metadata = predictor.metadata
    test_comp = metadata["test_evaluation"]["policy_comparison"]
    test_ranking = metadata["test_evaluation"]["ranking"]
    ds_summary = metadata["dataset_summary"]

    # Top KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Test PR-AUC",
        f"{test_ranking['pr_auc']:.4f}",
        f"ROC-AUC: {test_ranking['roc_auc']:.4f}",
    )
    k2.metric(
        "Dataset Class Imbalance",
        f"{ds_summary['majority_rate'] * 100:.2f}% Healthy",
        f"{ds_summary['failure_rate'] * 100:.2f}% Failures ({ds_summary['n_failures']}/{ds_summary['n_rows']})",
    )
    k3.metric(
        "Optimal Decision Threshold",
        f"{metadata['optimal_threshold']:.3f}",
        "vs. 0.500 default cutoff",
    )
    k4.metric(
        "Warranty Loss Reduction (vs 0.50)",
        f"{test_comp['savings_pct_vs_default_050']:.1f}%",
        f"Saves ${test_comp['savings_vs_default_050']:,.0f} on test fleet",
    )

    # Sidebar Controls
    st.sidebar.header("Cost & Policy Controls")
    active_threshold = st.sidebar.slider(
        "Active Classification Cutoff",
        min_value=0.01,
        max_value=0.95,
        value=float(metadata["optimal_threshold"]),
        step=0.01,
        help="Lower thresholds penalize false-negative catastrophic failures ($1,500) over $100 preventive inspections.",
    )
    if st.sidebar.button("Reset to Optimal Cutoff"):
        active_threshold = float(metadata["optimal_threshold"])

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"**Selected Model:** `{metadata['selected_model']}`  \n"
        f"**Inspection Cost:** `${predictor.cost_config.inspection_cost:,.0f}`  \n"
        f"**Failure Replacement Cost:** `${predictor.cost_config.failure_replacement_cost:,.0f}`  \n"
        f"**Bayes Ratio (`C_insp / C_fail`):** `{predictor.cost_config.theoretical_bayes_threshold:.4f}`"
    )

    tab_live, tab_cost, tab_batch = st.tabs(
        [
            "⚡ Real-Time Telemetry Inference",
            "📉 Cost-Sensitive & PR-AUC Analysis",
            "📦 Batch Fleet Scoring",
        ]
    )

    with tab_live:
        preset_name = st.selectbox("Load Sensor Telemetry Preset", list(PRESETS.keys()))
        preset = PRESETS[preset_name]

        col_in, col_out = st.columns([1.1, 1.0])
        with col_in:
            st.subheader("Device Multi-Sensor Telemetry")
            c1, c2 = st.columns(2)
            device_type = c1.selectbox(
                "Hardware Quality Tier (`device_type`)",
                options=["L", "M", "H"],
                index=["L", "M", "H"].index(preset["device_type"]),
            )
            tool_wear = c2.slider(
                "Tool Wear [min]", 0, 260, int(preset["tool_wear_min"])
            )
            air_temp = c1.slider(
                "Air Temperature [K]", 295.0, 305.0, float(preset["air_temperature_k"]), 0.1
            )
            process_temp = c2.slider(
                "Process Temperature [K]",
                305.0,
                315.0,
                float(preset["process_temperature_k"]),
                0.1,
            )
            rpm = c1.slider(
                "Rotational Speed [rpm]", 1100, 2900, int(preset["rotational_speed_rpm"]), 10
            )
            torque = c2.slider(
                "Torque [Nm]", 3.0, 80.0, float(preset["torque_nm"]), 0.5
            )

            payload = {
                "device_type": device_type,
                "air_temperature_k": air_temp,
                "process_temperature_k": process_temp,
                "rotational_speed_rpm": rpm,
                "torque_nm": torque,
                "tool_wear_min": tool_wear,
            }
            eng_df = engineer_physics_features(pd.DataFrame([payload]))
            st.markdown("**Derived Physics Telemetry Signals**")
            e1, e2, e3 = st.columns(3)
            e1.metric("Thermal Delta (K)", f"{eng_df['temp_diff_k'].iloc[0]:.2f} K")
            e2.metric("Shaft Power (W)", f"{eng_df['power_w'].iloc[0]:,.0f} W")
            e3.metric(
                "Overstrain (Wear×Torque)",
                f"{eng_df['wear_torque_product'].iloc[0]:,.0f}",
            )

        with col_out:
            st.subheader("Diagnostic Risk Assessment")
            result = predictor.predict_single(payload, threshold=active_threshold)
            default_result = predictor.predict_single(payload, threshold=0.50)

            badge_color = {
                "CRITICAL": "🔴",
                "ELEVATED": "🟠",
                "WATCH": "🟡",
                "NORMAL": "🟢",
            }[result.risk_tier]

            st.markdown(
                f"### {badge_color} Risk Tier: `{result.risk_tier}` — **{result.recommended_action}**"
            )
            m1, m2 = st.columns(2)
            m1.metric("Predicted Failure Probability", f"{result.failure_probability * 100:.2f}%")
            m2.metric(
                "Expected Savings vs Reactive",
                f"${result.estimated_expected_savings_usd:,.2f}",
            )
            st.info(
                f"At active cutoff `{active_threshold:.2f}`: flagged=`{result.predicted_failure}` | "
                f"At default `0.50`: flagged=`{default_result.predicted_failure}`"
            )

            st.markdown("**RESTful Microservice Response Payload (`WarrantyRiskPredictor.predict_single`)**")
            st.code(json.dumps(result.to_dict(), indent=2), language="json")

    with tab_cost:
        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(
                _render_cost_curve(metadata, active_threshold),
                use_container_width=True,
            )
        with ch2:
            st.plotly_chart(_render_pr_curve(metadata), use_container_width=True)

        st.subheader("Model Benchmark & Policy Cost Comparison (Held-Out Test Set)")
        bench_rows = []
        for model_name, info in metadata["benchmarks"].items():
            comp = info["test_cost_comparison"]
            bench_rows.append(
                {
                    "Model": model_name,
                    "Test PR-AUC": round(info["test_ranking"]["pr_auc"], 4),
                    "Test ROC-AUC": round(info["test_ranking"]["roc_auc"], 4),
                    "Val Optimal Cutoff": round(info["val_optimal_threshold"], 4),
                    "Cost @ 0.50 ($)": round(comp["default_050"]["total_cost"], 0),
                    "Cost @ Optimal ($)": round(comp["optimal_cutoff"]["total_cost"], 0),
                    "Loss Reduction vs 0.50 (%)": round(
                        comp["savings_pct_vs_default_050"], 2
                    ),
                    "Recall @ Optimal": round(comp["optimal_cutoff"]["recall"], 3),
                }
            )
        st.dataframe(pd.DataFrame(bench_rows), use_container_width=True, hide_index=True)

        st.subheader("CatBoost Feature Importance")
        fi_df = pd.DataFrame(metadata["feature_importance"])
        fi_fig = go.Figure(
            go.Bar(
                x=fi_df["importance"][::-1],
                y=fi_df["feature"][::-1],
                orientation="h",
                marker_color="#1f77b4",
            )
        )
        fi_fig.update_layout(
            xaxis_title="PredictionValuesChange Importance",
            height=360,
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fi_fig, use_container_width=True)

    with tab_batch:
        st.subheader("Fleet Batch Risk Scoring")
        uploaded = st.file_uploader(
            "Upload telemetry CSV (raw UCI format or canonical snake_case columns)",
            type=["csv"],
        )
        sample_df: pd.DataFrame | None = None
        if uploaded is not None:
            sample_df = pd.read_csv(uploaded)
        elif Path(RAW_DATA_PATH).exists() and st.button("Score Sample 250-Device Fleet Snapshot"):
            sample_df = pd.read_csv(RAW_DATA_PATH).sample(250, random_state=42)

        if sample_df is not None:
            scored = predictor.predict_batch(sample_df, threshold=active_threshold)
            flagged_count = int(scored["predicted_failure"].sum())
            total_exp_savings = float(scored["estimated_expected_savings_usd"].sum())

            b1, b2, b3 = st.columns(3)
            b1.metric("Devices Scored", f"{len(scored):,}")
            b2.metric("Flagged for Inspection", f"{flagged_count:,}")
            b3.metric("Estimated Expected Savings", f"${total_exp_savings:,.2f}")

            ranked = scored.sort_values("failure_probability", ascending=False)
            st.dataframe(ranked.head(50), use_container_width=True)
            st.download_button(
                "Download Prioritized Inspection Queue (CSV)",
                data=ranked.to_csv(index=False).encode("utf-8"),
                file_name="warrantyguard_scored_fleet.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
