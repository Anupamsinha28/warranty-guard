# 🛡️ WarrantyGuard — Cost-Sensitive Predictive Maintenance & Risk Engine

End-to-end predictive maintenance pipeline using **CatBoost**, **PR-AUC** ranking, and **cost-sensitive threshold optimization** to predict catastrophic hardware/IoT equipment failures from multi-sensor telemetry under extreme **96.61%** class imbalance, served via a **Streamlit** diagnostic dashboard with a decoupled, microservice-ready inference layer.

---

## Key Highlights

- **Extreme Class Imbalance Handling (96.61% Healthy / 3.39% Failure):** Trained on the [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv) (`10,000` operational snapshots, `339` failures), strictly stripping identifier (`UDI`, `Product ID`) and target-leakage failure sub-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`).
- **Physics-Informed Feature Engineering:** Derived mechanical and thermal features (`temp_diff_k`, `temp_ratio`, `power_w`, `wear_torque_product`) alongside native CatBoost handling of categorical hardware tier `device_type` (`L`/`M`/`H`).
- **Cost-Sensitive Threshold Moving ($100 Inspection vs. $1,500 Failure Replacement):**
  - Replaced default `0.50` cutoffs using validation-set cost optimization grounded in the theoretical Bayes decision rule ($p^* = C_{\text{insp}} / C_{\text{fail}} \approx 0.0667$).
  - On raw sensor telemetry (`catboost_raw_sensors`), threshold moving (`0.50` → `0.055`) cuts simulated warranty payout losses by **35.08%** (`$43,900` → `$28,500`), boosting failure recall from `61.8%` to `89.7%`.
  - Adding physics features (`catboost_physics_unweighted`) boosts test **PR-AUC** to **0.8718** (`ROC-AUC: 0.9757`) and lowers held-out test cost further to **`$24,900`** (**94.1% recall**, **43.3% reduction** vs. raw `0.50` baseline, and **75.6% reduction** vs. the `$102,000` reactive baseline).
- **Decoupled Inference Architecture:** `WarrantyRiskPredictor` (`src/inference.py`) encapsulates preprocessing, scoring, risk tiering, and expected cost calculation behind a stateless JSON/DataFrame interface ready to mount behind FastAPI/Flask REST endpoints.

---

## Verified Benchmark Results (Held-Out Test Set, `n = 2,000`, `68` Failures)

| Model | Test PR-AUC | Test ROC-AUC | Val Optimal Cutoff | Test Cost @ 0.50 | Test Cost @ Optimal | Loss Reduction vs 0.50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `logistic_balanced` | 0.4477 | 0.9336 | 0.640 | \$48,400 | \$42,100 | 13.02% |
| `catboost_raw_sensors` | 0.8103 | 0.9725 | 0.055 | \$43,900 | \$28,500 | **35.08%** |
| `catboost_physics_balanced` | 0.8117 | 0.9771 | 0.550 | \$28,400 | \$27,400 | 3.52% |
| **`catboost_physics_unweighted`** *(Selected)* | **0.8718** | **0.9757** | **0.020** | **\$29,500** | **\$24,900** | **15.59%** *(75.59% vs reactive)* |

---

## Project Structure

```text
warranty-guard/
├── app.py                        # Streamlit real-time diagnostic & cost analysis dashboard
├── pyproject.toml                # Pytest configuration
├── requirements.txt              # Project dependencies
├── data/
│   └── raw/ai4i2020.csv          # UCI AI4I 2020 predictive maintenance telemetry dataset
├── docs/
│   └── interview_qa.md           # Technical interview Q&A & math walkthrough
├── models/
│   ├── warranty_catboost.cbm     # Serialized CatBoost model artifact
│   └── metadata.json             # Tuned cutoff, PR curve, cost sweeps & benchmarks
├── src/
│   ├── config.py                 # Central paths, schemas, and default cost constants
│   ├── data_loader.py            # Automated dataset download & stratified splitting
│   ├── features.py               # Leakage-safe standardization & physics feature engineering
│   ├── cost_engine.py            # Cost matrix evaluation, Bayes cutoff & threshold sweep
│   ├── train.py                  # End-to-end training, benchmarking & artifact export
│   ├── evaluate.py               # CLI evaluation report printer
│   └── inference.py              # Stateless REST-ready WarrantyRiskPredictor service
└── tests/
    └── test_warranty_guard.py    # Unit & integration tests
```

---

## Quickstart

### 1. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Training & Cost-Threshold Optimization
```bash
python -m src.train
python -m src.evaluate
```

### 3. Launch the Streamlit Diagnostic Dashboard
```bash
streamlit run app.py
```

### 4. Run Unit & Integration Tests
```bash
pytest -v
```

---

## Decoupled Microservice Integration Example

`src/inference.py` is independent of Streamlit and accepts standard dictionary/JSON payloads:

```python
from src.inference import WarrantyRiskPredictor

predictor = WarrantyRiskPredictor.from_artifacts()
response = predictor.predict_single(
    {
        "device_type": "L",
        "air_temperature_k": 302.6,
        "process_temperature_k": 310.5,
        "rotational_speed_rpm": 1330,
        "torque_nm": 47.0,
        "tool_wear_min": 110,
    }
)
print(response.to_dict())
```

---

## Tech Stack
Python, CatBoost, Scikit-learn, Pandas, NumPy, Streamlit, Plotly, Pytest, Git.
