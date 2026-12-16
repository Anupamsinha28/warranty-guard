# WarrantyGuard — Interview Questionnaire & Solution Guide

This guide prepares you to confidently defend every architectural choice, mathematical formula, dataset detail, and empirical result in **WarrantyGuard**.

---

## 1. Project Pitch (30-Second & 2-Minute Versions)

### 30-Second Elevator Pitch
> "WarrantyGuard is an end-to-end predictive maintenance and warranty risk engine built with CatBoost on multi-sensor hardware telemetry with a 96.6% class imbalance. Instead of optimizing accuracy or relying on a default 0.50 probability cutoff, I evaluated models with PR-AUC and built a cost-sensitive threshold-moving engine reflecting a \$100 preventive inspection vs. \$1,500 catastrophic replacement cost asymmetry. Moving the cutoff cut simulated warranty losses by ~35% on raw telemetry—and combining physics-engineered features with threshold tuning pushed PR-AUC to 0.872 and total fleet cost down 75.6% versus reactive maintenance—deployed behind a decoupled inference module and Streamlit diagnostic dashboard."

---

## 2. Dataset & Leakage Prevention

### Q1: Tell me about the dataset. Why did it fit this problem?
**Answer:**
- I used the **AI4I 2020 Predictive Maintenance Dataset** (UCI ML Repository #601), containing **10,000 operational records** across hardware quality variants (`Type`: `L` = Low, `M` = Medium, `H` = High) and 5 physical sensor/operational channels: `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, and `Tool wear [min]`.
- It exhibits an extreme **96.61% healthy vs. 3.39% failure** class imbalance (`339` failures out of `10,000` rows, ~`28.5:1` ratio), which mirrors real-world hardware warranty populations where catastrophic failures are rare but expensive.

### Q2: What target leakage traps existed in this dataset, and how did you prevent them?
**Answer:**
- Beyond `UDI` and `Product ID` (row/serial identifiers), the raw CSV contains **5 failure mode sub-flags**: `TWF` (Tool Wear Failure), `HDF` (Heat Dissipation Failure), `PWF` (Power Failure), `OSF` (Overstrain Failure), and `RNF` (Random Failure).
- Any row where `TWF`, `HDF`, `PWF`, `OSF`, or `RNF` equals `1` (except occasional `RNF` edge cases) is literally a decomposition of the `Machine failure` target! Keeping them would produce fake 99.9%+ accuracy via target leakage.
- In [features.py](file:///d:/DataScience/warranty-guard/src/features.py), `engineer_physics_features()` explicitly strips `ID_COLS` and `LEAKAGE_COLS` before creating the feature matrix, and unit tests in [test_warranty_guard.py](file:///d:/DataScience/warranty-guard/tests/test_warranty_guard.py) assert that none of the leakage columns ever enter model inputs.
- **Second leakage check (Threshold Tuning):** I split data into stratified **60% Train / 20% Validation / 20% Test** (`6,000 / 2,000 / 2,000`). Threshold moving is tuned strictly on the **Validation** set (`2,000` rows) and frozen before evaluating on the held-out **Test** set (`2,000` rows).

### Q3: What features did you engineer, and what was their impact?
**Answer:**
Using mechanical/thermal domain intuition:
1. `temp_diff_k = process_temperature_k - air_temperature_k` and `temp_ratio`: captures heat dissipation margin (low differential at low RPM drives thermal failures).
2. `power_w = torque_nm * (rotational_speed_rpm * 2 * pi / 60)`: exact mechanical shaft power in Watts (captures under/over-power regimes).
3. `wear_torque_product = tool_wear_min * torque_nm`: cumulative mechanical overstrain load proxy.

**Empirical impact (Ablation on Test Set):**
- Raw sensor CatBoost (`catboost_raw_sensors`): **PR-AUC = 0.8103**
- Physics-engineered CatBoost (`catboost_physics_unweighted`): **PR-AUC = 0.8718** (+0.0615 gain!)

---

## 3. Class Imbalance & CatBoost Modeling

### Q4: Why did you choose CatBoost over Logistic Regression, Random Forest, or XGBoost?
**Answer:**
1. **Native Categorical Handling:** `device_type` (`L`, `M`, `H`) interacts non-linearly with wear/torque limits (e.g., overstrain limits depend on quality tier). CatBoost encodes categoricals using **ordered target statistics** without manual one-hot explosion or target leakage.
2. **Ordered Boosting & Calibration:** CatBoost uses oblivious (symmetric) decision trees and ordered boosting, which reduces overfitting on small minority classes (`339` positives) and produces **much better calibrated probabilities** than standard unregularized trees.
3. **Non-Linear Physical Boundaries:** In our benchmarks, `logistic_balanced` achieved only **0.4477 PR-AUC** (because power overload has *both* low and high bounds, and heat dissipation depends on an interaction between temperature delta and RPM), whereas CatBoost jumped to **0.8718 PR-AUC**.

### Q5: Why did unweighted CatBoost + threshold moving beat `auto_class_weights="Balanced"`?
**Answer:**
This is a classic ML nuance interviewers love:
- When we trained `catboost_physics_balanced` (`auto_class_weights="Balanced"`), it up-weighted the positive class gradient by ~`28.5x`. That **distorted probability calibration** (pushing optimal cutoff from `0.02` up to `0.55`) and slightly hurt ranking (**PR-AUC dropped from `0.8718` to `0.8117`**), resulting in higher test cost (`$27,400` vs `$24,900`).
- Training **unweighted CatBoost** with `Logloss` preserves calibrated probability estimates $P(Y=1 \mid X)$, and then applying **post-hoc cost-sensitive threshold moving** separates *ranking/probability estimation* from *business decision making*. If business costs change tomorrow (e.g., inspection cost rises to `$150`), we don't even have to retrain the model—we just update the threshold!

---

## 4. Evaluation Metrics & Cost-Sensitive Threshold Moving

### Q6: Why PR-AUC instead of Accuracy or ROC-AUC?
**Answer:**
- **Accuracy paradox:** With `96.61%` healthy units, a dummy model predicting `0` everywhere gets **96.61% accuracy** while missing **100%** of catastrophic failures (`$102,000` loss on the 2,000-unit test set).
- **ROC-AUC vs. PR-AUC:** ROC-AUC plots `TPR` vs. `FPR = FP / (FP + TN)`. Because `TN` is huge (`~9,661`), even hundreds of false alarms barely budge `FPR`, making ROC-AUC look optimistically high (`0.9336` even for the weak logistic baseline!).
- **PR-AUC** plots `Precision = TP / (TP + FP)` vs. `Recall = TP / (TP + FN)`. Both axes focus on the rare positive class, making Precision collapse immediately when false alarms rise—a random classifier scores only `0.034` (the positive prevalence), whereas our CatBoost scores **`0.8718`**.

### Q7: Derive the Bayes-optimal classification threshold for \$100 inspection vs. \$1,500 failure cost.
**Answer:**
Let $p = P(Y = 1 \mid X)$ be the calibrated failure probability for a device:
- **Action 1 — Flag for Preventive Inspection (`y_pred = 1`):**
  - Whether the device truly fails (`TP`) or is healthy (`FP`), we pay the preventive inspection cost $C_{\text{insp}} = \$100$ (assuming inspection catches the issue and averts the \$1,500 replacement).
  - Expected cost of inspecting: $\mathbb{E}[\text{Cost} \mid \hat{y}=1] = \$100$.
- **Action 2 — Do Not Flag (`y_pred = 0`):**
  - If healthy (prob $1-p$), cost is $\$0$.
  - If it fails (`FN`, prob $p$), we pay catastrophic replacement cost $C_{\text{fail}} = \$1,500$.
  - Expected cost of not inspecting: $\mathbb{E}[\text{Cost} \mid \hat{y}=0] = p \cdot \$1,500$.

Inspecting is strictly cheaper whenever:
$$p \cdot \$1,500 > \$100 \implies p > \frac{100}{1500} = 0.0667 \text{ (6.67\%)}$$
*(Note: If you model a `TP` as costing `$0` instead of `$100` in a pure misclassification matrix, the cutoff is $100 / (100 + 1500) = 0.0625$—virtually identical!)*

In practice, because finite-sample probability calibration in boosted trees isn't exact at the extreme lower tail, we **sweep thresholds on the validation set** to find the empirical minimum (`0.055` for raw CatBoost, `0.020` for physics-engineered CatBoost).

### Q8: Explain your 35–40% warranty loss reduction claim cleanly against the numbers.
**Answer:**
On the held-out `2,000`-device test set (`68` failures, `$102,000` reactive failure baseline):
1. **Raw Telemetry CatBoost (`catboost_raw_sensors`):** At the default `0.50` threshold, the model misses `26` failures (`FN=26`, Recall=`61.8%`), costing **`$43,900`**. Shifting the cutoff to `0.055` cuts missed failures to `7` (`Recall=89.7%`), dropping total cost to **`$28,500`**—a **`$15,400` (`35.08%`) reduction** in simulated warranty payout losses directly attributable to threshold moving!
2. **With Physics Feature Engineering (`catboost_physics_unweighted`):** PR-AUC climbs from `0.8103` to `0.8718`, lowering the `0.50` cost to `$29,500` and the threshold-moved (`0.020`) cost to **`$24,900`** (`FN=4`, `Recall=94.1%`)—an additional `15.59%` drop over its `0.50` cutoff, a **`43.28%` total reduction** compared to the raw `0.50` baseline, and a **`75.59%` reduction** vs. reactive maintenance (`$102,000`).

---

## 5. Production Architecture & Microservice Readiness

### Q9: How is your pipeline "ready for RESTful microservice integration"?
**Answer:**
- Notice in [inference.py](file:///d:/DataScience/warranty-guard/src/inference.py), the `WarrantyRiskPredictor` class has **zero dependency on Streamlit**.
- It exposes `from_artifacts()`, `predict_single(telemetry_payload: Mapping[str, Any]) -> PredictionResult`, and `predict_batch(df: pd.DataFrame)`.
- `predict_single` validates the raw JSON dictionary, applies the exact same deterministic `engineer_physics_features()` transform used during training (zero training-serving skew!), scores via CatBoost, applies the tuned business threshold, and returns a structured JSON-serializable `PredictionResult` (`failure_probability`, `risk_tier`, `recommended_action`, `estimated_expected_savings_usd`).
- Wrapping this in FastAPI requires ~15 lines (`@app.post("/predict")` calling `predictor.predict_single(payload.dict()).to_dict()`), without touching any ML or Streamlit code.

### Q10: How would you monitor and maintain this system in production?
**Answer:**
1. **Data & Concept Drift:** Monitor PSI/KS-drift on sensor distributions (`torque_nm`, `power_w`, `air_temperature_k`) and device mix (`device_type` shifts).
2. **Calibration Drift:** Because our decision threshold (`~0.02–0.06`) sits in the low-probability tail, even small probability calibration drift changes false-alarm volume. Track **Brier Score** and **predicted vs. observed failure rate** over rolling inspection windows; recalibrate via Isotonic/Platt scaling if needed.
3. **Feedback Loop / Censored Labels:** A flagged unit that receives preventive maintenance (`TP`) does *not* experience a catastrophic failure afterward! Log inspection findings (confirmed wear/defect vs. false alarm) so future retraining treats confirmed-defect preventive catches as positives rather than false positives.
