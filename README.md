# 🛒 E-Commerce Customer Churn Prediction

> Identifying at-risk customers before they leave — using Random Forest and XGBoost with threshold optimization.

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-orange?logo=scikitlearn)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2-red)

---

## 📌 Problem Statement

Customer churn is one of the most costly challenges in e-commerce. This project builds a binary classification pipeline to predict which customers are likely to churn, enabling the business to take proactive retention actions. The primary metric is **recall on the churn class** — catching churners matters more than avoiding false alarms.

---

## 📂 Dataset

| Property | Value |
|---|---|
| Source | `Ecomm.xlsx` |
| Total rows (raw) | 5,630 |
| Features | 19 (after removing CustomerID) |
| Target | `Churn` (1 = churned, 0 = retained) |
| Churn rate | **16.6%** |
| Train / Test split | 80 / 20 (stratified) |

<details>
<summary><strong>Feature Reference</strong></summary>

| Feature | Type | Description |
|---|---|---|
| `Tenure` | float | Months the customer has been with the platform |
| `CityTier` | int | City tier (1 = metro, 3 = smaller cities) |
| `WarehouseToHome` | float | Distance from warehouse to customer's home |
| `PreferredLoginDevice` | categorical | Mobile Phone / Computer |
| `PreferredPaymentMode` | categorical | Debit Card / UPI / CC / COD / E-wallet |
| `Gender` | categorical | Male / Female |
| `HourSpendOnApp` | float | Hours spent on app (discrete 0–5) |
| `NumberOfDeviceRegistered` | int | Devices registered to the account |
| `PreferedOrderCat` | categorical | Preferred product category |
| `SatisfactionScore` | int | Customer satisfaction (1–5 scale) |
| `MaritalStatus` | categorical | Single / Married / Divorced |
| `NumberOfAddress` | int | Registered addresses |
| `Complain` | int | Whether a complaint was raised |
| `OrderAmountHikeFromlastYear` | float | % increase in order amount vs last year |
| `CouponUsed` | float | Coupons used |
| `OrderCount` | float | Total orders placed |
| `DaySinceLastOrder` | float | Days since the last order |
| `CashbackAmount` | float | Total cashback received |

</details>

---

## 🧹 Data Quality & Cleaning

The raw dataset had several quality issues that required careful handling before modelling.

### Missing Values

| Feature | Missing Count | % of Train Set |
|---|---|---|
| `DaySinceLastOrder` | 223 | 5.5% |
| `OrderAmountHikeFromlastYear` | 199 | 4.9% |
| `Tenure` | 196 | 4.8% |
| `HourSpendOnApp` | 185 | 4.6% |
| `OrderCount` | 183 | 4.5% |
| `CouponUsed` | 171 | 4.2% |
| `WarehouseToHome` | 172 | 4.2% |

<!-- 📸 PASTE SCREENSHOT: Missing value heatmap or bar chart from notebook -->
![Missing Values](assets/missing_values.png)

### Logical Inconsistencies

A critical finding: **264 rows** had `Tenure = 0` (new customer) but `DaySinceLastOrder > 0` (implying prior purchase history). These are logically contradictory and were **removed from training** to preserve data integrity.

| Issue | Count | Action |
|---|---|---|
| Duplicate rows | 556 | Removed |
| Tenure=0 but DaySinceLastOrder>0 | 264 | Removed from training |
| **Final training set** | **3,795** | |

---

## 🔍 Exploratory Data Analysis

### Class Distribution

The dataset has a **16.6% churn rate** — a moderate class imbalance. Precision-Recall curves were used instead of ROC curves throughout, since PR curves give a more honest picture with imbalanced classes.

<!-- 📸 PASTE SCREENSHOT: Churn class distribution (pie chart or count plot) -->
![Churn Distribution](assets/churn_distribution.png)

---

### Correlation with Churn

| Feature | Correlation | Direction |
|---|---|---|
| `Tenure` | **−0.347** | Longer tenure → much lower churn |
| `Complain` | **+0.254** | Complaints strongly predict churn |
| `DaySinceLastOrder` | −0.147 | Recent orders → lower churn |
| `CashbackAmount` | −0.141 | Higher cashback → lower churn |
| `NumberOfDeviceRegistered` | +0.110 | — |
| `SatisfactionScore` | +0.100 | — |
| `CityTier` | +0.100 | — |

<!-- 📸 PASTE SCREENSHOT: Correlation heatmap -->
![Correlation Heatmap](assets/correlation_heatmap.png)

---

### Key EDA Findings

#### 🔑 Tenure is the strongest predictor

Customers with high tenure (above the 75th percentile) churn at only **3.66%**, compared to **20.27%** for everyone else. This is the single most important signal in the dataset.

<!-- 📸 PASTE SCREENSHOT: Tenure distribution / churn rate by tenure group -->
![Tenure vs Churn](assets/tenure_vs_churn.png)

#### 📦 DaySinceLastOrder — recency matters

Contrary to traditional RFM logic, data reveals a Recency Paradox: recent shoppers exhibit a significantly higher churn rate (18.73%) compared to lapsed customers (9.56%), suggesting a "leaky bucket" where new users drop off quickly while long-term survivors remain stable.

<!-- 📸 PASTE SCREENSHOT: DaySinceLastOrder distribution colored by churn -->
![Days Since Last Order](assets/days_since_last_order.png)

#### 🗣️ Complaints are a strong early warning signal

Customers who raised complaints are significantly more likely to churn — a clear intervention opportunity for customer success teams.

<!-- 📸 PASTE SCREENSHOT: Count plot of Complain vs Churn -->
![Complain vs Churn](assets/complain_vs_churn.png)

#### 📊 Categorical Features — all statistically significant

Chi-square tests confirm every categorical feature has a statistically significant relationship with churn (p < 0.05):

| Feature | Chi-Square | p-value |
|---|---|---|
| `PreferedOrderCat` | 188.114 | < 0.001 |
| `MaritalStatus` | 147.839 | < 0.001 |
| `PreferredPaymentMode` | 59.441 | < 0.001 |
| `PreferredLoginDevice` | 40.461 | < 0.001 |
| `Gender` | 8.803 | 0.003 |

<!-- 📸 PASTE SCREENSHOT: Count plots of categorical features vs churn (grid) -->
![Categorical Features vs Churn](assets/categorical_vs_churn.png)

---

## ⚙️ Preprocessing Pipeline

Each feature's imputation strategy was chosen after analysing its individual distribution and relationship with churn — not applied blindly.

| Feature | Strategy | Rationale |
|---|---|---|
| `Tenure` | **Median** | Heavily right-skewed; outliers represent loyal customers who must not be dragged toward the mean |
| `WarehouseToHome` | **Median** | Right-skewed with outliers; median better represents central tendency |
| `DaySinceLastOrder` | **Median** | Heavily right-skewed; strong inverse churn relationship must be preserved |
| `HourSpendOnApp` | **Mode** | Discrete ordinal (0–5); minimal churn relationship; mode is natural for discrete features |
| `CouponUsed` | **Mode** | Discrete (mostly 0–3); weak CashbackAmount correlation (0.274); mode appropriate |
| `OrderAmountHikeFromlastYear` | **Mean** | Relatively balanced; limited churn sensitivity; mean introduces no significant bias |
| `OrderCount` | **Rounded Mean** | Count variable; limited churn impact; rounding preserves integer semantics |

**Encoding:** OneHotEncoding on all 5 categorical features → **34 total features** after preprocessing.

---

## 🤖 Modelling

Two ensemble models were trained on the same preprocessed data and evaluated using Precision-Recall analysis.

### Model Configurations

```python
RandomForestClassifier(random_state=42)

XGBClassifier(random_state=42, eval_metric='logloss')
```

Both used default hyperparameters as a strong baseline — no grid search in this iteration.

---

### Results at Default Threshold (0.5)

| Metric | Random Forest | XGBoost |
|---|---|---|
| Accuracy | 95% | **96%** |
| Precision (Churn) | **0.96** | 0.89 |
| Recall (Churn) | 0.74 | **0.84** |
| F1-score (Churn) | 0.84 | **0.86** |
| **AUPRC** | **0.943** | 0.923 |

<!-- 📸 PASTE SCREENSHOT: Precision-Recall curves for both models (side by side or overlaid) -->
![Precision-Recall Curves](assets/pr_curves_default.png)

> **Observation:** XGBoost catches more churners (higher recall) at default threshold. Random Forest has higher AUPRC, meaning it has better precision-recall *flexibility* across thresholds.

---

## 🎯 Threshold Optimization

The default threshold of 0.5 is not optimal for churn — catching churners is more valuable than avoiding false positives. A threshold sweep was run on both models, targeting **maximum recall while tolerating ≤ 4% precision loss**.

<!-- 📸 PASTE SCREENSHOT: Threshold optimization curves (precision & recall vs threshold) for both models -->
![Threshold Optimization](assets/threshold_optimization.png)

### Results After Threshold Optimization

| Model | Threshold | Precision | Recall | F1 |
|---|---|---|---|---|
| Random Forest | Default (0.5) | 0.96 | 0.74 | 0.84 |
| Random Forest | **Optimized (0.430)** | 0.93 (↓0.03) | **0.84** (↑0.10) | 0.88 |
| XGBoost | Default (0.5) | 0.89 | 0.84 | 0.86 |
| XGBoost | **Optimized (0.233)** | 0.86 (↓0.03) | **0.89** (↑0.05) | 0.87 |

<!-- 📸 PASTE SCREENSHOT: Confusion matrices for both optimized models -->
![Confusion Matrices](assets/confusion_matrices_optimized.png)

> **Outcome:** Both models successfully traded ~3% precision for meaningful recall gains. XGBoost at threshold 0.233 achieves the highest recall (0.89) — catching **150 out of 168 actual churners** in the test set.

---

### Recommended Model: **XGBoost @ threshold 0.233**

| Why XGBoost | Detail |
|---|---|
| Highest recall | Catches 89% of actual churners |
| Strong precision | 86% of flagged customers are true churners |
| Strong F1 | 0.87 — best balance across both classes |
| Business fit | Minimises missed churners; intervention cost is lower than acquisition cost |

---

## 💡 Business Insights

1. **Prioritise long-tenure customers differently.** Customers with tenure > 75th percentile churn at 3.66%. Don't waste retention budget on them — focus on the high-risk 0–25th percentile segment (20%+ churn rate).

2. **Treat complaints as immediate triggers.** Complaint data correlates strongly with churn (r = 0.254). A complaint should automatically trigger a retention workflow.

3. **The Recency Paradox.** High DaySinceLastOrder is actually a sign of stability in this dataset. The real risk is "Recent Churn"—where customers leave shortly after a transaction. Strategy should shift from "re-engaging the silent" to "securing the active."

4. **Cashback works.** Higher cashback amounts are negatively correlated with churn (r = −0.141). Loyalty incentives have a measurable protective effect.

5. **New customers need a special playbook.** 264 records had `Tenure = 0` with prior order activity — a segment of "new but already active" customers that warrants its own analysis in the next iteration.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| `pandas` / `numpy` | Data loading, cleaning, and wrangling |
| `scikit-learn` | Preprocessing pipeline, Random Forest, metrics |
| `xgboost` | XGBoost classifier |
| `matplotlib` / `seaborn` | EDA visualisations and model evaluation plots |
| `uv` | Dependency and environment management |
| `Jupyter` | Interactive analysis notebook |

---

## 🚀 Getting Started

```bash
# Clone the repo
git clone <repo-url>
cd chrun-prediction-mvp

# Install dependencies (requires uv)
uv sync

# Launch the notebook
uv run jupyter notebook notebook/Customer_Churn_Prediction.ipynb
```

> **Python 3.12** is required (pinned in `.python-version`).

---

## 📁 Project Structure

```
├── notebook/
│   └── Customer_Churn_Prediction.ipynb   # Full analysis pipeline
├── main.py                                # Entry point (WIP)
├── pyproject.toml                         # Dependencies
└── README.md
```

---

*Analysis by Satya Sai Nandigam*
