# VPB Test — AIA Insurance Propensity Model

Predict which customers are most likely to purchase AIA caravan insurance (mobile home insurance). The top 800 most likely customers from a 4,000-person test set are selected as the final submission.


---

## Project Structure

```
vpb_test/
├── data/
│   └── raw/
│       ├── train_data.txt      # 5,822 customers with purchase label (column 86)
│       └── test_data.txt       # 4,000 customers without label
│
├── notebooks/
│   ├── 01_eda.ipynb            # Exploratory data analysis & data quality check
│   ├── 02_modeling.ipynb       # Model training, cross-validation & ensemble
│   └── 03_explanation.ipynb    # SHAP-based feature importance & customer profiling
│
├── src/
│   ├── __init__.py
│   ├── model.py                # Core utilities: data loading, CV runner, model factories, ensemble
│   └── predict.py              # Entry point: trains ensemble on full data, outputs submission file
│
├── outputs/
│   ├── ensemble_models.joblib  # Serialized fitted ensemble (LogReg + XGBoost + LightGBM)
│   └── submission_800.txt      # Final output: 800 selected customer IDs
│
├── docs/
│   ├── AI DATA SCIENTIST CHALLENGE.PDF   # Problem statement
│   └── attributes_description.pdf        # Feature dictionary (85 features)
│
└── requirements.txt            # Python dependencies
```

---

## Data

| File | Rows | Columns | Notes |
|---|---|---|---|
| `train_data.txt` | 5,822 | 87 | `ID` + 85 features (`1`–`85`) + `target` (`86`) |
| `test_data.txt` | 4,000 | 86 | `ID` + 85 features, no label |

**Features (85 total)** are pre-binned integer values covering three groups:

- **Sociodemographic** (f1–f42): customer subtype, household size, age, religion, education, occupation, social class, income band, etc.
- **Product contribution** (f43–f64): premium contribution level per insurance product type (car, fire, life, motorcycle, etc.)
- **Policy count** (f65–f85): number of active policies per product type

**Target**: binary — `1` if the customer purchased AIA caravan insurance, `0` otherwise. Class imbalance: ~6% positive rate (348 buyers / 5,822 total).

---

## Notebooks

### `01_eda.ipynb` — Exploratory Analysis
- Data quality report: null check, full duplicates (602 rows), feature-level duplicates (1,161 rows), label conflicts (115 rows across 49 groups)
- Feature distribution and buy-rate analysis per feature level
- Customer persona profiling: "Driven Growers" (13.1% buy rate, 2.2× baseline) and "Successful hedonists" (8.7%) are the two highest-value segments

### `02_modeling.ipynb` — Modeling
- Trains three models with `StratifiedGroupKFold` (5 folds, grouped by feature fingerprint to handle label-conflict rows):
  - Logistic Regression (with `StandardScaler`)
  - XGBoost
  - LightGBM
- Builds a **rank-average ensemble** from all three models
- Evaluation metric: AUC + number of positives captured in top 20% (`pos@top`) + lift

| Model | AUC | pos@top (mean) | Lift |
|---|---|---|---|
| Logistic Regression | 0.7377 | 36.0 | 2.58× |
| XGBoost | 0.7509 | 35.2 | 2.53× |
| LightGBM | 0.7380 | 33.4 | 2.40× |
| **Ensemble** | **0.7576** | **36.0** | **2.58×** |

### `03_explanation.ipynb` — SHAP Analysis & Customer Profiling
- Computes SHAP values for XGBoost and LightGBM (Spearman rank correlation between the two: 0.936 — strong agreement)
- SHAP summary plot and dependence plots for top features
- Waterfall plots for individual high-probability customers
- Feature group importance breakdown:

| Group | % of total |SHAP| |
|---|---|
| Insurance ownership behavior | 54.3% |
| Financial / income | 26.6% |
| Demographics / persona | 19.1% |

---

## Source Code (`src/`)

### `model.py`
Core library used by both notebooks and the prediction script.

| Function / Object | Description |
|---|---|
| `load_data(path, has_target)` | Reads CSV, renames `ID` → `customer_id`, numbers columns `f1`–`f85` (+ `target`) |
| `evaluate(y_true, y_score)` | Returns AUC, `pos@top-20%`, and lift |
| `run_cv(make_model, X, y, groups)` | 5-fold `StratifiedGroupKFold` CV; returns per-fold metrics DataFrame |
| `summarize(res, name)` | Prints mean ± std for AUC, pos@top, and lift |
| `make_logreg()` | `StandardScaler` + `LogisticRegression` pipeline |
| `make_xgb()` | `XGBClassifier` (300 trees, lr=0.03, max_depth=4) |
| `make_lgbm()` | `LGBMClassifier` (300 trees, lr=0.03, num_leaves=15) |
| `fit_ensemble(X, y)` | Fits all three models on the full training set |
| `predict_ensemble(fitted, X)` | Rank-averages probabilities across models → ensemble score |

### `predict.py`
Standalone script that produces the final submission.

```bash
python src/predict.py
```

Steps:
1. Loads `data/raw/train_data.txt` and `data/raw/test_data.txt`
2. Fits the ensemble (LogReg + XGBoost + LightGBM) on the **full** training set
3. Saves the fitted models to `outputs/ensemble_models.joblib`
4. Scores all 4,000 test customers, selects top 800 by ensemble rank
5. Writes `outputs/submission_800.txt` — one customer ID per line

---

## Setup

```bash
pip install -r requirements.txt
```

**Key dependencies:** `scikit-learn`, `xgboost`, `lightgbm`, `shap`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `joblib`

**Python version:** 3.11 (tested with Anaconda environment `py311DS`)

---

## Key Findings

- **Insurance ownership is the strongest predictor** (54% of SHAP importance). Customers who already hold car or fire insurance buy at 9–12%, versus 2–4% for those without.
- **Income and purchasing power** are the second driver — higher financial capacity correlates with higher propensity, though the very top income band shows a slight dip (small sample).
- **Age is not predictive** — buy rate is flat (~6%) across all working-age groups.
- **Best personas:** "Driven Growers" (13.1% buy rate, n=502) and "Successful hedonists" (8.7%).
- **Avoid:** farmers, career loners, retirees — all below 2% buy rate.
- **Recommended targeting priority:** existing car/fire insurance holders with mid-to-high premium contributions, regardless of age.