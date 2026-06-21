import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# ============================================================
# CONSTANTS
# ============================================================
ID_COL, TARGET_COL = "customer_id", "target"
TOP_FRAC = 0.20                    # 800/4000 = 20%

# ============================================================
# LOAD
# ============================================================
def load_data(path, has_target=True):
    df = pd.read_csv(path, sep=",").rename(columns={"ID": ID_COL})
    n = 86 if has_target else 85
    df = df.rename(columns={str(i): f"f{i}" for i in range(1, n + 1)})
    if has_target:
        df = df.rename(columns={"f86": TARGET_COL})
    return df

# ============================================================
# EVALUATE
# ============================================================
def evaluate(y_true, y_score, top_frac=TOP_FRAC):
    """AUC (chất lượng thứ hạng toàn cục) + số positive bắt được ở top-k + lift."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    k = int(round(top_frac * n))
    top_idx = np.argsort(-y_score)[:k]          # lấy k điểm cao nhất
    pos_in_top = int(y_true[top_idx].sum())
    base_rate = y_true.mean()
    lift = (pos_in_top / k) / base_rate if base_rate > 0 else np.nan
    return {"auc": roc_auc_score(y_true, y_score),
            "pos_at_top": pos_in_top, "k": k, "lift_at_top": lift}

# ============================================================
# CV RUNNER — Train and evaluate model with StratifiedGroupKFold
# ============================================================
def run_cv(make_model, X, y, groups, n_splits=5, seed=42, top_frac=TOP_FRAC):
    """
    make_model: hàm KHÔNG tham số trả về model mới (để mỗi fold fit từ đầu).
    Trả về DataFrame metric theo từng fold.
    """
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows = []
    for fold, (tr, va) in enumerate(cv.split(X, y, groups)):
        model = make_model()
        model.fit(X.iloc[tr], y[tr])
        score = model.predict_proba(X.iloc[va])[:, 1]
        m = evaluate(y[va], score, top_frac)
        m["fold"] = fold
        rows.append(m)
    return pd.DataFrame(rows).set_index("fold")

def summarize(res, name=""):
    """In gọn mean ± std cho 3 thước đo."""
    print(f"[{name}] AUC={res['auc'].mean():.4f}±{res['auc'].std():.4f} | "
          f"pos@top={res['pos_at_top'].mean():.1f}±{res['pos_at_top'].std():.1f} | "
          f"lift={res['lift_at_top'].mean():.2f}±{res['lift_at_top'].std():.2f}")
    return res

# ============================================================
# MODEL FACTORIES
# ============================================================
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from scipy.stats import rankdata

SEED = 42

def make_logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

def make_xgb():
    return XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=4,
                         subsample=0.8, colsample_bytree=0.8,
                         eval_metric="auc", random_state=SEED, n_jobs=-1)

def make_lgbm():
    return LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                          subsample=0.8, colsample_bytree=0.8,
                          random_state=SEED, n_jobs=-1, verbose=-1)

ENSEMBLE_MODELS = {"LogReg": make_logreg, "XGBoost": make_xgb, "LightGBM": make_lgbm}

def fit_ensemble(X, y, models=ENSEMBLE_MODELS):
    """Fit tất cả model trên TOÀN BỘ train. Trả về dict model đã fit."""
    fitted = {}
    for name, mk in models.items():
        m = mk(); m.fit(X, y); fitted[name] = m
    return fitted

def predict_ensemble(fitted, X):
    """Rank-average xác suất của các model -> điểm ensemble (càng cao càng dễ mua)."""
    ranks = [rankdata(m.predict_proba(X)[:, 1]) for m in fitted.values()]
    return np.mean(ranks, axis=0)