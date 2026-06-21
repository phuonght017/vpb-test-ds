"""
Generate submission file: 800 customer IDs with the highest likelihood of purchasing AIA.
Run:  python src/predict.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model import (ID_COL, TARGET_COL, load_data,
                       fit_ensemble, predict_ensemble)

N_SELECT = 800
TRAIN_PATH = ROOT / "data" / "raw" / "train_data.txt"
TEST_PATH  = ROOT / "data" / "raw" / "test_data.txt"
OUT_DIR    = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

def main():
    train = load_data(TRAIN_PATH, has_target=True)
    test  = load_data(TEST_PATH,  has_target=False)
    feature_cols = [c for c in train.columns if c not in (ID_COL, TARGET_COL)]

    # đồng bộ thứ tự cột train/test (phòng lệch cột âm thầm)
    X_train = train[feature_cols]
    y_train = train[TARGET_COL].values
    X_test  = test[feature_cols]

    # fit ensemble trên TOÀN BỘ train
    fitted = fit_ensemble(X_train, y_train)

    # lưu model để notebook explanation dùng lại
    joblib.dump(fitted, OUT_DIR / "ensemble_models.joblib")

    # chấm điểm test, lấy 800 ID cao nhất
    scores = predict_ensemble(fitted, X_test)
    top_idx = np.argsort(-scores)[:N_SELECT]
    top_ids = test[ID_COL].values[top_idx]

    # ghi submission: 800 dòng, mỗi dòng 1 ID
    sub_path = OUT_DIR / "submission_800.txt"
    pd.Series(top_ids).to_csv(sub_path, index=False, header=False)

    assert len(top_ids) == N_SELECT and len(set(top_ids)) == N_SELECT, "ID không đủ/không unique!"
    print(f"Saved {len(top_ids)} ID -> {sub_path}")
    print(f"Saved model -> {OUT_DIR/'ensemble_models.joblib'}")

if __name__ == "__main__":
    main()