from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import PredefinedSplit, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "postings.parquet"
MODEL_PATH = ROOT / "models" / "official_mp" / "model.joblib"

SEED = 42
TARGET = "fraudulent"
TEXT_COL = "text_tfidf"
FLAG_COLS = ["has_company_logo", "has_company_profile"]
CAT_COLS = ["employment_type", "required_experience", "required_education",
            "industry", "function", "country", "state"]
C_VALUES = [1, 3, 10, 30, 100]


def make_pipeline(C):
    features = ColumnTransformer([
        ("text", TfidfVectorizer(ngram_range=(1, 2), max_features=50_000, sublinear_tf=True), TEXT_COL),
        ("flags", "passthrough", FLAG_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])
    model = LogisticRegression(C=C, class_weight="balanced", solver="liblinear", max_iter=2000, random_state=SEED)
    return Pipeline([("features", features), ("model", model)])


def best_threshold(y_true, proba):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return thresholds[np.nanargmax(f1[:-1])]


def main():
    df = pd.read_parquet(DATA_PATH)
    dev = df[df["split"] != "test"].reset_index(drop=True)
    y_dev = dev[TARGET]
    cv = PredefinedSplit(dev["fold"].to_numpy())

    scores = {}
    for C in C_VALUES:
        scores[C] = cross_val_score(make_pipeline(C), dev, y_dev, cv=cv, scoring="average_precision", n_jobs=5)
        print(f"C = {C:>3}: PR-AUC {scores[C].mean():.3f} ± {scores[C].std():.3f} (5 parts of dev)")
    best_C = max(scores, key=lambda C: scores[C].mean())

    oof = cross_val_predict(make_pipeline(best_C), dev, y_dev, cv=cv, method="predict_proba", n_jobs=5)[:, 1]
    threshold = best_threshold(y_dev, oof)
    model = make_pipeline(best_C).fit(dev, y_dev)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold, "C": best_C}, MODEL_PATH)
    print(f"Chosen C = {best_C}, cut-off {threshold:.3f} (best F1 on dev, out-of-fold)")
    print(f"Saved to {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
