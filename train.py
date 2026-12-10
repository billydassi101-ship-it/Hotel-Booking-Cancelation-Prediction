"""Train the hotel booking cancellation model and save it to artifacts/model_bundle.joblib.

Usage:
    python train.py
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from preprocessing import (
    CATEGORICAL_COLUMNS,
    TARGET,
    apply_fitted_transforms,
    clean_raw_data,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "hotel_bookings.csv"
ARTIFACT_PATH = ROOT / "artifacts" / "model_bundle.joblib"
RANDOM_STATE = 0


def main() -> None:
    # 1. Load and clean (row-level operations only)
    df = clean_raw_data(pd.read_csv(DATA_PATH))
    print(f"Dataset after cleaning: {df.shape[0]} rows, {df.shape[1]} columns")

    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    # 2. Split BEFORE computing any statistic (prevents data leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # 3. Statistics learned on the training set only
    adr_median = float(X_train["adr"].median())
    country_freq_map = {k: int(v) for k, v in X_train["country"].value_counts().items()}
    default_country_freq = float(min(country_freq_map.values())) if country_freq_map else 0.0

    X_train = apply_fitted_transforms(X_train, country_freq_map, default_country_freq, adr_median)
    X_test = apply_fitted_transforms(X_test, country_freq_map, default_country_freq, adr_median)

    feature_columns = list(X_train.columns)
    numeric_columns = [c for c in feature_columns if c not in CATEGORICAL_COLUMNS]

    # 4. Pipeline: one-hot encoding + XGBoost (best model from the notebook)
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL_COLUMNS),
            ("num", "passthrough", numeric_columns),
        ]
    )
    model = XGBClassifier(
        n_estimators=350,
        learning_rate=0.1,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.9,
        scale_pos_weight=1.70,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
    )
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])

    print("Training XGBoost pipeline...")
    pipeline.fit(X_train, y_train)

    # 5. Evaluation on the test set
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    print("\nTest set metrics (class 1 = canceled)")
    print("-" * 40)
    print(f"F1-score : {f1_score(y_test, y_pred):.4f}")
    print(f"ROC AUC  : {roc_auc_score(y_test, y_proba):.4f}")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")

    # 6. Save the bundle
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": pipeline,
        "country_freq_map": country_freq_map,
        "default_country_freq": default_country_freq,
        "adr_median": adr_median,
        "feature_columns": feature_columns,
    }
    joblib.dump(bundle, ARTIFACT_PATH)
    print(f"\nModel bundle saved to {ARTIFACT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
