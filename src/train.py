import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    classification_report,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.generate_data import generate_dataset

NUMERIC_FEATURES = ["tenure_months", "support_tickets", "monthly_charges"]
CATEGORICAL_FEATURES = [
    "contract_type",
    "internet_service",
    "tech_support",
    "payment_method",
]


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def train_models():
    data_path = "data/telecom_customers.csv"
    if not os.path.exists(data_path):
        df = generate_dataset()
    else:
        df = pd.read_csv(data_path)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_class = df["churn"]
    y_reg = df["clv"]

    X_train, X_test, yc_train, yc_test, yr_train, yr_test = train_test_split(
        X, y_class, y_reg, test_size=0.2, random_state=42, stratify=y_class
    )

    clf_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
                ),
            ),
        ]
    )
    clf_pipeline.fit(X_train, yc_train)
    yc_pred = clf_pipeline.predict(X_test)
    yc_prob = clf_pipeline.predict_proba(X_test)[:, 1]

    print("\n--- Classification Model (Churn) ---")
    print(f"ROC-AUC: {roc_auc_score(yc_test, yc_prob):.4f}")
    print(classification_report(yc_test, yc_pred))

    reg_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200, max_depth=12, random_state=42, n_jobs=-1
                ),
            ),
        ]
    )
    reg_pipeline.fit(X_train, yr_train)
    yr_pred = reg_pipeline.predict(X_test)

    print("\n--- Regression Model (CLV) ---")
    print(f"MAE: ${mean_absolute_error(yr_test, yr_pred):.2f}")
    print(f"R2 Score: {r2_score(yr_test, yr_pred):.4f}")

    os.makedirs("models", exist_ok=True)
    joblib.dump(clf_pipeline, "models/churn_classifier.joblib")
    joblib.dump(reg_pipeline, "models/clv_regressor.joblib")
    print("\nModels saved to models/ successfully.")


if __name__ == "__main__":
    train_models()
