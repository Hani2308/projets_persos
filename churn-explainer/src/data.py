"""Load, clean and preprocess the IBM Telco Customer Churn dataset."""

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "telco_churn.csv"
TARGET = "Churn"
ID_COL = "customerID"

_YES_NO = ["No", "Yes"]
_INTERNET_ADDON = ["No", "No internet service", "Yes"]

# Allowed values per categorical column; anything else is treated as missing.
CATEGORIES: dict[str, list[str]] = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": ["0", "1"],
    "Partner": _YES_NO,
    "Dependents": _YES_NO,
    "PhoneService": _YES_NO,
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": _INTERNET_ADDON,
    "OnlineBackup": _INTERNET_ADDON,
    "DeviceProtection": _INTERNET_ADDON,
    "TechSupport": _INTERNET_ADDON,
    "StreamingTV": _INTERNET_ADDON,
    "StreamingMovies": _INTERNET_ADDON,
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": _YES_NO,
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}
# TotalCharges ~ tenure x MonthlyCharges: it is cleaned but left out of the model, because its
# collinearity with tenure split explanations into opposite signs for no gain (CV ROC-AUC -0.001).
NUM_COLS = ["tenure", "MonthlyCharges"]
FEATURES = list(CATEGORIES) + NUM_COLS


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return FEATURES + TotalCharges (+ TARGET as 0/1 if present), with numeric columns typed."""
    out = df.copy()
    for col in CATEGORIES:
        out[col] = out[col].astype(str).str.strip()
    out["TotalCharges"] = out.get("TotalCharges", np.nan)  # optional: not used by the model
    for col in NUM_COLS + ["TotalCharges"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    # Blank TotalCharges only occur for brand-new customers (tenure 0): nothing billed yet.
    out["TotalCharges"] = out["TotalCharges"].fillna(0.0)
    cols = FEATURES + ["TotalCharges"]
    if TARGET in out:
        out[TARGET] = (out[TARGET].astype(str).str.strip() == "Yes").astype(int)
        cols += [TARGET]
    return out[cols]


def _to_category(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for col, values in CATEGORIES.items():
        X[col] = pd.Categorical(X[col].where(X[col].isin(values)), categories=values)
    return X


def make_preprocessor(kind: Literal["linear", "tree"]) -> TransformerMixin:
    if kind == "tree":
        # LightGBM consumes pandas categoricals natively: one SHAP value per original column.
        return FunctionTransformer(_to_category)
    return ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(categories=list(CATEGORIES.values()), handle_unknown="ignore"),
                list(CATEGORIES),
            ),
            ("num", StandardScaler(), NUM_COLS),
        ],
        sparse_threshold=0,
    )
