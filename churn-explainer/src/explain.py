"""SHAP explanations for the logistic regression, grouped back to the original columns."""

from functools import lru_cache
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from src.data import CATEGORIES, FEATURES, NUM_COLS, clean, load_raw


class Reason(NamedTuple):
    feature: str
    value: str
    points: float  # signed change in churn probability, e.g. 0.18 = +18 points


LABELS: dict[str, dict[str, str]] = {
    "fr": {
        "gender": "Genre", "SeniorCitizen": "Senior", "Partner": "En couple",
        "Dependents": "Personnes à charge", "tenure": "Ancienneté (mois)",
        "PhoneService": "Téléphone", "MultipleLines": "Lignes multiples",
        "InternetService": "Internet", "OnlineSecurity": "Sécurité en ligne",
        "OnlineBackup": "Sauvegarde en ligne", "DeviceProtection": "Protection appareil",
        "TechSupport": "Support technique", "StreamingTV": "Streaming TV",
        "StreamingMovies": "Streaming films", "Contract": "Contrat",
        "PaperlessBilling": "Facture dématérialisée", "PaymentMethod": "Paiement",
        "MonthlyCharges": "Facture mensuelle", "TotalCharges": "Total facturé",
    },
    "en": {
        "SeniorCitizen": "Senior", "tenure": "Tenure (months)", "PhoneService": "Phone",
        "MultipleLines": "Multiple lines", "InternetService": "Internet",
        "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
        "DeviceProtection": "Device protection", "TechSupport": "Tech support",
        "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
        "PaperlessBilling": "Paperless billing", "PaymentMethod": "Payment",
        "MonthlyCharges": "Monthly charges", "TotalCharges": "Total charges",
    },
}
VALUES_FR = {
    "Yes": "oui", "No": "non", "0": "non", "1": "oui", "Month-to-month": "mensuel",
    "One year": "1 an", "Two year": "2 ans", "Fiber optic": "fibre", "No internet service": "sans internet",
    "No phone service": "sans téléphone", "Electronic check": "chèque électronique",
    "Mailed check": "chèque postal", "Bank transfer (automatic)": "virement automatique",
    "Credit card (automatic)": "carte bancaire automatique", "Female": "femme", "Male": "homme",
}

# Original column behind each transformed column, in the ColumnTransformer's output order.
_SOURCE = [col for col, values in CATEGORIES.items() for _ in values] + NUM_COLS


@lru_cache(maxsize=4)
def _explainer(model: Pipeline) -> shap.LinearExplainer:
    # Background = the full dataset, so contributions are relative to the average customer.
    background = model[:-1].transform(clean(load_raw())[FEATURES])
    return shap.LinearExplainer(model[-1], shap.maskers.Independent(background, max_samples=len(background)))


def shap_values(model: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Log-odds contributions, one column per original feature (one-hot columns summed)."""
    values = _explainer(model).shap_values(model[:-1].transform(X[FEATURES]))
    return pd.DataFrame(values, columns=_SOURCE, index=X.index).T.groupby(level=0).sum().T[FEATURES]


def reason_points(model: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Per-feature contributions in probability points.

    points = p - sigmoid(logit - phi): how much lower the risk would be without that contribution.
    """
    phi = shap_values(model, X)
    p = model.predict_proba(X[FEATURES])[:, 1][:, None]
    logit = np.log(p / (1 - p))
    return p - 1 / (1 + np.exp(-(logit - phi)))


def top_reasons(model: Pipeline, x: pd.DataFrame, k: int = 3) -> list[Reason]:
    """Top-k reasons for a single customer, by absolute impact."""
    points = reason_points(model, x).iloc[0]
    top = points.abs().sort_values(ascending=False).index[:k]
    return [Reason(f, str(x[f].iloc[0]), float(points[f])) for f in top]


def format_reason(r: Reason, lang: Literal["fr", "en"] = "fr") -> str:
    label = LABELS[lang].get(r.feature, r.feature)
    value = VALUES_FR.get(r.value, r.value) if lang == "fr" else r.value
    if r.feature in NUM_COLS:
        value = f"{float(r.value):g}"
    sep = " : " if lang == "fr" else ": "
    return f"{label}{sep}{value} ({r.points * 100:+.0f} pts)"


def global_importance(model: Pipeline, X: pd.DataFrame) -> pd.Series:
    return shap_values(model, X).abs().mean().sort_values(ascending=False)
