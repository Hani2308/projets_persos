"""Business-cost threshold and customer scoring."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data import FEATURES, ID_COL, ROOT, clean
from src.explain import Reason, format_reason, reason_points, top_reasons

COST_CAMPAIGN = 50.0
COST_LOSS = 500.0
SUCCESS_RATE = 0.3


def expected_cost(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float,
    cost_campaign: float = COST_CAMPAIGN,
    cost_loss: float = COST_LOSS,
    success_rate: float = SUCCESS_RATE,
) -> float:
    """Every targeted customer costs a campaign; every churner not retained costs a lost customer.

    A campaign retains a targeted churner with probability `success_rate`.
    """
    targeted = proba >= threshold
    churn = y_true == 1
    lost = (targeted & churn).sum() * (1 - success_rate) + (~targeted & churn).sum()
    return float(targeted.sum() * cost_campaign + lost * cost_loss)


def best_threshold(
    y_true: np.ndarray,
    proba: np.ndarray,
    cost_campaign: float = COST_CAMPAIGN,
    cost_loss: float = COST_LOSS,
    success_rate: float = SUCCESS_RATE,
) -> float:
    """Threshold minimising expected cost; ties go to the highest one (fewer campaigns)."""
    grid = np.round(np.linspace(0.01, 1.0, 100), 2)
    costs = np.array([expected_cost(y_true, proba, t, cost_campaign, cost_loss, success_rate) for t in grid])
    return float(grid[::-1][np.argmin(costs[::-1])])


# --- scoring -------------------------------------------------------------------

DEFAULT_ACTION = "Contact par un conseiller"
NO_ACTION = "Aucune action (risque sous le seuil)"
# Business rules: (feature, value or None for any value) -> retention action.
# Only reasons that *raise* the risk trigger an action.
ACTIONS: dict[tuple[str, str | None], str] = {
    ("Contract", "Month-to-month"): "Proposer un contrat 1 an avec remise",
    ("tenure", None): "Appel d'accueil pour accompagner les premiers mois",
    ("InternetService", "Fiber optic"): "Vérifier la qualité fibre et proposer un geste commercial",
    ("TechSupport", "No"): "Offrir 3 mois de support technique",
    ("OnlineSecurity", "No"): "Offrir 3 mois de sécurité en ligne",
    ("OnlineBackup", "No"): "Offrir 3 mois de sauvegarde en ligne",
    ("PaymentMethod", "Electronic check"): "Inciter au prélèvement automatique",
    ("MonthlyCharges", None): "Proposer une offre ajustée au budget",
    ("SeniorCitizen", "1"): "Appel d'un conseiller dédié aux seniors",
    ("PaperlessBilling", "Yes"): "Envoyer un récapitulatif clair des avantages de l'offre",
}


def suggest_action(reasons: list[Reason]) -> str:
    """Action of the strongest risk-raising reason that has a rule."""
    for r in reasons:
        if r.points <= 0:
            continue
        action = ACTIONS.get((r.feature, r.value)) or ACTIONS.get((r.feature, None))
        if action:
            return action
    return DEFAULT_ACTION


def load_model(path: Path = ROOT / "models" / "model.joblib") -> Pipeline:
    return joblib.load(path)


def validate_columns(df: pd.DataFrame) -> None:
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {', '.join(missing)}")


def score_one(model: Pipeline, row: dict, threshold: float) -> dict:
    x = clean(pd.DataFrame([row]))
    proba = float(model.predict_proba(x[FEATURES])[0, 1])
    reasons = top_reasons(model, x)
    at_risk = proba >= threshold
    action = suggest_action(reasons) if at_risk else NO_ACTION
    return {"proba": proba, "at_risk": at_risk, "reasons": reasons, "action": action}


def score_frame(model: Pipeline, df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Score a raw customer table, riskiest first."""
    validate_columns(df)
    X = clean(df).reset_index(drop=True)
    points = reason_points(model, X)
    proba = model.predict_proba(X[FEATURES])[:, 1]
    top = np.argsort(-points.abs().to_numpy(), axis=1)[:, :3]
    reasons = [
        [Reason(FEATURES[j], str(X.iat[i, X.columns.get_loc(FEATURES[j])]), float(points.iat[i, j])) for j in row]
        for i, row in enumerate(top)
    ]
    at_risk = proba >= threshold
    out = pd.DataFrame(
        {
            "churn_proba": proba.round(3),
            "at_risk": at_risk,
            "reason_1": [format_reason(r[0]) for r in reasons],
            "action": [suggest_action(r) if risk else NO_ACTION for r, risk in zip(reasons, at_risk)],
        }
    )
    if ID_COL in df.columns:
        out.insert(0, ID_COL, df[ID_COL].to_numpy())
    return out.sort_values("churn_proba", ascending=False, ignore_index=True)
