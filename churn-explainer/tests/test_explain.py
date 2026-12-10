import pandas as pd

from src.data import FEATURES, clean
from src.explain import Reason, format_reason, global_importance, shap_values, top_reasons


def test_shap_values_one_column_per_feature(model, data) -> None:
    values = shap_values(model, data[FEATURES].head(5))
    assert list(values.columns) == FEATURES
    assert values.shape == (5, len(FEATURES))


def test_top_reasons_len_and_order(model, risky_customer) -> None:
    reasons = top_reasons(model, clean(pd.DataFrame([risky_customer])))
    assert len(reasons) == 3
    points = [abs(r.points) for r in reasons]
    assert points == sorted(points, reverse=True)


def test_top_reasons_month_to_month_increases_risk(model, risky_customer) -> None:
    reasons = top_reasons(model, clean(pd.DataFrame([risky_customer])))
    contract = [r for r in reasons if r.feature == "Contract"]
    assert contract and contract[0].points > 0


def test_format_reason_fr() -> None:
    text = format_reason(Reason("Contract", "Month-to-month", 0.18))
    assert "+18 pts" in text
    assert "Contrat" in text


def test_global_importance_sorted(model, data) -> None:
    imp = global_importance(model, data[FEATURES])
    assert set(imp.index) == set(FEATURES)
    assert imp.is_monotonic_decreasing
