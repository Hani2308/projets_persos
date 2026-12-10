import numpy as np
import pytest

from src.data import load_raw
from src.explain import Reason
from src.score import DEFAULT_ACTION, NO_ACTION, best_threshold, expected_cost, score_frame, score_one, suggest_action


def test_expected_cost_known_case() -> None:
    y = np.array([1, 0, 1])
    p = np.array([0.9, 0.6, 0.2])
    # 2 campaigns + 1 targeted churner lost anyway (70 %) + 1 missed churner
    assert expected_cost(y, p, 0.5) == pytest.approx(2 * 50 + 0.7 * 500 + 1 * 500)
    assert expected_cost(y, p, 0.5, success_rate=1.0) == 2 * 50 + 1 * 500


def test_best_threshold_matches_break_even_on_calibrated_data() -> None:
    # Break-even risk = campaign / (success_rate * loss) = 50 / 150 = 0.33
    rng = np.random.default_rng(0)
    p = rng.random(20_000)
    y = (rng.random(20_000) < p).astype(int)
    assert 0.28 <= best_threshold(y, p) <= 0.38


def test_best_threshold_minimizes_cost() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.4 + rng.random(500) * 0.6, 0, 1)
    t = best_threshold(y, p)
    assert expected_cost(y, p, t) <= expected_cost(y, p, 0.5)
    assert expected_cost(y, p, t) <= expected_cost(y, p, 0.3)


def test_best_threshold_campaign_too_expensive() -> None:
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.6, 0.2, 0.1])
    assert best_threshold(y, p, cost_campaign=600, cost_loss=500) == 1.0


def test_score_one_valid_output(model, risky_customer) -> None:
    out = score_one(model, risky_customer, threshold=0.33)
    assert 0 <= out["proba"] <= 1
    assert out["at_risk"] is (out["proba"] >= 0.33)
    assert len(out["reasons"]) == 3
    assert isinstance(out["action"], str) and out["action"]


def test_score_one_tenure_zero(model, risky_customer) -> None:
    out = score_one(model, {**risky_customer, "tenure": 0, "TotalCharges": ""}, threshold=0.33)
    assert 0 <= out["proba"] <= 1
    assert len(out["reasons"]) == 3


def test_score_frame_sorted_and_columns(model) -> None:
    raw = load_raw().head(50)
    out = score_frame(model, raw, threshold=0.33)
    assert list(out.columns) == ["customerID", "churn_proba", "at_risk", "reason_1", "action"]
    assert out["churn_proba"].is_monotonic_decreasing
    assert len(out) == 50


def test_score_frame_missing_columns_raises(model) -> None:
    raw = load_raw().head(5).drop(columns=["Contract", "tenure"])
    with pytest.raises(ValueError, match="Contract"):
        score_frame(model, raw, threshold=0.33)


def test_score_frame_extra_and_target_columns_ok(model) -> None:
    raw = load_raw().head(5).assign(foo=1)  # Churn column is still present
    assert len(score_frame(model, raw, threshold=0.33)) == 5


def test_score_frame_unknown_category_ok(model) -> None:
    raw = load_raw().head(5).assign(Contract="Three year")
    out = score_frame(model, raw, threshold=0.33)
    assert out["churn_proba"].between(0, 1).all()


def test_suggest_action_month_to_month() -> None:
    assert "contrat" in suggest_action([Reason("Contract", "Month-to-month", 0.1)]).lower()


def test_suggest_action_ignores_reasons_that_lower_risk() -> None:
    assert suggest_action([Reason("Contract", "Month-to-month", -0.1)]) == DEFAULT_ACTION


def test_no_action_below_threshold(model, risky_customer) -> None:
    assert score_one(model, risky_customer, threshold=1.0)["action"] == NO_ACTION
    out = score_frame(model, load_raw().head(20), threshold=1.0)
    assert (out["action"] == NO_ACTION).all()
