import pandas as pd
import pytest

from src.data import FEATURES, TARGET, clean, load_raw, make_preprocessor


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return clean(load_raw())


def test_clean_total_charges_blank_becomes_zero(df: pd.DataFrame) -> None:
    assert df["TotalCharges"].dtype == float
    assert (df.loc[df["tenure"] == 0, "TotalCharges"] == 0.0).all()
    assert df["TotalCharges"].notna().all()


def test_clean_target_binary(df: pd.DataFrame) -> None:
    assert set(df[TARGET].unique()) == {0, 1}
    assert df[TARGET].mean() == pytest.approx(0.265, abs=0.005)


def test_clean_columns(df: pd.DataFrame) -> None:
    assert list(df.columns) == FEATURES + ["TotalCharges", TARGET]


def test_tree_preprocessor_unknown_category_is_nan(df: pd.DataFrame) -> None:
    x = df[FEATURES].head(1).copy()
    x["Contract"] = "Three year"
    out = make_preprocessor("tree").fit_transform(x)
    assert pd.isna(out["Contract"].iloc[0])


def test_linear_preprocessor_no_nan(df: pd.DataFrame) -> None:
    out = make_preprocessor("linear").fit_transform(df[FEATURES])
    assert out.shape[0] == 7043
    assert not pd.isna(out).any()


def test_clean_without_total_charges(df: pd.DataFrame) -> None:
    raw = load_raw().head(3).drop(columns=["TotalCharges", TARGET])
    out = clean(raw)
    assert list(out.columns) == FEATURES + ["TotalCharges"]
