import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.data import FEATURES, TARGET, clean, load_raw
from src.train import build_model


@pytest.fixture(scope="session")
def data() -> pd.DataFrame:
    return clean(load_raw())


@pytest.fixture(scope="session")
def model(data: pd.DataFrame) -> Pipeline:
    return build_model("logreg").fit(data[FEATURES], data[TARGET])


@pytest.fixture
def risky_customer() -> dict:
    """A new fiber customer on a monthly contract, paying by electronic check."""
    return {
        "gender": "Female", "SeniorCitizen": "0", "Partner": "No", "Dependents": "No",
        "tenure": 1, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 75.0, "TotalCharges": 75.0,
    }
