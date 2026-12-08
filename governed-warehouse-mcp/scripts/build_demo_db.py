"""Build data/telco.duckdb from the public IBM Telco Customer Churn dataset (7,043 subscribers).

The dataset has no contact details, so phone_number and email are generated (fake,
deterministic) to give the restricted-column rules something to protect.
"""
import hashlib
import urllib.request
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"


def main():
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    csv = data / "telco.csv"
    if not csv.exists():
        urllib.request.urlretrieve(URL, csv)
    db = data / "telco.duckdb"
    db.unlink(missing_ok=True)
    con = duckdb.connect(str(db))
    con.create_function("fake_phone", lambda s: "+2126" + str(int(hashlib.sha1(s.encode()).hexdigest(), 16))[:8], [str], str)
    con.execute(f"CREATE TEMP TABLE raw AS SELECT * FROM read_csv('{csv}', header=true, nullstr=' ')")
    con.execute("""
        CREATE TABLE customers AS SELECT
            customerID AS customer_id, gender, SeniorCitizen = 1 AS senior_citizen,
            Partner = 'Yes' AS partner, Dependents = 'Yes' AS dependents,
            fake_phone(customerID) AS phone_number,
            lower(replace(customerID, '-', '.')) || '@example.com' AS email
        FROM raw""")
    con.execute("""
        CREATE TABLE subscriptions AS SELECT
            customerID AS customer_id, Contract AS contract, tenure AS tenure_months,
            PaperlessBilling = 'Yes' AS paperless_billing, PaymentMethod AS payment_method,
            MonthlyCharges AS monthly_charges, TRY_CAST(TotalCharges AS DOUBLE) AS total_charges,
            Churn = 'Yes' AS churned
        FROM raw""")
    con.execute("""
        CREATE TABLE services AS SELECT
            customerID AS customer_id, PhoneService = 'Yes' AS phone_service, MultipleLines AS multiple_lines,
            InternetService AS internet_service, OnlineSecurity AS online_security, OnlineBackup AS online_backup,
            DeviceProtection AS device_protection, TechSupport AS tech_support,
            StreamingTV AS streaming_tv, StreamingMovies AS streaming_movies
        FROM raw""")
    for t in ("customers", "subscriptions", "services"):
        print(t, con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
    con.close()


if __name__ == "__main__":
    main()
