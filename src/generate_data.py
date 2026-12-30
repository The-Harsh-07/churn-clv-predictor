import os
import numpy as np
import pandas as pd


def generate_dataset(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(1, 73, size=n_samples)
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.55, 0.25, 0.20],
    )
    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No"], size=n_samples, p=[0.45, 0.35, 0.20]
    )
    tech_support = rng.choice(["Yes", "No"], size=n_samples, p=[0.30, 0.70])
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n_samples,
    )
    support_tickets = rng.poisson(lam=1.8, size=n_samples)

    base_charge = np.where(
        internet_service == "Fiber optic",
        75,
        np.where(internet_service == "DSL", 45, 20),
    )
    support_addon = np.where(tech_support == "Yes", 12, 0)
    monthly_charges = np.round(
        np.clip(base_charge + support_addon + rng.normal(0, 10, n_samples), 18, 120),
        2,
    )

    logit = (
        -1.2
        + np.where(contract_type == "Month-to-month", 1.3, 0)
        + np.where(contract_type == "Two year", -1.4, 0)
        + np.where(internet_service == "Fiber optic", 0.5, 0)
        + np.where(tech_support == "No", 0.4, -0.3)
        + np.where(payment_method == "Electronic check", 0.4, 0)
        + 0.25 * support_tickets
        - 0.03 * tenure_months
        + 0.015 * (monthly_charges - 50)
    )
    churn_prob = 1 / (1 + np.exp(-logit))
    churn = (rng.random(n_samples) < churn_prob).astype(int)

    expected_months_left = np.where(
        contract_type == "Two year",
        24,
        np.where(contract_type == "One year", 14, 7),
    )
    clv = (
        monthly_charges * (tenure_months * 0.4 + expected_months_left)
        * np.where(churn == 1, 0.7, 1.15)
        + rng.normal(0, 150, n_samples)
    )
    clv = np.round(np.clip(clv, 100, 10000), 2)

    df = pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "contract_type": contract_type,
            "internet_service": internet_service,
            "tech_support": tech_support,
            "payment_method": payment_method,
            "support_tickets": support_tickets,
            "monthly_charges": monthly_charges,
            "churn": churn,
            "clv": clv,
        }
    )

    os.makedirs("data", exist_ok=True)
    output_path = "data/telecom_customers.csv"
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path} ({len(df)} rows)")
    return df


if __name__ == "__main__":
    generate_dataset()
