import pandas as pd
from pathlib import Path

# Path to processed telecom dataset
DATA_PATH = Path("data/processed/telco_processed.csv")


def load_data():
    """
    Load the processed telecom customer dataset.
    """
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Processed dataset not found. Run transform.py first."
        )

    return pd.read_csv(DATA_PATH)


def total_customers(df):
    """
    Return the total number of customers.
    """
    return len(df)


def churned_customers(df):
    """
    Return the number of churned customers.
    """
    return int(df["churn_flag"].sum())


def churn_rate(df):
    """
    Calculate the customer churn percentage.
    """
    total = len(df)

    if total == 0:
        return 0.0

    churned = df["churn_flag"].sum()

    return round((churned / total) * 100, 2)


def average_monthly_charges(df):
    """
    Calculate average monthly customer charges.
    """
    if df.empty:
        return 0.0

    return round(df["MonthlyCharges"].mean(), 2)


def churn_by_contract(df):
    """
    Calculate churn percentage for each contract type.
    """
    return (
        df.groupby("Contract")["churn_flag"]
        .mean()
        .mul(100)
        .round(2)
    )


def churn_by_tenure(df):
    """
    Calculate churn percentage by tenure group.
    """
    return (
        df.groupby("tenure_group", observed=True)["churn_flag"]
        .mean()
        .mul(100)
        .round(2)
    )


def generate_summary(df):
    """
    Generate a dictionary containing key churn metrics.
    """
    return {
        "total_customers": total_customers(df),
        "churned_customers": churned_customers(df),
        "churn_rate": churn_rate(df),
        "average_monthly_charges": average_monthly_charges(df)
    }


if __name__ == "__main__":
    df = load_data()

    print("Telecom Customer Churn Analytics")
    print("--------------------------------")

    summary = generate_summary(df)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nChurn by Contract:")
    print(churn_by_contract(df))

    print("\nChurn by Tenure:")
    print(churn_by_tenure(df))
