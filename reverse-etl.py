import pandas as pd
from pathlib import Path

# File paths
DATA_PATH = Path("data/processed/telco_processed.csv")
OUTPUT_DIR = Path("data/reverse_etl")

# Create output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    """
    Load processed telecom customer data.
    """
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Processed dataset not found. Run transform.py first."
        )

    return pd.read_csv(DATA_PATH)


def validate_data(df):
    """
    Validate required columns.
    """
    required_columns = [
        "customerID",
        "Churn",
        "churn_flag",
        "Contract",
        "MonthlyCharges"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )


def export_churned_customers(df):
    """
    Export customers who have churned.
    """
    churned_df = df[df["churn_flag"] == 1].copy()

    output_file = OUTPUT_DIR / "churned_customers.csv"

    churned_df.to_csv(output_file, index=False)

    print(f"Churned customers exported to: {output_file}")

    return churned_df


def export_active_customers(df):
    """
    Export customers who have not churned.
    """
    active_df = df[df["churn_flag"] == 0].copy()

    output_file = OUTPUT_DIR / "active_customers.csv"

    active_df.to_csv(output_file, index=False)

    print(f"Active customers exported to: {output_file}")

    return active_df


def export_churn_summary(df):
    """
    Generate and export churn summary.
    """
    total_customers = len(df)

    churned_customers = int(df["churn_flag"].sum())

    active_customers = total_customers - churned_customers

    churn_rate = (
        round((churned_customers / total_customers) * 100, 2)
        if total_customers > 0
        else 0.0
    )

    summary = pd.DataFrame([
        {
            "total_customers": total_customers,
            "churned_customers": churned_customers,
            "active_customers": active_customers,
            "churn_rate_percent": churn_rate
        }
    ])

    output_file = OUTPUT_DIR / "churn_summary.csv"

    summary.to_csv(output_file, index=False)

    print(f"Churn summary exported to: {output_file}")

    return summary


def export_contract_churn(df):
    """
    Export churn statistics by contract type.
    """
    contract_summary = (
        df.groupby("Contract", dropna=False)
        .agg(
            total_customers=("churn_flag", "count"),
            churned_customers=("churn_flag", "sum")
        )
        .reset_index()
    )

    contract_summary["churn_rate_percent"] = (
        contract_summary["churned_customers"]
        / contract_summary["total_customers"]
        * 100
    ).round(2)

    output_file = OUTPUT_DIR / "contract_churn_summary.csv"

    contract_summary.to_csv(output_file, index=False)

    print(f"Contract churn summary exported to: {output_file}")

    return contract_summary


def reverse_etl():
    """
    Execute reverse ETL pipeline.
    """
    print("Starting Reverse ETL Pipeline...")

    df = load_data()

    validate_data(df)

    export_churned_customers(df)

    export_active_customers(df)

    export_churn_summary(df)

    export_contract_churn(df)

    print("Reverse ETL completed successfully!")


if __name__ == "__main__":
    reverse_etl()
