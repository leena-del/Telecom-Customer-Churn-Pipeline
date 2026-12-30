import pandas as pd
from pathlib import Path

# Directory paths
RAW_ZONE = Path("raw_zone")
OUT_DIR = Path("data/processed")

# Create output directory if it doesn't exist
OUT_DIR.mkdir(parents=True, exist_ok=True)


def transform():
    """
    Clean and transform telecom customer churn data.
    """

    # Check raw data directory
    if not RAW_ZONE.exists():
        raise FileNotFoundError(
            "raw_zone directory not found. Run ingest.py first."
        )

    # Find CSV files
    csv_files = sorted(RAW_ZONE.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            "No CSV files found in raw_zone. Run ingest.py first."
        )

    # Prefer the dataset uploaded through FastAPI
    preferred_file = RAW_ZONE / "telco_churn.csv"

    if preferred_file.exists():
        input_file = preferred_file
    else:
        input_file = csv_files[0]

    print(f"Loading dataset: {input_file}")

    # Load dataset
    df = pd.read_csv(input_file)

    # Validate required columns
    required_columns = [
        "customerID",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "Churn"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Clean numeric columns
    df["tenure"] = pd.to_numeric(
        df["tenure"], errors="coerce"
    )

    df["MonthlyCharges"] = pd.to_numeric(
        df["MonthlyCharges"], errors="coerce"
    )

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    # Handle missing numeric values
    df["TotalCharges"] = df["TotalCharges"].fillna(
        df["MonthlyCharges"] * df["tenure"]
    )

    # Create tenure groups
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, float("inf")],
        labels=[
            "0-6",
            "7-12",
            "13-24",
            "25-48",
            "49+"
        ]
    )

    # Calculate average monthly charges
    df["avg_monthly_charges"] = (
        df["TotalCharges"] /
        df["tenure"].replace(0, 1)
    )

    # Create churn flag
    df["churn_flag"] = (
        df["Churn"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "yes": 1,
            "no": 0
        })
    )

    # Validate churn values
    if df["churn_flag"].isna().any():
        raise ValueError(
            "Invalid or missing values found in Churn column."
        )

    df["churn_flag"] = df["churn_flag"].astype(int)

    # Output file
    output_file = OUT_DIR / "telco_processed.csv"

    # Save processed dataset
    df.to_csv(output_file, index=False)

    print("Data transformation completed successfully!")
    print(f"Processed data saved to: {output_file}")
    print(f"Total records: {len(df)}")
    print(f"Total columns: {len(df.columns)}")

    return df


if __name__ == "__main__":
    transform()
