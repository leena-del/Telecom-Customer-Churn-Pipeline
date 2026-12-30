import pandas as pd
from pathlib import Path

# Processed dataset location
DATA_PATH = Path("data/processed/telco_processed.csv")


def load_features():
    """
    Load processed telecom customer features.
    """
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Processed dataset not found. Run transform.py first."
        )

    return pd.read_csv(DATA_PATH)


def get_feature_columns():
    """
    Return available feature column names.
    """
    df = load_features()
    return df.columns.tolist()


def get_customer_features(customer_id):
    """
    Retrieve feature information for a specific customer.
    """
    df = load_features()

    if "customerID" not in df.columns:
        raise ValueError("customerID column not found.")

    customer = df[
        df["customerID"].astype(str) == str(customer_id)
    ]

    if customer.empty:
        return None

    return customer.iloc[0].to_dict()


def get_numeric_features():
    """
    Return numeric features from the dataset.
    """
    df = load_features()

    return df.select_dtypes(include=["number"])


def get_categorical_features():
    """
    Return categorical features from the dataset.
    """
    df = load_features()

    return df.select_dtypes(
        include=["object", "category"]
    )


def get_feature_summary():
    """
    Return basic information about the feature dataset.
    """
    df = load_features()

    return {
        "total_records": len(df),
        "total_features": len(df.columns),
        "numeric_features": len(
            df.select_dtypes(include=["number"]).columns
        ),
        "categorical_features": len(
            df.select_dtypes(include=["object", "category"]).columns
        )
    }


if __name__ == "__main__":

    print("Telecom Customer Feature Store")
    print("------------------------------")

    summary = get_feature_summary()

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nAvailable Features:")

    for column in get_feature_columns():
        print(column)
