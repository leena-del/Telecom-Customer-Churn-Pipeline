import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)


# --------------------------------------------------
# File paths
# --------------------------------------------------

DATA_PATH = Path("data/processed/telco_processed.csv")

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "churn_model.joblib"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Features expected by serve.py
# --------------------------------------------------

NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# --------------------------------------------------
# Load dataset
# --------------------------------------------------

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Processed dataset not found. "
            "Run ingest.py and transform.py first."
        )

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully.")
    print(f"Total records: {len(df)}")

    return df


# --------------------------------------------------
# Prepare features
# --------------------------------------------------

def prepare_data(df):

    required_columns = FEATURE_COLUMNS + ["churn_flag"]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Use only approved prediction features.
    # Excludes customerID, Churn, churn_flag,
    # tenure_group and avg_monthly_charges.
    X = df[FEATURE_COLUMNS].copy()

    # Convert numerical features
    for column in NUMERIC_FEATURES:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    # Convert target to numeric
    y = pd.to_numeric(
        df["churn_flag"],
        errors="coerce"
    )

    # Validate target
    if y.isna().any():
        raise ValueError(
            "Missing or invalid churn_flag values found."
        )

    if not y.isin([0, 1]).all():
        raise ValueError(
            "churn_flag must contain only 0 and 1."
        )

    y = y.astype(int)

    if y.nunique() < 2:
        raise ValueError(
            "Training requires both churn classes: 0 and 1."
        )

    return X, y


# --------------------------------------------------
# Create preprocessing pipeline
# --------------------------------------------------

def create_pipeline():

    numeric_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            )
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_transformer,
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_FEATURES
            )
        ]
    )

    classifier = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    return model_pipeline


# --------------------------------------------------
# Train model
# --------------------------------------------------

def train_model():

    print("\n================================")
    print(" TELECOM CHURN MODEL TRAINING")
    print("================================")

    df = load_data()

    X, y = prepare_data(df)

    # Split training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f"\nTraining records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    # Create model
    model = create_pipeline()

    print("\nTraining Random Forest model...")

    model.fit(X_train, y_train)

    print("Model training completed successfully.")

    # Make predictions
    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    # Evaluate model
    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("\n================================")
    print(" MODEL EVALUATION")
    print("================================")

    print(f"\nAccuracy: {accuracy:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )

    # ROC-AUC evaluation
    if y_test.nunique() == 2:
        roc_auc = roc_auc_score(
            y_test,
            probabilities
        )

        print(f"\nROC-AUC Score: {roc_auc:.4f}")

    # Save complete preprocessing + model pipeline
    joblib.dump(
        model,
        MODEL_PATH
    )

    print("\n================================")
    print(" MODEL SAVED SUCCESSFULLY")
    print("================================")

    print(f"Model location: {MODEL_PATH}")

    return model


# --------------------------------------------------
# Main execution
# --------------------------------------------------

if __name__ == "__main__":
    train_model()
