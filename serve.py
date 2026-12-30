from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
from typing import Optional
import pandas as pd
import joblib

# Initialize FastAPI
app = FastAPI(
    title="Telecom Customer Churn Prediction API",
    description="API for predicting telecom customer churn",
    version="1.0.0"
)

# Model path
MODEL_PATH = Path("models/churn_model.joblib")

# Global model variable
model = None


def load_model():
    """
    Load the trained churn prediction model.
    """
    global model

    if model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "Trained model not found. Run train.py first."
            )

        model = joblib.load(MODEL_PATH)

    return model


# Customer input schema
class CustomerData(BaseModel):

    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

    customerID: Optional[str] = None


@app.get("/")
def home():
    """
    API home endpoint.
    """
    return {
        "message": "Telecom Customer Churn Prediction API",
        "status": "running"
    }


@app.get("/health")
def health():
    """
    Check API and model availability.
    """
    return {
        "api_status": "healthy",
        "model_available": MODEL_PATH.exists()
    }


@app.post("/predict")
def predict_churn(customer: CustomerData):
    """
    Predict customer churn.
    """
    try:
        trained_model = load_model()

        # Convert customer input into DataFrame
        customer_data = customer.model_dump()

        # Customer ID is not a prediction feature
        customer_id = customer_data.pop("customerID", None)

        input_df = pd.DataFrame([customer_data])

        # Predict churn
        prediction = trained_model.predict(input_df)[0]

        # Predict churn probability
        if hasattr(trained_model, "predict_proba"):
            probabilities = trained_model.predict_proba(input_df)[0]

            class_labels = list(trained_model.classes_)

            if 1 in class_labels:
                churn_index = class_labels.index(1)
            elif "Yes" in class_labels:
                churn_index = class_labels.index("Yes")
            else:
                raise ValueError(
                    "Model does not contain a recognized churn class."
                )

            churn_probability = float(
                probabilities[churn_index]
            )
        else:
            churn_probability = None

        # Format prediction result
        if str(prediction).lower() in ("1", "yes", "true"):
            churn_prediction = "Yes"
        else:
            churn_prediction = "No"

        return {
            "customerID": customer_id,
            "churn_prediction": churn_prediction,
            "churn_probability": (
                round(churn_probability, 4)
                if churn_probability is not None
                else None
            ),
            "status": "success"
        }

    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=str(e)
        )

    except (ValueError, KeyError) as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check model compatibility and server logs."
        ) from e


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
