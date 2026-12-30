# 📊 Telecom Customer Churn Prediction System

An end-to-end Data Engineering and Machine Learning project designed to analyze telecom customer behavior, identify customer churn patterns, and predict whether customers are likely to leave a telecom service provider.

The project integrates data ingestion, data transformation, feature engineering, machine learning, analytics, reverse ETL, REST APIs, and an interactive Streamlit dashboard.

## 🚀 Features

- CSV dataset ingestion
- Data cleaning and transformation
- Customer churn analysis
- Feature engineering
- Machine learning using Random Forest
- Customer churn prediction API
- Interactive Streamlit dashboard
- FastAPI dataset upload service
- Reverse ETL for exporting customer information
- Automated data pipeline execution
- Model evaluation and performance metrics

## 🛠️ Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Backend programming |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Random Forest | Churn prediction |
| Streamlit | Interactive dashboard |
| FastAPI | REST API development |
| Uvicorn | API server |
| Joblib | Model serialization |
| Bash | Pipeline automation |
| CSV | Dataset storage |

## 📁 Project Structure

```text
Telecom-Customer-Churn/
│
├── .gitignore
├── README.md
├── Telecom Customers Churn.csv
│
├── analytics.py
├── dashboard.py
├── extract-api-server1.py
├── feature-store.py
├── ingest.py
├── reverse-etl.py
├── run-pipeline.sh
├── serve.py
├── train.py
├── transform.py
│
├── data/
│   ├── raw/
│   │   └── Telecom Customers Churn.csv
│   │
│   ├── processed/
│   │   └── telco_processed.csv
│   │
│   └── reverse_etl/
│       ├── churned_customers.csv
│       ├── active_customers.csv
│       ├── churn_summary.csv
│       └── contract_churn_summary.csv
│
├── raw_zone/
│
├── models/
│   └── churn_model.joblib
│
└── venv/
```

Note: Some directories and files are generated when the pipeline runs.

## 📊 Dataset

The project uses a telecom customer churn dataset containing customer demographics, subscription details, billing information, and churn status.

### Important Columns

- `customerID`
- `gender`
- `SeniorCitizen`
- `Partner`
- `Dependents`
- `tenure`
- `PhoneService`
- `MultipleLines`
- `InternetService`
- `OnlineSecurity`
- `OnlineBackup`
- `DeviceProtection`
- `TechSupport`
- `StreamingTV`
- `StreamingMovies`
- `Contract`
- `PaperlessBilling`
- `PaymentMethod`
- `MonthlyCharges`
- `TotalCharges`
- `Churn`

### Target Variable

The target variable is:

```python
churn_flag
```

Values:

- `0` = Customer has not churned
- `1` = Customer has churned

## ⚙️ Installation

### Step 1: Clone the Repository

```bash
git clone <your-repository-url>
cd Telecom-Customer-Churn
```

Alternatively, open the existing project folder in VS Code.

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate the Virtual Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```cmd
venv\Scripts\activate.bat
```

Linux/macOS:

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
python -m pip install pandas numpy scikit-learn streamlit fastapi uvicorn python-multipart joblib
```

## 📥 Data Ingestion

Place the dataset inside:

```text
data/raw/
```

Example:

```text
data/raw/Telecom Customers Churn.csv
```

Run:

```bash
python ingest.py
```

The ingestion script copies CSV files into:

```text
raw_zone/
```

## 🔄 Data Transformation

Run:

```bash
python transform.py
```

The transformation process performs:

1. Dataset loading
2. Numeric column conversion
3. Missing value handling
4. Customer tenure grouping
5. Average monthly charge calculation
6. Churn flag generation

### Generated Features

```python
tenure_group
avg_monthly_charges
churn_flag
```

### Output

```text
data/processed/telco_processed.csv
```

## 📈 Customer Churn Analytics

Run:

```bash
python analytics.py
```

The analytics module calculates:

- Total customers
- Churned customers
- Customer churn rate
- Average monthly charges
- Churn percentage by contract
- Churn percentage by tenure group

## 🧠 Machine Learning Model

The project uses a Random Forest classifier to predict customer churn.

### Model Training

Run:

```bash
python train.py
```

### Training Process

1. Load processed customer data
2. Select numerical and categorical features
3. Handle missing values
4. Encode categorical variables
5. Split data into training and testing sets
6. Train the Random Forest model
7. Evaluate model performance
8. Save the trained model

### Model Evaluation

The training script displays:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- ROC-AUC score

### Saved Model

```text
models/churn_model.joblib
```

The saved model includes the preprocessing and classification pipeline.

## 📊 Streamlit Dashboard

The Streamlit dashboard provides an interactive interface for exploring customer churn.

### Dashboard Features

- Total customer count
- Churned customer count
- Customer churn rate
- Average monthly charges
- Customer churn distribution
- Contract-based churn analysis
- Tenure-based churn analysis
- Contract and gender filters
- Customer dataset visualization
- Filtered CSV download

### Run Dashboard

```bash
python -m streamlit run dashboard.py
```

Open:

http://localhost:8501

## 🤖 Customer Churn Prediction API

The project includes a FastAPI application for predicting customer churn.

### Start Prediction API

First, train the model:

```bash
python train.py
```

Then run:

```bash
python serve.py
```

Open the API documentation:

http://127.0.0.1:8000/docs

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/health` | GET | API health check |
| `/predict` | POST | Predict customer churn |

### Example Prediction Request

```json
{
  "customerID": "7590-VHVEG",
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "DSL",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 70.35,
  "TotalCharges": 844.20
}
```

### Example Response Format

```json
{
  "customerID": "7590-VHVEG",
  "churn_prediction": "Yes",
  "churn_probability": 0.75,
  "status": "success"
}
```

The response above is illustrative. Actual predictions depend on the trained model.

## 📤 Dataset Upload API

The project includes a separate FastAPI service for uploading telecom datasets.

### Start Upload API

```bash
python -m uvicorn extract-api-server1:app --port 8001
```

Open:

http://127.0.0.1:8001/docs

### Upload Endpoint

```text
POST /upload-dataset
```

Uploaded files are saved to:

```text
data/raw/telco_churn.csv
```

After uploading a new dataset, rerun ingestion, transformation, and model training.

## 🔁 Reverse ETL

Reverse ETL exports processed customer data for reporting and downstream business use.

### Run Reverse ETL

```bash
python reverse-etl.py
```

### Generated Files

```text
data/reverse_etl/churned_customers.csv
data/reverse_etl/active_customers.csv
data/reverse_etl/churn_summary.csv
data/reverse_etl/contract_churn_summary.csv
```

These files contain customer churn information and summary statistics.

## ⚡ Automated Data Pipeline

The project includes a Bash script to execute the data processing pipeline.

### Run Pipeline

```bash
bash run-pipeline.sh
```

### Pipeline Steps

1. Data ingestion
2. Data transformation
3. Customer churn analytics
4. Reverse ETL

Model training is performed separately.

## ▶️ Complete Execution Guide

Follow these commands in order.

### 1. Install Dependencies

```bash
python -m pip install pandas numpy scikit-learn streamlit fastapi uvicorn python-multipart joblib
```

### 2. Prepare Dataset

Copy the original CSV file into:

```text
data/raw/
```

### 3. Run Ingestion

```bash
python ingest.py
```

### 4. Run Transformation

```bash
python transform.py
```

### 5. Run Analytics

```bash
python analytics.py
```

### 6. Run Reverse ETL

```bash
python reverse-etl.py
```

### 7. Train Model

```bash
python train.py
```

### 8. Launch Dashboard

```bash
python -m streamlit run dashboard.py
```

### 9. Launch Prediction API

Open another terminal:

```bash
python serve.py
```

### 10. Launch Dataset Upload API (Optional)

Open another terminal:

```bash
python -m uvicorn extract-api-server1:app --port 8001
```

## 🌐 Application URLs

| Application | URL |
|-------------|-----|
| Streamlit Dashboard | http://localhost:8501 |
| Prediction API | http://127.0.0.1:8000/docs |
| Dataset Upload API | http://127.0.0.1:8001/docs |

## 🔍 Troubleshooting

### Processed Dataset Not Found

Run:

```bash
python ingest.py
python transform.py
```

### Model Not Found

Run:

```bash
python train.py
```

### Module Not Found

Install dependencies:

```bash
python -m pip install pandas numpy scikit-learn streamlit fastapi uvicorn python-multipart joblib
```

### No CSV Files Found

Ensure the original dataset is placed inside:

```text
data/raw/
```

Then rerun ingestion.

### Prediction API Error

Verify that:

- The model has been trained.
- `models/churn_model.joblib` exists.
- The request contains all required customer features.
- The input values match the expected data types.

## 🔮 Future Enhancements

Potential improvements include:

- Real-time churn monitoring
- Customer retention recommendations
- Model explainability using SHAP
- Automated model retraining
- Database integration
- Cloud deployment
- Docker containerization
- Model performance monitoring
- CRM integration
- Automated customer risk alerts

## 🎯 Project Objective

The objective of this project is to demonstrate an end-to-end telecom customer churn prediction workflow combining data engineering, machine learning, API development, and interactive data visualization.

The system helps analyze customer behavior and provides a foundation for identifying customers who may be at risk of leaving a telecom service provider.

## 📌 Project Status

Core modules implemented:

- Data ingestion
- Data transformation
- Feature engineering
- Analytics
- Machine learning training
- Prediction API
- Dataset upload API
- Streamlit dashboard
- Reverse ETL
- Pipeline automation

Integration testing and deployment validation are still required.

## 📄 License

No license has been specified for this project.

---

**Telecom Customer Churn Prediction System**

Built using Python, Pandas, Scikit-learn, FastAPI, and Streamlit.
