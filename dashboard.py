import streamlit as st
import pandas as pd
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Telecom Customer Churn Dashboard",
    page_icon="📊",
    layout="wide"
)

# Dashboard title
st.title("📊 Telecom Customer Churn Dashboard")
st.write("Analyze customer churn patterns using telecom customer data.")

# Dataset path
DATA_PATH = Path("data/processed/telco_processed.csv")


# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


if not DATA_PATH.exists():
    st.error("Processed dataset not found. Run ingest.py and transform.py first.")
    st.stop()

df = load_data()

# Sidebar filters
st.sidebar.header("🔍 Filters")

if "Contract" in df.columns:
    contract_options = sorted(df["Contract"].dropna().unique().tolist())

    selected_contracts = st.sidebar.multiselect(
        "Contract Type",
        contract_options,
        default=contract_options
    )

    df = df[df["Contract"].isin(selected_contracts)]

if "gender" in df.columns:
    gender_options = sorted(df["gender"].dropna().unique().tolist())

    selected_genders = st.sidebar.multiselect(
        "Gender",
        gender_options,
        default=gender_options
    )

    df = df[df["gender"].isin(selected_genders)]

# Dashboard metrics
st.subheader("📈 Customer Overview")

total_customers = len(df)

if "churn_flag" in df.columns:
    churned_customers = int(df["churn_flag"].sum())
else:
    churned_customers = 0

churn_rate = (
    churned_customers / total_customers * 100
    if total_customers > 0 else 0
)

average_monthly_charges = (
    df["MonthlyCharges"].mean()
    if "MonthlyCharges" in df.columns and total_customers > 0
    else 0
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", total_customers)
col2.metric("Churned Customers", churned_customers)
col3.metric("Churn Rate", f"{churn_rate:.2f}%")
col4.metric("Avg Monthly Charges", f"{average_monthly_charges:.2f}")

st.divider()

# Charts
left, right = st.columns(2)

with left:
    st.subheader("Customer Churn Distribution")

    if "Churn" in df.columns and not df.empty:
        churn_counts = df["Churn"].value_counts()
        st.bar_chart(churn_counts)
    else:
        st.info("No churn data available for the selected filters.")

with right:
    st.subheader("Churn by Contract Type")

    if {"Contract", "churn_flag"}.issubset(df.columns) and not df.empty:
        contract_churn = (
            df.groupby("Contract")["churn_flag"]
            .mean()
            .mul(100)
        )

        st.bar_chart(contract_churn)
    else:
        st.info("Contract churn data is unavailable.")

st.divider()

# Tenure analysis
st.subheader("📊 Customer Tenure Analysis")

if {"tenure_group", "churn_flag"}.issubset(df.columns) and not df.empty:
    tenure_churn = (
        df.groupby("tenure_group", observed=True)["churn_flag"]
        .mean()
        .mul(100)
    )

    st.bar_chart(tenure_churn)
else:
    st.info("Tenure analysis data is unavailable.")

st.divider()

# Customer data table
st.subheader("📋 Customer Dataset")

st.dataframe(
    df,
    use_container_width=True,
    hide_index=True
)

# Download filtered data
csv_data = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="⬇️ Download Filtered Data",
    data=csv_data,
    file_name="filtered_telco_customers.csv",
    mime="text/csv"
)

st.caption("Telecom Customer Churn Analysis Dashboard")