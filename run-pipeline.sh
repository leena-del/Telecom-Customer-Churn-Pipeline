#!/usr/bin/env bash

# Telecom Customer Churn Pipeline
# Stop immediately if any command fails
set -e

# Navigate to the project directory
cd "$(dirname "$0")"

echo "========================================"
echo " TELECOM CUSTOMER CHURN PIPELINE"
echo "========================================"

# Check Python installation
if ! command -v python3 >/dev/null 2>&1; then
    echo "ERROR: Python 3 is not installed."
    exit 1
fi

# Check raw dataset
if [ ! -d "data/raw" ] || ! find "data/raw" -maxdepth 1 -name "*.csv" -type f | grep -q .; then
    echo "ERROR: No CSV dataset found in data/raw/"
    echo "Upload a dataset using the API or copy one into data/raw/"
    exit 1
fi

# Step 1: Data Ingestion
echo ""
echo "[1/4] Running Data Ingestion..."
python3 ingest.py

# Step 2: Data Transformation
echo ""
echo "[2/4] Running Data Transformation..."
python3 transform.py

# Step 3: Analytics
echo ""
echo "[3/4] Running Customer Churn Analytics..."
python3 analytics.py

# Step 4: Reverse ETL
echo ""
echo "[4/4] Running Reverse ETL..."
python3 reverse-etl.py

echo ""
echo "========================================"
echo " PIPELINE COMPLETED SUCCESSFULLY"
echo "========================================"

echo "Processed dataset: data/processed/telco_processed.csv"
echo "Reverse ETL exports: data/reverse_etl/"
