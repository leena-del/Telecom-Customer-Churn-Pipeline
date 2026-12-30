from fastapi import FastAPI, UploadFile, File
from pathlib import Path

app = FastAPI()

# Create data/raw directory if it does not exist
RAW_DATA_DIR = Path("data/raw")
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

@app.post("/upload-dataset")
async def upload_dataset(file: UploadFile = File(...)):
    file_path = RAW_DATA_DIR / "telco_churn.csv"

    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)

    return {
        "status": "success",
        "saved_to": str(file_path)
    }