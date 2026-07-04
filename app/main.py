import pandas as pd
from fastapi import FastAPI, HTTPException
import mlflow
from app.schemas import PredictionRequest
from config import PipelineConfig

config = PipelineConfig()
model_uri = config.model_uri
mlflow.set_tracking_uri(config.url)
try:
    model = mlflow.pyfunc.load_model(model_uri)
except Exception:
    model = None
app = FastAPI(title="Predictive Maintenance API", version="1.0")
REQUIRED_COLUMNS = [
    "unit_number",
    "cycle",
    "setting1",
    "setting2",
    "setting3",
] + config.sensor_cols


@app.get("/")
async def root():
    return {"message": "Welcome to the Predictive Maintenance API"}

@app.get("/health")
async def health():
    if model is None:
        return {"status": "unhealthy", "message": "Model not loaded."}
    return {"status": "healthy", "message": "Model is loaded and ready."}

@app.post("/predict")
async def predict(request: PredictionRequest):
    if not request.data:
        raise HTTPException(status_code=400, detail="No input data provided.")

    input_df = pd.DataFrame(request.data)

    missing = [c for c in REQUIRED_COLUMNS if c not in input_df.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required columns: {missing}. Expect columns: {REQUIRED_COLUMNS}",
        )

    input_df[REQUIRED_COLUMNS] = input_df[REQUIRED_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if input_df[REQUIRED_COLUMNS].isnull().any().any():
        raise HTTPException(status_code=400, detail="Some required fields could not be converted to numeric.")

    input_df = input_df.sort_values(["unit_number", "cycle"])
    global model
    if model is None:
        try:
            mlflow.set_tracking_uri(config.url)
            model = mlflow.pyfunc.load_model(model_uri)
        except Exception:
            raise HTTPException(status_code=503, detail="Model is not available. Try again later.")

    predictions = model.predict(input_df)

    return {"prediction": predictions.tolist() if hasattr(predictions, "tolist") else predictions}
