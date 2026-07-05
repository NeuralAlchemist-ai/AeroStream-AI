import pandas as pd
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
import mlflow
import asyncio
from app.schemas import PredictionRequest
from config import PipelineConfig

config = PipelineConfig()
REQUIRED_COLUMNS = [
    "unit_number",
    "cycle",
    "setting1",
    "setting2",
    "setting3",
] + config.sensor_cols

model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    try:
        mlflow.set_tracking_uri(config.url)
        
        loop = asyncio.get_event_loop()
        model = await asyncio.wait_for(
            loop.run_in_executor(None, lambda: mlflow.pyfunc.load_model(config.model_uri)),
            timeout=15
        )
    except asyncio.TimeoutError:
        model = None
    except Exception as e:
        model = None
    yield

app = FastAPI(
    title="Predictive Maintenance API", 
    version="1.0",
    lifespan=lifespan
)

@app.get("/")
async def root():
    return {"message": "Welcome to the Predictive Maintenance API"}

@app.get("/health")
async def health():
    if model is None:
        return {"status": "unhealthy", "message": "Model not loaded."}
    return {"status": "healthy", "message": "Model is loaded and ready."}

@app.post("/predict")
def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(
            status_code=503, 
            detail="Model is currently unavailable. Check system health."
        )

    if not request.data:
        raise HTTPException(status_code=400, detail="No input data provided.")

    input_df = pd.DataFrame(request.data)

    missing = [c for c in REQUIRED_COLUMNS if c not in input_df.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required columns: {missing}. Expected: {REQUIRED_COLUMNS}",
        )

    try:
        numeric_part = input_df[REQUIRED_COLUMNS].apply(pd.to_numeric, errors="coerce")
        if numeric_part.isnull().any().any():
            raise HTTPException(
                status_code=400, 
                detail="Some required fields contain non-numeric data."
            )
        input_df[REQUIRED_COLUMNS] = numeric_part
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Data type conversion failed: {str(e)}")

    input_df = input_df.sort_values(["unit_number", "cycle"])

    try:
        predictions = model.predict(input_df)
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Model inference failed: {str(e)}"
        )

    return {
        "prediction": predictions.tolist() if hasattr(predictions, "tolist") else list(predictions)
    }
