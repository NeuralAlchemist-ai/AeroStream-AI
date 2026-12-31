import asyncio
from contextlib import asynccontextmanager
import os
import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from app.schemas import SensorPayload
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
WINDOW = config.window_size


STATE_STORE: dict[int, list[dict]] = {}


def _resolve_window(loaded_model, default_window: int) -> int:
    env_window = os.getenv("WINDOW_SIZE")
    if env_window is not None:
        return int(env_window)

    impl = getattr(loaded_model, "_model_impl", None)
    sk_model = getattr(impl, "sklearn_model", loaded_model)
    named_steps = getattr(sk_model, "named_steps", None)
    if named_steps and "feature_gen" in named_steps:
        step_window = getattr(named_steps["feature_gen"], "window", None)
        if step_window is not None:
            return int(step_window)

    return default_window


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, WINDOW
    try:
        mlflow.set_tracking_uri(config.url)
        loop = asyncio.get_event_loop()
        model = await asyncio.wait_for(
            loop.run_in_executor(None, lambda: mlflow.pyfunc.load_model(config.model_uri)),
            timeout=15
        )
        WINDOW = _resolve_window(model, config.window_size)
    except (asyncio.TimeoutError, Exception):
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

@app.post("/stream_predict")
def stream_predict(payload: SensorPayload):
    if model is None:
        raise HTTPException(
            status_code=503, 
            detail="Model is currently unavailable. Check system health."
        )

    unit_num = payload.unit_number
    
    flat_data = {
        "unit_number": unit_num,
        "cycle": payload.cycle,
        "setting1": payload.setting1,
        "setting2": payload.setting2,
        "setting3": payload.setting3,
        **payload.sensors
    }

    if unit_num not in STATE_STORE:
        STATE_STORE[unit_num] = []

    STATE_STORE[unit_num].append(flat_data)
    
    STATE_STORE[unit_num].sort(key=lambda x: x["cycle"])

    if len(STATE_STORE[unit_num]) > WINDOW:
        STATE_STORE[unit_num].pop(0)

    if len(STATE_STORE[unit_num]) < WINDOW:
        return {
            "unit_number": unit_num,
            "cycle": payload.cycle,
            "prediction": None,
            "status": f"Buffering history. Progress: {len(STATE_STORE[unit_num])}/{WINDOW}"
        }

    input_df = pd.DataFrame(STATE_STORE[unit_num])
    
    missing = list(set(REQUIRED_COLUMNS) - set(input_df.columns))
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required columns in stream data: {missing}.",
        )
        
    try:
        predictions = model.predict(input_df)
        
        
        last_prediction = predictions[-1] if len(predictions) > 0 else None

    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Model inference failed: {str(e)}"
        )

    return {
        "unit_number": unit_num,
        "cycle": payload.cycle,
        "prediction": last_prediction.tolist() if hasattr(last_prediction, "tolist") else float(last_prediction),
        "status": "predicted"
    }
