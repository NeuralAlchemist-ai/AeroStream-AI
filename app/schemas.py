from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    data: list[dict]

class SensorPayload(BaseModel):
    unit_number: int
    cycle: int
    setting1: float
    setting2: float
    setting3: float
    sensors: dict[str, float] = Field(..., description="Sensors from config.sensor_cols")