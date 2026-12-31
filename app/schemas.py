from pydantic import BaseModel, Field


class SensorPayload(BaseModel):
    unit_number: int
    cycle: int
    setting1: float
    setting2: float
    setting3: float
    sensors: dict[str, float] = Field(..., description="Sensors from config.sensor_cols")