"""FastAPI service for the Parts-Per-Hour prediction model.

Run locally:  uvicorn app:app --reload --port 8000
Docs:         http://localhost:8000/docs
"""
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from manufacturing.config import NUMERIC_SPECS
from manufacturing.predictor import ModelNotTrainedError, load_bundle, predict_one


def _field(name: str):
    label, unit, lo, hi, default, _ = NUMERIC_SPECS[name]
    return Field(..., ge=lo, le=hi, description=f"{label} ({unit}), allowed {lo}–{hi}", examples=[default])


class MachineInput(BaseModel):
    """Operating parameters for one machine-hour.

    Temperature_Pressure_Ratio and Total_Cycle_Time are computed by the
    service from the temperature, pressure, cycle and cooling times.
    """

    model_config = ConfigDict(extra="forbid")

    Injection_Temperature: float = _field("Injection_Temperature")
    Injection_Pressure: float = _field("Injection_Pressure")
    Cycle_Time: float = _field("Cycle_Time")
    Cooling_Time: float = _field("Cooling_Time")
    Material_Viscosity: float = _field("Material_Viscosity")
    Ambient_Temperature: float = _field("Ambient_Temperature")
    Machine_Age: float = _field("Machine_Age")
    Operator_Experience: float = _field("Operator_Experience")
    Maintenance_Hours: float = _field("Maintenance_Hours")
    Efficiency_Score: float = _field("Efficiency_Score")
    Machine_Utilization: float = _field("Machine_Utilization")
    Shift: Literal["Day", "Evening", "Night"]
    Machine_Type: Literal["Type_A", "Type_B", "Type_C"]
    Material_Grade: Literal["Economy", "Standard", "Premium"]
    Day_of_Week: Literal["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    Hour: int = Field(..., ge=0, le=23, description="Hour of day (0–23)", examples=[8])


class PredictionOutput(BaseModel):
    predicted_parts_per_hour: float
    performance_level: Literal["Low", "Medium", "High"]
    model: str


app = FastAPI(
    title="Manufacturing Equipment Output Predictor",
    description="Predicts hourly output (Parts_Per_Hour) of injection molding machines with a linear regression model.",
    version="2.0.0",
)


@app.get("/health")
def health():
    try:
        bundle = load_bundle()
    except ModelNotTrainedError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return {"status": "ok", "model": bundle["model_name"]}


@app.post("/predict", response_model=PredictionOutput)
def predict(data: MachineInput):
    try:
        bundle = load_bundle()
        result = predict_one(data.model_dump())
    except ModelNotTrainedError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return {**result, "model": bundle["model_name"]}
