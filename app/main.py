import json
import logging
import sys
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title = "MP257 - Water Demand Prediction API",
    description = "API for predicting daily housing society water consumption",
    version = "1.0.0"
)

class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_entry = {"level" : record.levelname, "message" : record.getMessage()}

        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_entry)

logger = logging.getLogger("mp257")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"

try:
    model = joblib.load(MODEL_PATH)
    logger.info("Champion model loaded successfully")

except Exception:
    logger.exception("Failed to load champion model")
    raise RuntimeError("Unable to load the trained model")

FEATURE_COLUMNS = [
    "flats_occupied",
    "temp_c",
    "garden_area_m2",
    "tank_level_morning_pct",
    "leak_complaints",
    "supply_hours",
    "supply_source",
    "tower"
]

class PredictionInput(BaseModel):
    flats_occupied : int
    temp_c : float = Field(le = 75, description = "Temperature must not exceed 75 degrees Celsius")
    garden_area_m2 : float = Field(ge = 0, description = "Garden area cannot be negative")
    tank_level_morning_pct : float
    leak_complaints : int
    supply_hours : float
    supply_source : str
    tower : str

@app.get("/health")
def health_check():
    return {"status" : "ok"}

@app.post("/predict")
def predict_water_demand(data : PredictionInput):
    try:
        input_data = data.model_dump()
        input_df = pd.DataFrame([input_data], columns = FEATURE_COLUMNS)
        prediction = model.predict(input_df)
        predicted_value = float(prediction[0])

        if not pd.notna(predicted_value):
            raise ValueError("Model returned an invalid prediction")

        logger.info("prediction_generated")
        return {"prediction" : predicted_value}

    except Exception:
        logger.exception("Prediction generation failed")
        raise HTTPException(status_code = 500, detail = "Unable to generate water demand prediction")