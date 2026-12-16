import pickle
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path("model.bin")

with MODEL_PATH.open("rb") as f_in:
    dv, model = pickle.load(f_in)


class AdultRecord(BaseModel):
    age: int = Field(..., ge=17, le=100)
    workclass: str = "Private"
    fnlwgt: int = Field(200000, ge=0)
    education: str = "Bachelors"
    education_num: int = Field(13, ge=1, le=16)
    marital_status: str = "Married-civ-spouse"
    occupation: str = "Exec-managerial"
    relationship: str = "Husband"
    race: str = "White"
    sex: str = "Male"
    capital_gain: int = Field(0, ge=0)
    capital_loss: int = Field(0, ge=0)
    hours_per_week: int = Field(40, ge=1, le=99)
    native_country: str = "United-States"


class PredictionResponse(BaseModel):
    high_income_probability: float
    high_income: bool


app = FastAPI(title="Adult Census Income Predictor", version="1.0.0")


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness/readiness endpoint."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(record: AdultRecord) -> PredictionResponse:
    """Predict probability that annual income exceeds $50K."""
    X = dv.transform([record.model_dump()])
    prob = float(model.predict_proba(X)[0, 1])
    return PredictionResponse(
        high_income_probability=round(prob, 4),
        high_income=prob >= 0.5,
    )
