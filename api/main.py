import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from .predictor import ChurnPredictor, load_predictor
from .schemas import CustomerFeatures, PredictionResponse

_predictor: ChurnPredictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _predictor
    model_name = os.getenv("MODEL_NAME", "random_forest")
    try:
        _predictor = load_predictor(model_name)
    except FileNotFoundError as e:
        raise RuntimeError(
            f"Model artefacts not found. Run `uv run python main.py` first to train. ({e})"
        )
    yield
    _predictor = None


app = FastAPI(
    title="Churn Prediction API",
    description="E-commerce customer churn prediction — Random Forest / XGBoost",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["ops"])
async def health():
    return {"status": "ok", "model": _predictor.model_name if _predictor else None}


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(customer: CustomerFeatures):
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return _predictor.predict(customer.model_dump())
