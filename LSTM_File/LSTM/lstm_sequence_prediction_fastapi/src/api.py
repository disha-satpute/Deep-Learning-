from functools import lru_cache
from typing import List

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from tensorflow.keras.models import load_model

from .config import METADATA_PATH, MODEL_PATH, TOKENIZER_PATH
from .data import normalize_text
from .model import predict_next_word


app = FastAPI(
    title="LSTM Next Word Prediction API",
    description="Sequence prediction using a trained LSTM model.",
    version="1.0.0",
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=3, description="Seed text for next-word prediction.")
    num_words: int = Field(default=1, ge=1, le=10)
    temperature: float = Field(default=1.0, ge=0.2, le=2.0)


class PredictResponse(BaseModel):
    input_text: str
    generated_words: List[str]
    full_text: str


@lru_cache(maxsize=1)
def load_artifacts():
    if not MODEL_PATH.exists() or not TOKENIZER_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("Model artifacts missing. Run training first.")
    model = load_model(MODEL_PATH)
    tokenizer = joblib.load(TOKENIZER_PATH)
    metadata = joblib.load(METADATA_PATH)
    return model, tokenizer, metadata


@app.get("/health")
def health():
    try:
        _, _, metadata = load_artifacts()
        return {"status": "ok", "metadata": metadata}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    try:
        model, tokenizer, _ = load_artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    seed = normalize_text(request.text)
    if len(seed.split()) < 2:
        raise HTTPException(status_code=400, detail="Please provide at least two words.")

    generated = []
    rolling_text = seed
    for _ in range(request.num_words):
        next_word = predict_next_word(model, tokenizer, rolling_text, request.temperature)
        generated.append(next_word)
        rolling_text = f"{rolling_text} {next_word}"

    return PredictResponse(input_text=seed, generated_words=generated, full_text=rolling_text)
