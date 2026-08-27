from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .predict import predict_sequence


DEFAULT_CHECKPOINT = Path(os.environ.get("DNA_CHECKPOINT", "checkpoints/best.pt"))

app = FastAPI(title="DNA Enhancer Transformer")


class PredictionRequest(BaseModel):
    sequence: str = Field(..., min_length=1, description="DNA sequence using A/C/G/T/N")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest) -> dict[str, object]:
    if not DEFAULT_CHECKPOINT.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Checkpoint not found: {DEFAULT_CHECKPOINT}. Train first or set DNA_CHECKPOINT.",
        )
    return predict_sequence(request.sequence, DEFAULT_CHECKPOINT)
