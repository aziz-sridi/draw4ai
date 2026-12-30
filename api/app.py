"""Quick, Draw! classifier API (CPU inference with ONNX Runtime).

    uvicorn api.app:app --host 0.0.0.0 --port 8000

GET  /         drawing page (canvas -> /predict)
GET  /health   liveness + which model is served
POST /predict  {"pixels": [784 floats in 0..1]} -> top-3 guesses
"""
import json
import os
from pathlib import Path
from typing import Annotated

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

HERE = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", HERE / "model"))
N_PIXELS = 28 * 28
TOP_K = 3


def load_model(model_dir: Path) -> tuple[ort.InferenceSession, list[str], dict]:
    opts = ort.SessionOptions()
    # One request = one tiny image: a single thread per call scales better
    # across concurrent requests than splitting each call over all vCPUs.
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(model_dir / "model.onnx"), opts,
                                   providers=["CPUExecutionProvider"])
    classes = json.loads(session.get_modelmeta().custom_metadata_map["classes"])
    info_path = model_dir / "model_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    return session, classes, info


session, CLASSES, MODEL_INFO = load_model(MODEL_DIR)

app = FastAPI(title="Quick, Draw! classifier", version="1.0.0")


class Drawing(BaseModel):
    pixels: Annotated[
        list[Annotated[float, Field(ge=0.0, le=1.0)]],
        Field(min_length=N_PIXELS, max_length=N_PIXELS,
              description="28x28 grayscale image, row-major, ink=1 on background=0"),
    ]

    @field_validator("pixels")
    @classmethod
    def not_blank(cls, v: list[float]) -> list[float]:
        if max(v) == 0:
            raise ValueError("drawing is empty")
        return v


class Guess(BaseModel):
    label: str
    probability: float


class Prediction(BaseModel):
    predictions: list[Guess]


@app.get("/")
def index() -> FileResponse:
    return FileResponse(HERE / "static" / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": MODEL_INFO, "classes": CLASSES}


@app.post("/predict", response_model=Prediction)
def predict(drawing: Drawing) -> Prediction:
    x = np.asarray(drawing.pixels, dtype=np.float32).reshape(1, N_PIXELS)
    proba = session.run(None, {"pixels": x})[0][0]
    top = np.argsort(-proba)[:TOP_K]
    return Prediction(predictions=[Guess(label=CLASSES[i], probability=float(proba[i]))
                                   for i in top])
