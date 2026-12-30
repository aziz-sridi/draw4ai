"""API tests: endpoints, input validation and quality of the served model.

samples.npz holds 20 drawings per class taken after row 15000 of each Quick,
Draw! file, so they were never used for training or testing the model.
"""
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.app import CLASSES, N_PIXELS, app

client = TestClient(app)
SAMPLES = np.load(Path(__file__).parent / "samples.npz")


def drawing(pixels) -> dict:
    return {"pixels": [float(v) for v in pixels]}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["classes"] == [str(c) for c in SAMPLES["classes"]]


def test_index_serves_drawing_page():
    r = client.get("/")
    assert r.status_code == 200
    assert "<canvas" in r.text


def test_predict_returns_sorted_top3():
    r = client.post("/predict", json=drawing(SAMPLES["X"][0] / 255))
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == 3
    probs = [p["probability"] for p in preds]
    assert probs == sorted(probs, reverse=True)
    assert all(0 <= p <= 1 for p in probs) and sum(probs) <= 1 + 1e-6
    assert all(p["label"] in CLASSES for p in preds)


def test_model_accuracy_on_unseen_drawings():
    X, y = SAMPLES["X"], SAMPLES["y"]
    hits = sum(client.post("/predict", json=drawing(x / 255)).json()
               ["predictions"][0]["label"] == CLASSES[label] for x, label in zip(X, y))
    assert hits / len(y) >= 0.9


@pytest.mark.parametrize("payload", [
    {},                                          # missing field
    {"pixels": [0.5] * (N_PIXELS - 1)},          # too short
    {"pixels": [0.5] * (N_PIXELS + 1)},          # too long
    {"pixels": [1.5] + [0.0] * (N_PIXELS - 1)},  # out of range
    {"pixels": [-0.1] + [0.0] * (N_PIXELS - 1)}, # negative
    {"pixels": ["ink"] * N_PIXELS},              # not numbers
    {"pixels": [0.0] * N_PIXELS},                # blank drawing
])
def test_predict_rejects_invalid_input(payload):
    assert client.post("/predict", json=payload).status_code == 422
