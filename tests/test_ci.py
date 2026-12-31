"""Tests run by the CI on the model trained by ci/entrainer_ci.py.

They check the training pipeline, not the served model (tests/test_api.py does
that): the freshly trained model must load in the API code and do clearly
better than chance (1/345 = 0.3%) on unseen drawings.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from api.app import load_model

ROOT = Path(__file__).resolve().parent.parent
CI_MODEL = ROOT / "ci" / "model"
SAMPLES = Path(__file__).parent / "samples"

pytestmark = pytest.mark.skipif(
    not (CI_MODEL / "model.onnx").exists() and not os.environ.get("CI"),
    reason="run ci/entrainer_ci.py first (always required when CI is set)")


def test_ci_run_metrics():
    metrics = json.loads((CI_MODEL / "metrics.json").read_text())
    assert metrics["test_accuracy"] > 0.15
    assert metrics["test_top3_accuracy"] > 0.30
    assert metrics["test_accuracy"] <= metrics["test_top3_accuracy"] <= 1


def test_ci_model_serves_with_api_code():
    session, classes, _ = load_model(CI_MODEL)
    assert classes == json.loads((SAMPLES / "classes.json").read_text())
    X = np.load(SAMPLES / "X.npy").astype(np.float32) / 255
    y = np.load(SAMPLES / "y.npy")
    proba = session.run(None, {"pixels": X})[0]
    assert proba.shape == (len(y), len(classes))
    assert np.allclose(proba.sum(1), 1, atol=1e-4)
    assert (proba.argmax(1) == y).mean() > 0.15
