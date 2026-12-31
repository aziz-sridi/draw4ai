"""Load a model from the MLflow registry and check it on unseen drawings.

    python registry/charger_modele.py                 # the @champion
    python registry/charger_modele.py --version 1     # a given registry version
    python registry/charger_modele.py --alias staging

The model is the ONNX file logged by training/train_mlflow.py; it runs with
ONNX Runtime on CPU, exactly as in the API.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
from train_mlflow import setup_mlflow  # noqa: E402
from register_model import ALIAS, MODEL_NAME  # noqa: E402

SAMPLES = ROOT / "tests" / "samples.npz"  # 20 unseen drawings per class of the served model


def load(uri: str) -> tuple[ort.InferenceSession, list[str]]:
    """ONNX Runtime session + class names for a models:/... URI."""
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=tmp))
        session = ort.InferenceSession(str(local / "model.onnx"),
                                       providers=["CPUExecutionProvider"])
    classes = json.loads(session.get_modelmeta().custom_metadata_map["classes"])
    return session, classes


def check(uri: str) -> float:
    session, classes = load(uri)
    print(f"{uri}: {len(classes)} classes")
    samples = np.load(SAMPLES)
    if [str(c) for c in samples["classes"]] != classes:
        print("  (sample drawings are for other classes, skipping the accuracy check)")
        return float("nan")
    proba = session.run(None, {"pixels": samples["X"].astype(np.float32) / 255})[0]
    acc = float((proba.argmax(1) == samples["y"]).mean())
    print(f"  accuracy on {len(samples['y'])} unseen drawings: {acc:.1%}")
    return acc


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = p.add_mutually_exclusive_group()
    g.add_argument("--version", help="registry version number")
    g.add_argument("--alias", default=ALIAS)
    args = p.parse_args()
    setup_mlflow()
    check(f"models:/{MODEL_NAME}/{args.version}" if args.version
          else f"models:/{MODEL_NAME}@{args.alias}")


if __name__ == "__main__":
    main()
