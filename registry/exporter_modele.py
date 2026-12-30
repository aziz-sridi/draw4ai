"""Export the `champion` model from the MLflow registry to api/model/.

    python registry/exporter_modele.py

Writes api/model/model.onnx (class names in its metadata) and
api/model/model_info.json (registry version and run, shown by /health).
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
from train_mlflow import setup_mlflow  # noqa: E402
from register_model import ALIAS, MODEL_NAME  # noqa: E402

OUT = ROOT / "api" / "model"


def main() -> None:
    setup_mlflow()
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, ALIAS)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{MODEL_NAME}@{ALIAS}", dst_path=tmp))
        OUT.mkdir(parents=True, exist_ok=True)
        shutil.copy(local / "model.onnx", OUT / "model.onnx")
    info = {"name": MODEL_NAME, "version": version.version, "run_id": version.run_id}
    (OUT / "model_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"exported {MODEL_NAME} v{version.version} to {OUT}")


if __name__ == "__main__":
    main()
