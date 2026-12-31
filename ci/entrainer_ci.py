"""Training in the CI: a quick, CPU-only run on a small subset, to prove the
training pipeline still works end to end (data -> MLflow run -> ONNX model).

    python data/download_data.py --per-class 200 --out data/quickdraw_ci
    python ci/entrainer_ci.py

The run goes to a throwaway MLflow store (ci/mlflow-ci.db). Its model and test
metrics are written to ci/model/, which tests/test_ci.py checks. The served
model stays the registry champion committed in api/model/.
"""
import json
import os
import shutil
import sys
from pathlib import Path

CI = Path(__file__).resolve().parent
ROOT = CI.parent
OUT = CI / "model"
os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{CI / 'mlflow-ci.db'}")
sys.path.insert(0, str(ROOT / "training"))

import mlflow  # noqa: E402
import train_mlflow  # noqa: E402


def main() -> None:
    run_id = train_mlflow.main(["--data", str(ROOT / "data" / "quickdraw_ci"),
                                "--arch", "mlp", "--epochs", "5", "--batch-size", "256",
                                "--run-name", "ci"])
    run = mlflow.get_run(run_id)
    shutil.rmtree(OUT, ignore_errors=True)
    local = Path(mlflow.artifacts.download_artifacts(f"runs:/{run_id}/model",
                                                      dst_path=str(CI / ".download")))
    OUT.mkdir()
    shutil.copy(local / "model.onnx", OUT / "model.onnx")
    shutil.rmtree(CI / ".download")
    (OUT / "metrics.json").write_text(json.dumps(run.data.metrics, indent=2))
    print(f"CI model written to {OUT}")


if __name__ == "__main__":
    main()
