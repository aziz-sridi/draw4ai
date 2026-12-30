"""Register a run's model in the MLflow registry and point the `champion` alias at it.

    python registry/register_model.py                # best finished run by test_macro_f1
    python registry/register_model.py --run-id <id>  # a specific run (e.g. to roll back)
"""
import argparse
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
from train_mlflow import EXPERIMENT, setup_mlflow  # noqa: E402

MODEL_NAME = "quickdraw-classifier"
ALIAS = "champion"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-id")
    p.add_argument("--metric", default="test_macro_f1")
    args = p.parse_args()

    setup_mlflow()
    run_id = args.run_id
    if run_id is None:
        runs = mlflow.search_runs(experiment_names=[EXPERIMENT],
                                  filter_string="attributes.status = 'FINISHED'",
                                  order_by=[f"metrics.{args.metric} DESC"], max_results=1)
        if runs.empty:
            raise SystemExit("no finished runs - train a model first")
        run_id = runs.iloc[0].run_id

    client = MlflowClient()
    version = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
    client.set_registered_model_alias(MODEL_NAME, ALIAS, version.version)
    metric = client.get_run(run_id).data.metrics.get(args.metric)
    print(f"{MODEL_NAME} v{version.version} (run {run_id}, {args.metric}={metric}) -> @{ALIAS}")


if __name__ == "__main__":
    main()
