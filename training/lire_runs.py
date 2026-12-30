"""Read and compare the MLflow runs of the experiment, best first.

    python training/lire_runs.py [--metric test_macro_f1]
"""
import argparse

import mlflow

from train_mlflow import EXPERIMENT, setup_mlflow

COLUMNS = ["test_accuracy", "test_macro_f1", "test_top3_accuracy",
           "test_log_loss", "cpu_latency_ms", "train_time_s"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--metric", default="test_macro_f1")
    args = p.parse_args()

    setup_mlflow()
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT],
                              filter_string="attributes.status = 'FINISHED'",
                              order_by=[f"metrics.{args.metric} DESC"])
    if runs.empty:
        raise SystemExit("no finished runs - train a model first")

    table = runs[["run_id", "tags.mlflow.runName", "params.epochs"]
                 + [f"metrics.{c}" for c in COLUMNS]]
    table.columns = ["run_id", "run", "epochs"] + COLUMNS
    table = table.assign(run_id=table.run_id.str[:8])
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    best = runs.iloc[0]
    print(f"\nbest by {args.metric}: {best['tags.mlflow.runName']} ({best.run_id})")


if __name__ == "__main__":
    main()
