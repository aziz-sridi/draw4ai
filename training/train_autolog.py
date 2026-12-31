"""Baseline with MLflow autologging: scikit-learn logistic regression.

    python training/train_autolog.py                        # data/quickdraw10, 2,000 drawings/class
    python training/train_autolog.py --per-class 500

`mlflow.sklearn.autolog()` records the parameters, training metrics and the
fitted model on its own; we only add the test metrics. It is a reference point
for the CNN of train_mlflow.py (same split, same test metrics), logged to its
own experiment so it never competes for the champion alias.
"""
import argparse
import sys
from pathlib import Path

import mlflow
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_mlflow import ROOT, load_dataset, setup_mlflow  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=ROOT / "data" / "quickdraw10")
    p.add_argument("--per-class", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    X, y, classes = load_dataset(args.data)
    rows = np.concatenate([np.where(y == k)[0][:args.per_class] for k in range(len(classes))])
    X_tr, X_te, y_tr, y_te = train_test_split(X[rows] / 255.0, y[rows], test_size=0.1,
                                              stratify=y[rows], random_state=args.seed)

    setup_mlflow()  # tracking URI; then switch to the autolog experiment
    mlflow.set_experiment("quickdraw-autolog")
    mlflow.sklearn.autolog(log_models=True)
    with mlflow.start_run(run_name="logreg-autolog"):
        model = LogisticRegression(max_iter=200).fit(X_tr, y_tr)
        proba = model.predict_proba(X_te)
        pred = proba.argmax(1)
        metrics = {
            "test_accuracy": accuracy_score(y_te, pred),
            "test_macro_f1": f1_score(y_te, pred, average="macro"),
            "test_top3_accuracy": top_k_accuracy_score(y_te, proba, k=3,
                                                       labels=range(len(classes))),
        }
        mlflow.log_metrics(metrics)
    print({k: round(v, 4) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
