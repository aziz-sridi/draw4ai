"""Load the `champion` model, the one the API serves, and check it.

    python registry/load_champion.py

Same as `python registry/charger_modele.py` with no argument.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from charger_modele import check  # noqa: E402
from register_model import ALIAS, MODEL_NAME  # noqa: E402
from train_mlflow import setup_mlflow  # noqa: E402

if __name__ == "__main__":
    setup_mlflow()
    check(f"models:/{MODEL_NAME}@{ALIAS}")
