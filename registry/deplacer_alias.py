"""List the registered versions and move an alias (default `champion`) to one of them.

    python registry/deplacer_alias.py                  # list versions and aliases
    python registry/deplacer_alias.py --version 1      # champion -> v1 (e.g. roll back)
    python registry/deplacer_alias.py --version 2 --alias staging

Then `python registry/exporter_modele.py` puts the new champion in api/model/.
"""
import argparse
import sys
from pathlib import Path

from mlflow import MlflowClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
from train_mlflow import setup_mlflow  # noqa: E402
from register_model import ALIAS, MODEL_NAME  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--version")
    p.add_argument("--alias", default=ALIAS)
    args = p.parse_args()

    setup_mlflow()
    client = MlflowClient()
    if args.version:
        client.get_model_version(MODEL_NAME, args.version)  # fails clearly if it does not exist
        client.set_registered_model_alias(MODEL_NAME, args.alias, args.version)
        print(f"{MODEL_NAME}@{args.alias} -> v{args.version}")

    aliases = client.get_registered_model(MODEL_NAME).aliases  # {alias: version}
    for v in sorted(client.search_model_versions(f"name='{MODEL_NAME}'"),
                    key=lambda v: int(v.version)):
        tags = [a for a, n in aliases.items() if n == v.version]
        f1 = client.get_run(v.run_id).data.metrics.get("test_macro_f1", float("nan"))
        print(f"  v{v.version}  run {v.run_id[:8]}  macro F1 {f1:.4f}  {' '.join('@' + t for t in tags)}")


if __name__ == "__main__":
    main()
