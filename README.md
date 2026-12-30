# Quick, Draw! classifier — MLOps project

Draw something in the browser and a CNN guesses what it is, live, among 10 classes:
airplane, apple, bicycle, cat, clock, fish, house, star, tree, umbrella.
Trained on Google's [Quick, Draw!](https://quickdraw.withgoogle.com/data) dataset.
Test accuracy is 97.5% (top-3: 99.1%) and CPU inference takes about 0.3 ms per drawing.

## The chain

```
┌──────────┐   ┌────────────────┐   ┌────────────────┐   ┌──────────┐   ┌──────────┐   ┌────────────┐
│   Data   │ → │ MLflow tracking│ → │ Registry + API │ → │  Docker  │ → │  CI/CD   │ → │ Kubernetes │
│  Lab 1   │   │     Lab 3      │   │     Lab 4      │   │  Lab 5   │   │  Lab 6   │   │   Lab 7    │
└──────────┘   └────────────────┘   └────────────────┘   └──────────┘   └──────────┘   └────────────┘
  Git and GitHub (Lab 2): every step is versioned, one branch per part, develop = latest version
```

| Step | What happens | Files |
|---|---|---|
| Data | Download 15,000 drawings/class (HTTP Range requests, no full download) | `data/download_data.py` |
| Training | PyTorch on GPU, 3 compared runs logged to MLflow, model logged as ONNX | `training/train_mlflow.py`, `training/lire_runs.py` |
| Registry | Best run → `quickdraw-classifier@champion` → exported to `api/model/` | `registry/register_model.py`, `registry/exporter_modele.py` |
| API | FastAPI + ONNX Runtime (CPU, no PyTorch): `/`, `/health`, `/predict` | `api/app.py`, `api/static/index.html` |
| Tests | Endpoints, input validation, ≥ 90% accuracy on unseen drawings | `tests/test_api.py` |

Run analysis and model choice: [docs/REFLEXION.md](docs/REFLEXION.md).

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate                      # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or .../whl/cpu
pip install -r requirements-dev.txt

python data/download_data.py                # -> data/quickdraw.npz (~40 MB)

python training/train_mlflow.py --arch mlp
python training/train_mlflow.py --arch cnn
python training/train_mlflow.py --arch cnn --augment --epochs 20
python training/lire_runs.py                # compare runs, best first

python registry/register_model.py           # best run -> @champion
python registry/exporter_modele.py          # @champion -> api/model/

pytest
uvicorn api.app:app --port 8000             # open http://localhost:8000
```

MLflow UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db` → http://localhost:5000.
Set `MLFLOW_TRACKING_URI` to use a tracking server instead of the local SQLite file.

## API

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"pixels": [0.0, 0.0, ..., 1.0]}'   # exactly 784 values in [0, 1], not all 0
```

```json
{"predictions": [{"label": "star", "probability": 0.998},
                 {"label": "airplane", "probability": 0.001},
                 {"label": "fish", "probability": 0.0004}]}
```

Invalid input (wrong length, values outside [0, 1], non-numbers, blank drawing) returns `422`.

## Repository layout

```
data/            dataset download script (the .npz is not in Git)
training/        MLflow-tracked training + run comparison
registry/        registration (@champion alias) + export to api/model
api/             FastAPI app, drawing page, exported ONNX model
tests/           API tests + unseen sample drawings
docs/            reflection on the runs
```
