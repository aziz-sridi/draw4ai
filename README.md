<div align="center">

# ✏️ draw4ai

### You doodle. The AI guesses. Usually right.

A *Quick, Draw!* classifier with the whole MLOps chain around it:
tracked training, model registry, API, containers, CI/CD and Kubernetes.

[![CI](https://github.com/aziz-sridi/draw4ai/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/aziz-sridi/draw4ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-train-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-serve-005CED?style=flat-square&logo=onnx&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2?style=flat-square&logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=flat-square&logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/GHCR-image-2496ED?style=flat-square&logo=docker&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-ready-326CE5?style=flat-square&logo=kubernetes&logoColor=white)

<a href="#-play-with-it">Play</a> ·
<a href="#-the-chain">The chain</a> ·
<a href="#-results">Results</a> ·
<a href="#-quick-start">Quick start</a> ·
<a href="#-docker">Docker</a> ·
<a href="#-cicd">CI/CD</a> ·
<a href="#%EF%B8%8F-kubernetes">Kubernetes</a> ·
<a href="#-api">API</a>

</div>

> [!NOTE]
> MLOps class project (Polytechnic School of Sousse, 2026-2027). The model is deliberately small: it knows
> **10 things** and answers on a CPU in about **0.3 ms**. The real star is the pipeline around it.

## 🎨 Play with it

<p align="center">
  <img src="docs/media/demo.gif" width="700" alt="Drawing a house stroke by stroke: the guess goes from star to house at 100%">
  <br>
  <sub>Four lines in, it already suspects a house. Add a roof and it's sure.</sub>
</p>

**Live:** http://vps-51948638.vps.ovh.net:8000. Or run it yourself with `docker compose` ([below](#-docker)).

It knows: ✈️ airplane · 🍎 apple · 🚲 bicycle · 🐱 cat · 🕐 clock · 🐟 fish · 🏠 house · ⭐ star · 🌳 tree · ☂️ umbrella

| | Feature | What it does |
|---|---|---|
| ✏️ | **Live guessing** | A prediction after every stroke, with the top 3 and their probabilities. |
| 🧽 | **Eraser + undo** | Rub out a stray line (`E`), undo the last stroke or erase (`Ctrl+Z`), clear everything (`Del`). |
| 🎲 | **Drawing prompt** | "Try drawing: a cat" when you can't think of anything. |
| 👀 | **What the model sees** | The 28×28 image actually sent to the model, preprocessed exactly like the training data. |

## 🔗 The chain

```mermaid
flowchart LR
    A["📦 Data<br/>Lab 1"] --> B["📈 MLflow tracking<br/>Lab 3"]
    B --> C["🏷️ Registry + API<br/>Lab 4"]
    C --> D["🐳 Docker<br/>Lab 5"]
    D --> E["🔁 CI/CD<br/>Lab 6"]
    E --> F["☸️ Kubernetes<br/>Lab 7"]
    G["🌿 Git and GitHub (Lab 2): every step is versioned, one branch per part, develop = latest version"]
```

| Step | What happens | Files |
|---|---|---|
| 📦 Data | Google's [Quick, Draw!](https://quickdraw.withgoogle.com/data) bitmaps, fetched with HTTP Range requests (only the rows needed, retried on failure) | `data/download_data.py` |
| 📓 First model | Look at the doodles, logistic regression vs MLP baselines | `notebooks/quickdraw_model.ipynb` |
| 📈 Training | PyTorch on GPU, 3 compared runs (MLP / CNN / CNN + augmentation) + an autologged scikit-learn baseline, models logged as ONNX | `training/train_mlflow.py`, `training/train_autolog.py`, `training/lire_runs.py` |
| 🏷️ Registry | Best run by macro F1 → `quickdraw-classifier@champion` → exported to `api/model/`; move the alias to roll back | `registry/*.py` |
| ⚡ API | FastAPI + ONNX Runtime, CPU only, no PyTorch in the image: `/`, `/health`, `/predict` | `api/app.py`, `api/static/index.html` |
| 🧪 Tests | Endpoints, input validation, accuracy on unseen drawings, CI-trained model | `tests/` |
| 🐳 Docker | 480 MB API image, compose with API + MLflow, one command | `docker/` |
| 🔁 CI/CD | GitHub Actions (train in CI → pytest → build → smoke test → GHCR from `develop`), same chain in Jenkins | `.github/workflows/ci.yml`, `Jenkinsfile`, `ci/` |
| ☸️ Kubernetes | 2 replicas, probes, resources, zero-downtime rolling update | `k8s/` |

## 🏆 Results

10 classes × 15,000 drawings, a stratified 80/20 split. Selection metric: **macro F1**, so no class gets sacrificed.

| Run | Macro F1 | Notes |
|---|---|---|
| Logistic regression (autolog) | 0.774 | The "how hard can it be" baseline |
| MLP | 0.924 | Treats pixels as a list and ignores their neighbours |
| CNN | 0.974 | Convolutions see strokes and shapes |
| **CNN + augmentation** 🏆 | **0.975** | Random rotation, scale and shift: the champion |

The champion gets **97.5%** right on the first guess and **99.1%** within the top 3. On 200 drawings it never saw, it gets **98.5%**.
Its favourite mistakes: spiky airplanes it calls stars, fish it calls airplanes, and umbrellas it calls trees
(a dome on a stick is a dome on a stick). Details: [docs/REFLEXION.md](docs/REFLEXION.md).

## 🚀 Quick start

```bash
python -m venv .venv
.venv\Scripts\activate                     # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or .../whl/cpu
pip install -r requirements-dev.txt

# the 10 classes the API serves (~120 MB)
python data/download_data.py --classes airplane,apple,bicycle,cat,clock,fish,house,star,tree,umbrella \
       --per-class 15000 --out data/quickdraw10

python training/train_mlflow.py --arch mlp --epochs 15
python training/train_mlflow.py --arch cnn --epochs 15
python training/train_mlflow.py --arch cnn --augment --epochs 20
python training/train_autolog.py              # scikit-learn baseline, autologged
python training/lire_runs.py                  # compare runs, best first

python registry/register_model.py             # best run -> @champion
python registry/load_champion.py              # load it back, check it on unseen drawings
python registry/exporter_modele.py            # @champion -> api/model/

pytest
uvicorn api.app:app --port 8000               # open http://localhost:8000
```

<details>
<summary><strong>More registry moves</strong></summary>

```bash
python registry/deplacer_alias.py                 # list versions and aliases
python registry/deplacer_alias.py --version 1     # roll the champion back to v1
python registry/charger_modele.py --version 2     # load and check any version
```

MLflow UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db` → http://localhost:5000.
Set `MLFLOW_TRACKING_URI` to log to a tracking server instead.

</details>

<details>
<summary><strong>Feeling brave? All 345 classes</strong></summary>

```bash
python data/download_data.py                  # 345 classes x 50,000 drawings = 13.5 GB
python training/train_mlflow.py --data data/quickdraw --epochs 8
```

The 13.5 GB stay in RAM as uint8 and are streamed to the GPU in chunks while the previous chunk trains
(bf16 autocast and channels-last: about 29k images/s on an RTX 5070 Ti).

</details>

## 🐳 Docker

One command starts the API and an MLflow tracking server:

```bash
docker compose -f docker/docker-compose.yml up -d --build
```

| Service | URL | |
|---|---|---|
| API + drawing page | http://localhost:8000 | public |
| MLflow | http://localhost:5000 | localhost only (no login) |

On a server, skip the build and pull the image published by the CI:

```bash
git clone https://github.com/aziz-sridi/draw4ai.git && cd draw4ai
docker compose -f docker/docker-compose.yml pull
docker compose -f docker/docker-compose.yml up -d --no-build
ssh -L 5000:localhost:5000 <server>              # to open MLflow from your laptop
```

## 🔁 CI/CD

```mermaid
flowchart LR
    P["git push"] --> I["Install"] --> T["Train in the CI<br/>(CPU, 200 drawings x 345 classes)"]
    T --> Q["pytest<br/>API + CI model"] --> B["Build image"] --> S["Smoke test<br/>/health + /predict"]
    S -->|develop only| G["📦 ghcr.io/aziz-sridi/draw4ai<br/>:latest + :sha-xxxxxxx"]
```

- **GitHub Actions** ([ci.yml](.github/workflows/ci.yml)) runs on every push and pull request.
  It publishes to GHCR only from `develop`.
- **Jenkins** ([Jenkinsfile](Jenkinsfile)) runs the same stages and is triggered by a GitHub webhook.

<details>
<summary><strong>Set up Jenkins</strong></summary>

1. Start it: `docker compose -f jenkins/docker-compose.yml up -d --build`, then open `http://<host>:8080`.
2. Unlock it with `docker compose -f jenkins/docker-compose.yml exec jenkins cat /var/jenkins_home/secrets/initialAdminPassword`,
   install the suggested plugins and create your admin user.
3. **Manage Jenkins → Credentials**: add a *Username with password* credential with ID `ghcr`.
   The username is your GitHub user; the password is a token with the `write:packages` scope.
4. **New Item → Multibranch Pipeline**: set the source to GitHub and `https://github.com/aziz-sridi/draw4ai.git`.
5. **GitHub → Settings → Webhooks**: Payload URL `http://<host>:8080/github-webhook/`,
   content type `application/json`, *Just the push event*.

The Jenkins container uses the host's Docker through its socket. That access equals root on the host,
so only run it on a machine you control.

</details>

## ☸️ Kubernetes

```bash
kubectl apply -f k8s/                         # ConfigMap + Deployment (2 replicas) + Service (NodePort 30080)
kubectl rollout status deployment/draw4ai-api
curl http://localhost:30080/health
```

**Zero-downtime update.** `maxUnavailable: 0`, `maxSurge: 1` and a readiness probe on `/health` mean an old pod
is only removed once its replacement answers. A `preStop` pause lets the Service stop routing to it first. Try it:

```bash
# terminal 1: hammer the API
while true; do curl -s -o /dev/null -w "%{http_code} " http://localhost:30080/health; sleep 0.2; done
# terminal 2: roll out another image
kubectl set image deployment/draw4ai-api api=ghcr.io/aziz-sridi/draw4ai:sha-<commit>
kubectl rollout status deployment/draw4ai-api   # terminal 1 keeps printing 200
kubectl rollout undo deployment/draw4ai-api     # and back
```

## ⚡ API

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

Wrong length, values outside [0, 1], non-numbers or a blank drawing → `422`. Interactive docs: `/docs`.

<details>
<summary><strong>Repository layout</strong></summary>

```text
draw4ai/
├── .github/workflows/ci.yml   GitHub Actions: train in CI, test, build, publish to GHCR
├── Jenkinsfile                the same pipeline for Jenkins
├── jenkins/                   Jenkins image (python + docker CLI) and its compose file
├── data/                      dataset download (the data itself is not in Git)
├── notebooks/                 first model: data exploration and baselines
├── training/                  MLflow-tracked training, autolog baseline, run comparison
├── registry/                  register, load, move the alias, export to api/model
├── api/                       FastAPI app, drawing page, exported ONNX model
├── tests/                     API tests, CI-model tests, unseen sample drawings
├── ci/                        training run inside the CI
├── docker/                    API Dockerfile, compose with API + MLflow
├── k8s/                       ConfigMap, Deployment, Service
└── docs/                      reflection on the runs, README media
```

</details>

<div align="center">
  <br>
  <img src="docs/media/screenshot.png" width="420" alt="The drawing page guessing a house at 100%">
  <p><strong>Thanks for scrolling this far. Now go draw a cat. 🐱</strong></p>
</div>
