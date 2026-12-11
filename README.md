# Sentiment Analysis MLOps Pipeline

[![CI](https://github.com/RaghavAgarwa010/sentiment-analysis-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/RaghavAgarwa010/sentiment-analysis-mlops/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-serving-009688)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED)

An end-to-end MLOps pipeline for movie-review sentiment analysis. It fine-tunes **DistilBERT** on IMDb, serves it through **FastAPI**, watches for **data drift** with Evidently AI, and ships through **GitHub Actions → GitHub Container Registry → AWS EC2** with Docker Compose and nginx.

The goal was to go beyond a notebook: to train, serve, monitor, test, containerize and deploy a model the way it's done in production.

<!-- Add a dashboard screenshot here, e.g.:
![Dashboard](docs/dashboard.png)
-->

---

## Architecture

```mermaid
flowchart LR
    subgraph Training["Training (local GPU)"]
        A[IMDb dataset<br/>HF Datasets] --> B[make_dataset.py<br/>train / val / test split]
        B --> C[train.py<br/>DistilBERT fine-tuning]
        C -->|metrics, params, model| D[(MLflow)]
        C -->|best checkpoint| E[(Hugging Face Hub<br/>model registry)]
    end

    subgraph CI["CI/CD (GitHub Actions)"]
        F[push to main] --> G[pytest]
        F --> H[docker build]
        G & H --> I[push images to GHCR]
    end

    subgraph Serving["Serving (Docker Compose on EC2)"]
        N[nginx :80] -->|/api/| API[FastAPI<br/>/predict]
        N -->|/| UI[Streamlit dashboard]
        UI -->|HTTP| API
        API -->|background task| L[(predictions_log.csv<br/>shared volume)]
        L --> DR[Evidently drift report]
        DR --> UI
    end

    E -->|downloaded at startup| API
    I -->|docker compose pull| Serving
```

## Features

- **Fine-tuned transformer:** `distilbert-base-uncased` trained with a custom PyTorch loop (AdamW, linear warmup, gradient clipping). The best checkpoint is picked by validation F1.
- **Experiment tracking:** every run logs params, per-epoch metrics and the final model to MLflow.
- **Model registry on Hugging Face Hub:** weights never go into git or the Docker image. The API downloads them on first start and caches them in a Docker volume.
- **Production API:** FastAPI with Pydantic validation, model loading at startup (`lifespan`), threadpool inference, and non-blocking prediction logging.
- **Drift monitoring:** Evidently AI compares live predictions against a 3,000-review stratified reference set.
- **Dashboard:** Streamlit app with live prediction and an on-demand drift report.
- **CI/CD:** tests and image build run in parallel. Images are pushed to GHCR only when both pass on `main`.
- **Deployment:** three-service Docker Compose stack (API, Streamlit, nginx reverse proxy) on AWS EC2.

## Results

| Model | Data | Validation F1 (weighted) |
|---|---|---|
| DistilBERT (fine-tuned, 3 epochs) | IMDb: 22,500 train / 2,500 val | **≈ 0.91** |

Hyperparameters: max length 256, batch size 32, learning rate 2e-5, weight decay 0.01, 10% warmup.

## Tech stack

| Area | Tools |
|---|---|
| Modelling | PyTorch, Hugging Face Transformers, scikit-learn |
| Experiment tracking | MLflow |
| Model registry | Hugging Face Hub |
| Serving | FastAPI, Pydantic, Uvicorn |
| Monitoring | Evidently AI 0.7.21, Streamlit |
| Containers | Docker, Docker Compose, nginx |
| CI/CD | GitHub Actions, GitHub Container Registry |
| Cloud | AWS EC2 |

---

## API

**`POST /predict`**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "One of the best films I have seen this year."}'
```

```json
{
  "label": "positive",
  "confidence": 0.9869,
  "scores": { "negative": 0.0131, "positive": 0.9869 }
}
```

Empty or whitespace-only text returns `422`. Behind nginx, the same endpoint is at `/api/predict`. Interactive docs are at `/docs`.

---

## Getting started

### Prerequisites

- Python 3.11
- A Hugging Face token with read access to the model repo (`HF_TOKEN`)
- Docker (only for the full stack)

The default model repo (`Raghav0511/distilbert-sentiment-imdb`) is private. To use your own model, train one (see below), push it with `scripts/push_model_to_hub.py`, and set `HF_REPO_ID` to your repo.

### Run locally

```bash
git clone https://github.com/RaghavAgarwa010/sentiment-analysis-mlops.git
cd sentiment-analysis-mlops

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

export HF_TOKEN=hf_...          # Windows: set HF_TOKEN=hf_...

# Quick check: downloads the model on first run, then uses the cache
python src/models/predict.py --text "great movie"

# API
uvicorn api.main:app --reload --port 8000

# Dashboard (in a second terminal)
pip install -r requirements-streamlit.txt
streamlit run src/app/streamlit_app.py
```

Run every command from the project root, because paths like `logs/` and `data/reference/` are relative to it.

### Run the full stack with Docker Compose

```bash
echo "HF_TOKEN=hf_..." > .env
docker compose pull
docker compose up -d
```

| URL | Service |
|---|---|
| `http://localhost/` | Streamlit dashboard |
| `http://localhost/api/docs` | FastAPI docs |

### Train your own model

```bash
python src/data/make_dataset.py                 # download IMDb and create splits
python src/models/train.py --dev_run            # smoke test on 500 samples
python src/models/train.py --epochs 3           # full training (GPU recommended)
mlflow ui                                       # compare runs at http://localhost:5000
python src/monitoring/make_reference_data.py    # rebuild the drift reference set
```

### Tests

```bash
pytest
```

---

## Project structure

```
├── api/
│   ├── main.py                  # FastAPI app: lifespan model loading, /predict
│   └── logger_utils.py          # appends each prediction to logs/predictions_log.csv
├── src/
│   ├── data/make_dataset.py     # IMDb download and train/val/test split
│   ├── models/
│   │   ├── train.py             # fine-tuning loop with MLflow tracking
│   │   └── predict.py           # model download/caching and inference
│   ├── monitoring/
│   │   ├── drift.py             # Evidently drift report
│   │   └── make_reference_data.py
│   └── app/streamlit_app.py     # monitoring dashboard
├── data/reference/              # 3,000-row reference set for drift detection
├── scripts/                     # push model to HF Hub, manual load test
├── tests/test_api.py
├── Dockerfile                   # API image (CPU-only PyTorch)
├── Dockerfile.streamlit         # dashboard image
├── docker-compose.yml           # api + streamlit + nginx
├── nginx.conf                   # reverse proxy (websocket-enabled for Streamlit)
└── .github/workflows/ci.yml     # test → build → push to GHCR
```

---

## Design decisions and lessons learned

- **Weights live on Hugging Face Hub, not in git or the image.** Git history is permanent, so large binaries must never be committed. The API checks for a local copy at startup and downloads one if it's missing. Images stay small, the private model is never baked into a published image, and swapping models needs no rebuild.
- **Sync endpoint for CPU-bound inference.** `/predict` is a plain `def`, not `async def`. PyTorch inference never awaits, so inside `async def` it would block the event loop and stall every other request. A sync endpoint runs in FastAPI's threadpool instead.
- **`.dockerignore` can fail silently.** Excluding `src/monitoring/` and the reference CSV built fine but broke the drift endpoint at runtime. Every exclusion needs checking against what the container actually reads.
- **Evidently needs schema parity.** The reference and current data must have identical columns before they're wrapped in `Dataset.from_pandas()`, or it raises `ValueError`.
- **Log and ship the best checkpoint, not the last epoch.** The final report and the MLflow model come from reloading the best saved checkpoint.
- **CI jobs don't share anything.** Each GitHub Actions job runs on a fresh VM, so files and secrets must be provided per job. Images are pushed only after tests and build pass on `main`, never from pull requests.
- **Small instances need swap.** A 1 GB `t3.micro` froze under Docker plus PyTorch until a swap file was added.

## Roadmap

- [ ] Prediction drift (label and confidence distribution) alongside text drift
- [ ] Automated retraining triggered by drift
- [ ] Data versioning with DVC
- [ ] Unit tests with a mocked model, so CI doesn't need the real weights
- [ ] Migration to AWS ECS Fargate with images in ECR

## Author

**Raghav Agarwal**: [GitHub](https://github.com/RaghavAgarwa010)
