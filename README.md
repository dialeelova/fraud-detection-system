# Fraud Detection System

Scores card payments and decides to **approve, review or block** them.

Data: IEEE-CIS Fraud Detection (Kaggle), 590,540 payments, 3.5% fraud.

## Features
- LightGBM model with cost-based decision thresholds
- FastAPI scoring service that saves every decision to PostgreSQL
- Live payment replay
- Analyst review queue with the main reasons for each flag
- Drift and performance monitoring
- Retraining that replaces the model only if it costs less
- Docker and automatic tests with GitHub Actions

![Review queue](docs/review-queue.jpg)

## Results
All splits are by time, so models are tested on later payments.

**Model comparison** (trained on first 80%, tested on last 20%)

| Model | Average precision | Frauds caught in top 3% |
|---|---|---|
| Logistic regression | 0.169 | 23.3% |
| LightGBM (64 leaves) | 0.575 | 51.7% |

**Business cost** (256 leaves, trained on first 60%, thresholds from next 20%, tested on last 20%):
estimated fraud cost fell from 609,934 with no system to 309,181 (49.3% saved).

**Retraining:** a model trained on the first 70% cost 111,392 against 135,784 for the previous one
on the following 10% (about 18% lower), so it replaced it.

## Findings
| Tested | Result | Decision |
|---|---|---|
| Bigger trees (256 leaves) | Validation precision up from 0.600 to 0.610, but test savings down from 53.8% to 49.3% | Kept, as the choice was made on validation data |
| Card history features | No clear gain in three periods | Left out |
| Drift check (before retraining) | No drift found, but precision fell from 0.649 to about 0.51 | Performance needs tracking too |

## Limitations
- Costs are assumed: a review costs 3, and blocking a good payment costs 10% of its amount.
- Reviews are assumed to always catch fraud.
- Retraining needs confirmed fraud labels. Review answers are not used yet.
- Many features are anonymised, so flag reasons are hard to interpret.
- The review page has no login and is for local use only.

## How to run
Download the [Kaggle data](https://www.kaggle.com/competitions/ieee-fraud-detection/data) into `data/raw`.

**1. Set up**

    pip install -r requirements.txt
    docker run -d --name fraud-db -e POSTGRES_PASSWORD=postgres -p 127.0.0.1:5432:5432 postgres:17

**2. Train and start the API**

    python src/thresholds.py
    uvicorn src.api:app

**3. Send test payments** (second terminal)

    python src/replay.py

The review queue is then available at `http://127.0.0.1:8000/review`.

| Task | Command |
|---|---|
| Run tests | `python -m pytest` |
| Check drift | `python src/monitor.py` |
| Retrain | `python src/retrain.py` |
