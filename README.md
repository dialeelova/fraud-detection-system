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

## What I learned
- Bigger trees raised mean validation average precision from 0.600 to 0.610, but saved less on the test period (49.3% vs 53.8%). I kept the choice made on validation data.
- Card history features gave no clear gain (0.590 to 0.592, 0.579 to 0.577, 0.611 to 0.617), so I left them out.
- For the model before retraining, PSI showed no drift in the four values checked, yet average precision fell from 0.649 to about 0.51.

## Limitations
- Costs are assumed: a review costs 3 and catches the fraud, blocking a good payment costs 10% of its amount.
- Retraining assumes true fraud labels are already known. Analyst clicks are not used yet.
- Many feature names are anonymised, so the reasons are hard to interpret.
- The review page has no login, so it is for local use only.

## Run it
Put the Kaggle data in `data/raw`, then:

    pip install -r requirements.txt
    docker run -d --name fraud-db -e POSTGRES_PASSWORD=postgres -p 127.0.0.1:5432:5432 postgres:17
    python src/thresholds.py
    uvicorn src.api:app

In a second terminal: `python src/replay.py`, then open `/review`.

Other commands: `python -m pytest`, `python src/monitor.py`, `python src/retrain.py`.

Docker version of the API (needs the database and a trained model):

    docker build -t fraud-api .
    docker run --network host -v "$PWD/models:/app/models" fraud-api
