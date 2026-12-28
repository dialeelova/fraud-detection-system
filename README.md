# Fraud Detection System

Scores card payments and decides: approve, review or block.
Data: IEEE-CIS Fraud Detection (Kaggle), 590,540 payments, 3.5% fraud.

## Results (latest 20% of payments)

| Model | Average precision | Frauds caught in top 3% |
|---|---|---|
| Logistic regression (baseline) | 0.169 | 23.3% |
| LightGBM | 0.575 | 51.7% |

These two models were trained on the first 80% of the data.

## Business impact
The deployed model is trained on the first 60%. Thresholds are chosen on the next 20%
(review from 0.02, block from 0.50) and tested on the last 20%.
Estimated fraud cost fell from 609,934 to 309,181 (49.3% saved).

Assumptions: a review costs $3 and always catches fraud, blocking a good
payment costs 10% of its amount, and at most 5% of validation payments are reviewed.

## Monitoring
Over three later periods, PSI showed no drift in the score, TransactionAmt, C1 or D1,
but average precision fell from 0.649 to 0.503-0.514, so performance must be tracked too.

## Run it
Download the data into `data/raw`, then:

    pip install -r requirements.txt
    docker run -d --name fraud-db -e POSTGRES_PASSWORD=postgres -p 127.0.0.1:5432:5432 postgres:17
    python src/thresholds.py
    uvicorn src.api:app
    python -m pytest
    python src/monitor.py

## Experiment: card history features
Added past payment counts, time since last payment and amount vs usual.
Validation average precision (without -> with): 0.590 -> 0.592, 0.579 -> 0.577, 0.611 -> 0.617.
No clear gain, so they are not in the deployed model.

## Next steps
Tuning and evaluation, database, live payment replay, review queue, retraining, Docker and CI.

## Tuning
Mean validation average precision over two periods rose from 0.600 to 0.610 with bigger trees (256 leaves).
On the test period, cost saved was lower than with 64 leaves (49.3% vs 53.8%). The choice was
made on validation cost (294,933 vs 301,715), so savings clearly vary between periods.
The model comparison table above uses the earlier 64-leaf model.

## Analyst screen
Flagged payments with the main reasons for each, for an analyst to check.

![Review queue](docs/review-queue.jpg)

## Retraining
`src/retrain.py` trains a new model on the first 70% of payments, picks its thresholds on the next 10%
and compares it with the current model on the following 10%. It replaces the model only if the cost is
at least 1% lower. In this run cost fell from 135,784 to 111,392 (about 18%). Earlier results in this
README are for the previous model. Labels are assumed to be known by the time of retraining.

    python src/retrain.py
