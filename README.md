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
(review from 0.05, block from 0.30) and tested on the last 20%.
Estimated fraud cost fell from 609,934 to 281,787 (53.8% saved).

Assumptions: a review costs $3 and always catches fraud, blocking a good
payment costs 10% of its amount, and at most 5% of validation payments are reviewed.

## Monitoring
Over three later periods, PSI showed no drift in the score, TransactionAmt, C1 or D1,
but average precision fell from 0.634 to 0.500-0.523, so performance must be tracked too.

## Run it
Download the data into `data/raw`, then:

    pip install -r requirements.txt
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
