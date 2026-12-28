import json
import time
import pandas as pd
import httpx

df = pd.read_csv("data/raw/train_transaction.csv")
ids = pd.read_csv("data/raw/train_identity.csv")
df = df.merge(ids, on="TransactionID", how="left").sort_values("TransactionDT")
stream = df.iloc[int(len(df) * 0.8):].head(500)

rows = json.loads(stream.drop(columns="isFraud").to_json(orient="records"))
counts = {}
with httpx.Client(base_url="http://127.0.0.1:8000", timeout=30) as client:
    for row, fraud in zip(rows, stream.isFraud):
        payment = {k: v for k, v in row.items() if v is not None}
        r = client.post("/score", json=payment)
        r.raise_for_status()
        action = r.json()["action"]
        total, bad = counts.get(action, (0, 0))
        counts[action] = (total + 1, bad + int(fraud))
        time.sleep(0.05)

for action, (total, bad) in counts.items():
    print(f"{action}: {total} payments, {bad} were fraud")
