import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

m = joblib.load("models/model.joblib")
from src import db

db.init()
app = FastAPI()

@app.post("/score")
def score(payment: dict):
    if "TransactionAmt" not in payment:
        raise HTTPException(422, "TransactionAmt is required")
    row = pd.DataFrame([payment]).reindex(columns=m["feats"])
    for c in m["feats"]:
        if c in m["cats"]:
            row[c] = pd.Categorical(row[c].where(row[c].isin(m["cats"][c])), categories=m["cats"][c])
        else:
            row[c] = pd.to_numeric(row[c], errors="coerce")
    p = float(m["model"].predict_proba(row)[0, 1])
    action = "block" if p >= m["high"] else "review" if p >= m["low"] else "approve"
    db.save(payment, p, action)
    return {"fraud_probability": round(p, 4), "action": action}

from src.review import router
app.include_router(router)
