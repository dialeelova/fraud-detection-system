import numpy as np
import pandas as pd
import lightgbm as lgb

df = pd.read_csv("data/raw/train_transaction.csv")
ids = pd.read_csv("data/raw/train_identity.csv")
df = df.merge(ids, on="TransactionID", how="left").sort_values("TransactionDT")
for col in df.columns:
    if not pd.api.types.is_numeric_dtype(df[col]):
        df[col] = df[col].astype("category")

feats = [c for c in df.columns if c not in ["TransactionID", "isFraud", "TransactionDT"]]
a, b = int(len(df) * 0.6), int(len(df) * 0.8)
train, val, test = df.iloc[:a], df.iloc[a:b], df.iloc[b:]

model = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=256, verbose=-1)
model.fit(train[feats], train.isFraud)

def cost(d, p, low, high):
    review = (p >= low) & (p < high)
    missed = d.TransactionAmt[(p < low) & (d.isFraud == 1)].sum()
    blocked = 0.10 * d.TransactionAmt[(p >= high) & (d.isFraud == 0)].sum()
    return missed + blocked + 3 * review.sum(), review.mean()

p_val = model.predict_proba(val[feats])[:, 1]
options = []
for low in [0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3]:
    for high in [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
        if low <= high:
            total, share = cost(val, p_val, low, high)
            if share <= 0.05:
                options.append((total, low, high))
_, low, high = min(options)

p_test = model.predict_proba(test[feats])[:, 1]
total, share = cost(test, p_test, low, high)
nothing = test.TransactionAmt[test.isFraud == 1].sum()
print("Review from:", low, "Block from:", high)
print("Review share:", round(share, 3), "Block share:", round(np.mean(p_test >= high), 3))
print("Cost with no system:", round(nothing))
print("Cost with system:", round(total))
print("Saved:", round(1 - total / nothing, 3))

import os, joblib
cats = {c: df[c].cat.categories for c in feats if df[c].dtype == "category"}
os.makedirs("models", exist_ok=True)
joblib.dump({"model": model, "feats": feats, "cats": cats,
             "low": low, "high": high}, "models/model.joblib")
print("Validation cost:", round(min(options)[0]))
