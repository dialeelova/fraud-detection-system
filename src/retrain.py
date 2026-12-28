import shutil
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

PATH = "models/model.joblib"
old = joblib.load(PATH)
feats = old["feats"]

df = pd.read_csv("data/raw/train_transaction.csv")
ids = pd.read_csv("data/raw/train_identity.csv")
df = df.merge(ids, on="TransactionID", how="left").sort_values("TransactionDT")
df = df.astype({c: "float32" for c in df.select_dtypes("float64").columns})
n = len(df)
train = df.iloc[:int(n * 0.7)]
val = df.iloc[int(n * 0.7):int(n * 0.8)]
holdout = df.iloc[int(n * 0.8):int(n * 0.9)]

def prepare(frame, cats):
    out = frame[feats].copy()
    for c, values in cats.items():
        out[c] = pd.Categorical(out[c].where(out[c].isin(values)), categories=values)
    return out

def cost(frame, p, low, high):
    fraud, amount = frame.isFraud.to_numpy() == 1, frame.TransactionAmt.to_numpy()
    review = (p >= low) & (p < high)
    total = amount[(p < low) & fraud].sum() + 0.10 * amount[(p >= high) & ~fraud].sum()
    return total + 3 * review.sum(), review.mean()

cats = {c: pd.Index(train[c].dropna().unique()) for c in old["cats"]}
model = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=256, verbose=-1)
model.fit(prepare(train, cats), train.isFraud)

p_val = model.predict_proba(prepare(val, cats))[:, 1]
options = []
for low in [0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3]:
    for high in [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
        if low <= high:
            total, share = cost(val, p_val, low, high)
            if share <= 0.05:
                options.append((total, low, high))
_, low, high = min(options)
new = {"model": model, "feats": feats, "cats": cats, "low": low, "high": high}

results = []
for m in [old, new]:
    p = m["model"].predict_proba(prepare(holdout, m["cats"]))[:, 1]
    results.append(cost(holdout, p, m["low"], m["high"])[0])
print("Current model cost:", round(results[0]))
print("New model cost:", round(results[1]))

if results[1] < results[0] * 0.99:
    shutil.copy(PATH, "models/model_previous.joblib")
    joblib.dump(new, PATH)
    print("New model saved (previous one backed up)")
else:
    print("Kept the current model")
