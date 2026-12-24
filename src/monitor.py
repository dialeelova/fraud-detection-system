import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

m = joblib.load("models/model.joblib")
df = pd.read_csv("data/raw/train_transaction.csv")
ids = pd.read_csv("data/raw/train_identity.csv")
df = df.merge(ids, on="TransactionID", how="left").sort_values("TransactionDT")
for c, cats in m["cats"].items():
    df[c] = pd.Categorical(df[c].where(df[c].isin(cats)), categories=cats)
df["score"] = m["model"].predict_proba(df[m["feats"]])[:, 1]

cut = int(len(df) * 0.6)
train, later = df.iloc[:cut], df.iloc[cut:]

def psi(old, new):
    edges = np.unique(old.quantile(np.linspace(0, 1, 11)).dropna())
    edges[0], edges[-1] = -np.inf, np.inf
    a = pd.cut(old, edges).value_counts(normalize=True, sort=False, dropna=False)
    b = pd.cut(new, edges).value_counts(normalize=True, sort=False, dropna=False)
    a, b = a.clip(lower=1e-4), b.clip(lower=1e-4)
    return float(((b - a) * np.log(b / a)).sum())

period = (later.TransactionDT - later.TransactionDT.min()) // (30 * 86400)
for n, g in later.groupby(period):
    print(f"Period {n + 1}: rows={len(g)} fraud={g.isFraud.mean():.3f} "
          f"AP={average_precision_score(g.isFraud, g.score):.3f}")
    for col in ["score", "TransactionAmt", "C1", "D1"]:
        value = psi(train[col], g[col])
        print(f"   {col}: PSI={value:.3f} {'DRIFT' if value > 0.2 else 'ok'}")
