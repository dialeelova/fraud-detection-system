import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score

df = pd.read_csv("data/raw/train_transaction.csv")
ids = pd.read_csv("data/raw/train_identity.csv")
df = df.merge(ids, on="TransactionID", how="left").sort_values("TransactionDT")
for c in df.columns:
    if not pd.api.types.is_numeric_dtype(df[c]):
        df[c] = df[c].astype("category")
    elif df[c].dtype == "float64":
        df[c] = df[c].astype("float32")
feats = [c for c in df.columns if c not in ["TransactionID", "isFraud", "TransactionDT"]]

settings = {
    "current": {},
    "smaller trees": {"num_leaves": 31},
    "bigger trees": {"num_leaves": 256},
    "more careful": {"num_leaves": 256, "min_child_samples": 100, "colsample_bytree": 0.5},
}
for name, extra in settings.items():
    scores = []
    for start in [0.4, 0.6]:
        a, b = int(len(df) * start), int(len(df) * (start + 0.2))
        params = {"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 64, "verbose": -1, **extra}
        model = lgb.LGBMClassifier(**params)
        model.fit(df[feats].iloc[:a], df.isFraud.iloc[:a])
        p = model.predict_proba(df[feats].iloc[a:b])[:, 1]
        scores.append(average_precision_score(df.isFraud.iloc[a:b], p))
    print(name, [round(s, 3) for s in scores], "mean", round(sum(scores) / 2, 3), flush=True)
