import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score
from features import add_history

df = pd.read_csv("data/raw/train_transaction.csv")
ids = pd.read_csv("data/raw/train_identity.csv")
df = add_history(df.merge(ids, on="TransactionID", how="left"))
for c in df.columns:
    if not pd.api.types.is_numeric_dtype(df[c]):
        df[c] = df[c].astype("category")

new = ["past_count", "secs_since_last", "amt_vs_usual", "count_1h", "count_24h"]
base = [c for c in df.columns if c not in new + ["TransactionID", "isFraud", "TransactionDT"]]
for start in [0.4, 0.5, 0.6]:
    a, b = int(len(df) * start), int(len(df) * (start + 0.2))
    train, val = df.iloc[:a], df.iloc[a:b]
    print("Trained on first", start)

    for name, feats in [("Without history", base), ("With history", base + new)]:
        model = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=64, verbose=-1)
        model.fit(train[feats], train.isFraud)
        p = model.predict_proba(val[feats])[:, 1]
        print(name, round(average_precision_score(val.isFraud, p), 3))
