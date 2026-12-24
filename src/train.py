import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score

df = pd.read_csv("data/raw/train_transaction.csv")
ids = pd.read_csv("data/raw/train_identity.csv")
df = df.merge(ids, on="TransactionID", how="left").sort_values("TransactionDT")
for col in df.columns:
    if not pd.api.types.is_numeric_dtype(df[col]):
        df[col] = df[col].astype("category")

feats = [c for c in df.columns if c not in ["TransactionID", "isFraud", "TransactionDT"]]
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:].copy()

model = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=64, verbose=-1)
model.fit(train[feats], train.isFraud)
test["score"] = model.predict_proba(test[feats])[:, 1]

flagged = test.nlargest(int(len(test) * 0.03), "score")
fraud = test[test.isFraud == 1]
caught = flagged[flagged.isFraud == 1]

print("Average precision:", round(average_precision_score(test.isFraud, test.score), 3))
print("Precision in top 3%:", round(flagged.isFraud.mean(), 3))
print("Frauds caught:", round(len(caught) / len(fraud), 3))
print("Fraud money caught:", round(caught.TransactionAmt.sum() / fraud.TransactionAmt.sum(), 3))
