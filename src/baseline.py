import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

feats = ["TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "dist1", "D1"]
feats += [f"C{i}" for i in range(1, 15)]

df = pd.read_csv("data/raw/train_transaction.csv",
                 usecols=feats + ["isFraud", "TransactionDT"])
df = df.sort_values("TransactionDT")
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:].copy()

model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(max_iter=1000, class_weight="balanced"))
model.fit(train[feats], train.isFraud)
test["score"] = model.predict_proba(test[feats])[:, 1]

flagged = test.nlargest(int(len(test) * 0.03), "score")
fraud = test[test.isFraud == 1]
caught = flagged[flagged.isFraud == 1]

print("Average precision:", round(average_precision_score(test.isFraud, test.score), 3))
print("Precision in top 3%:", round(flagged.isFraud.mean(), 3))
print("Frauds caught:", round(len(caught) / len(fraud), 3))
print("Fraud money caught:", round(caught.TransactionAmt.sum() / fraud.TransactionAmt.sum(), 3))
