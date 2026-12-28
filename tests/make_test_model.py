import os
import joblib
import lightgbm as lgb
import pandas as pd

PATH = "models/model.joblib"
if not os.path.exists(PATH):
    cats = {"ProductCD": pd.Index(["W", "C"])}
    X = pd.DataFrame({"TransactionAmt": range(200),
                      "ProductCD": pd.Categorical(["W", "C"] * 100, categories=cats["ProductCD"])})
    model = lgb.LGBMClassifier(n_estimators=5, verbose=-1).fit(X, [0, 0, 0, 1] * 50)
    os.makedirs("models", exist_ok=True)
    joblib.dump({"model": model, "feats": list(X.columns), "cats": cats,
                 "low": 0.05, "high": 0.5}, PATH)
