import numpy as np

def add_history(df):
    df = df.sort_values("TransactionDT", kind="stable").reset_index(drop=True)
    key = df.card1.astype(str) + "_" + df.addr1.fillna(-1).astype(str)
    g = df.groupby(key, sort=False)
    n = g.cumcount()
    past_sum = g.TransactionAmt.cumsum() - df.TransactionAmt
    df["past_count"] = n
    df["secs_since_last"] = g.TransactionDT.diff()
    df["amt_vs_usual"] = df.TransactionAmt / (past_sum / n.where(n > 0))
    times = df.TransactionDT.to_numpy()
    for name, window in [("count_1h", 3600), ("count_24h", 86400)]:
        out = np.zeros(len(df))
        for idx in g.indices.values():
            t = times[idx]
            out[idx] = np.arange(len(t)) - np.searchsorted(t, t - window)
        df[name] = out
    return df
