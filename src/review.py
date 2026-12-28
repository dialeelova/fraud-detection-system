from html import escape
import joblib
import pandas as pd
import psycopg
from fastapi import APIRouter
from fastapi.responses import HTMLResponse, RedirectResponse
from src import db

m = joblib.load("models/model.joblib")
router = APIRouter()
with psycopg.connect(db.URL) as conn:
    conn.execute("ALTER TABLE decisions ADD COLUMN IF NOT EXISTS label BOOLEAN")

def reasons(payment):
    row = pd.DataFrame([payment]).reindex(columns=m["feats"])
    for c in m["feats"]:
        if c in m["cats"]:
            row[c] = pd.Categorical(row[c].where(row[c].isin(m["cats"][c])), categories=m["cats"][c])
        else:
            row[c] = pd.to_numeric(row[c], errors="coerce")
    parts = m["model"].booster_.predict(row, pred_contrib=True)[0][:-1]
    top = sorted(zip(parts, m["feats"]), reverse=True)[:3]
    return ", ".join(f"{f} = {payment.get(f, 'missing')}" for v, f in top if v > 0)

@router.get("/review", response_class=HTMLResponse)
def queue():
    with psycopg.connect(db.URL) as conn:
        items = conn.execute("""SELECT id, payment, probability, action FROM decisions
            WHERE action <> 'approve' AND label IS NULL
            ORDER BY probability DESC LIMIT 20""").fetchall()
    html = "<h1>Review queue</h1><table border=1 cellpadding=6>"
    html += "<tr><th>ID</th><th>Amount</th><th>Risk</th><th>Action</th><th>Main reasons</th><th>Your answer</th></tr>"
    for i, payment, p, action in items:
        buttons = "".join(
            f"<form method=post action='/review/{i}/{v}' style='display:inline'><button>{t}</button></form>"
            for v, t in [("fraud", "Fraud"), ("ok", "Not fraud")])
        html += (f"<tr><td>{i}</td><td>{escape(str(payment.get('TransactionAmt')))}</td><td>{p:.0%}</td>"
                 f"<td>{action}</td><td>{escape(reasons(payment))}</td><td>{buttons}</td></tr>")
    return html + "</table>"

@router.post("/review/{item}/{answer}")
def answer(item: int, answer: str):
    if answer in ["fraud", "ok"]:
        with psycopg.connect(db.URL) as conn:
            conn.execute("UPDATE decisions SET label = %s WHERE id = %s", (answer == "fraud", item))
    return RedirectResponse("/review", status_code=303)
