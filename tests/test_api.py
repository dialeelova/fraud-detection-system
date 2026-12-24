from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

def test_scores_payment():
    r = client.post("/score", json={"TransactionAmt": 100})
    assert r.status_code == 200
    assert r.json()["action"] in ["approve", "review", "block"]

def test_missing_amount():
    assert client.post("/score", json={}).status_code == 422

def test_unknown_category():
    r = client.post("/score", json={"TransactionAmt": 100, "ProductCD": "???"})
    assert r.status_code == 200
