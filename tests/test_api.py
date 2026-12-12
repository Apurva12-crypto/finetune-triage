import os, sys
os.environ["BACKEND"] = "stub"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "serve"))
from concurrent.futures import ThreadPoolExecutor
from fastapi.testclient import TestClient
from app import app

def test_health_and_classify():
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ok"
        r = c.post("/classify", json={"text": "my card has not arrived"}); assert r.status_code == 200
        assert r.json()["intent"] == "card_arrival" and r.json()["latency_ms"] >= 0

def test_validation():
    with TestClient(app) as c:
        assert c.post("/classify", json={"text": ""}).status_code == 422
        assert c.post("/classify", json={}).status_code == 422

def test_concurrent_requests_are_batched_and_answered_correctly():
    with TestClient(app) as c:
        qs = [("card " if i % 2 else "hello ") + str(i) for i in range(40)]
        with ThreadPoolExecutor(16) as ex: res = list(ex.map(lambda q: c.post("/classify", json={"text": q}).json()["intent"], qs))
        assert res == ["card_arrival" if "card" in q else "unknown" for q in qs]
