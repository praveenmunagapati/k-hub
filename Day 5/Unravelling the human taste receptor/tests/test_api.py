"""API tests. Need a trained model in models/ (run `dvc repro` or the CI steps first)."""
import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.main import app, predictor
from src.model import FastText, collate

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_known_queue(tmp_path, monkeypatch):
    monkeypatch.setattr("app.main.LOG_PATH", tmp_path / "p.jsonl")
    r = client.post("/predict", json={"subject": "Refund", "body": "I was charged twice for my subscription"})
    assert r.status_code == 200
    body = r.json()
    assert body["queue"] in predictor.labels
    assert 0 <= body["confidence"] <= 1
    assert len(body["top_k"]) == 3
    assert (tmp_path / "p.jsonl").exists()  # prediction was logged for monitoring


@pytest.mark.parametrize("payload", [{}, {"body": ""}, {"body": "x" * 20_000}])
def test_predict_rejects_bad_input(payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_billing_ticket_routes_to_billing():
    # Behavioural test: an obvious billing ticket must go to billing.
    out = predictor.predict("my credit card was charged twice, please refund the payment")
    assert "Billing" in out["queue"]


def test_numpy_matches_pytorch():
    # The API serves with NumPy; training used PyTorch. Both must give the same probabilities.
    cfg = json.load(open("models/config.json"))
    model = FastText(cfg["num_embeddings"], cfg["dim"], len(cfg["labels"]))
    model.load_state_dict(torch.load("models/model.pt", map_location="cpu"))
    model.eval()
    texts = ["refund my double charge", "vpn keeps disconnecting", "pricing for 200 users", "zzz"]
    with torch.no_grad():
        ids = [predictor.feat.transform_one(t) for t in texts]
        expected = torch.softmax(model(*collate(ids)), dim=1).numpy()
    assert np.allclose(predictor.predict_proba(texts), expected, atol=1e-5)
