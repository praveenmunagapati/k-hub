"""API, ONNX-vs-PyTorch parity, and behavioural taste tests (requires trained models/ via `dvc repro`)."""
import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.main import app, predictor
from src.features import TASTE_LABELS

client = TestClient(app)

SUCROSE = "OC[C@H]1O[C@H](O[C@]2(CO)O[C@H](CO)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@@H]1O"
CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
CITRIC_ACID = "OC(=O)CC(O)(CC(=O)O)C(=O)O"
L_GLUTAMATE = "N[C@@H](CCC(=O)O)C(=O)O"
VANILLIN = "COc1cc(C=O)ccc1O"


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["tastes"] == len(TASTE_LABELS)
    assert body["labels"] == TASTE_LABELS


def test_predict_returns_known_taste_and_logs(tmp_path, monkeypatch):
    log_file = tmp_path / "p.jsonl"
    monkeypatch.setattr("app.main.LOG_PATH", log_file)
    r = client.post("/predict", json={"smiles": CAFFEINE, "use_ensemble": False})
    assert r.status_code == 200
    body = r.json()
    assert body["taste"] in TASTE_LABELS
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["top_k"]) == 5
    assert abs(sum(body["probabilities"].values()) - 1.0) < 0.02
    assert log_file.exists()
    entry = json.loads(log_file.read_text().strip())
    assert set(["smiles_length", "atom_count", "mol_weight", "taste", "confidence"]).issubset(entry)


def test_predict_with_ensemble():
    r = client.post("/predict", json={"smiles": CAFFEINE, "use_ensemble": True})
    assert r.status_code == 200
    body = r.json()
    assert body["ensemble_size"] >= 2
    assert 1 <= body["vote_count"] <= body["ensemble_size"]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"smiles": ""},
        {"smiles": "C" * 1500},
        {"smiles": "not_a_valid_smiles_123"},
    ],
)
def test_predict_rejects_bad_or_invalid_smiles(payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_classic_tastants_behavioural():
    assert predictor.predict(SUCROSE)["taste"] == "sweet"
    assert predictor.predict(CAFFEINE)["taste"] == "bitter"
    assert predictor.predict(CITRIC_ACID)["taste"] == "sour"
    assert predictor.predict(L_GLUTAMATE)["taste"] == "umami"


def test_onnx_matches_pytorch():
    """Serving uses ONNX Runtime + tokenizers; training saved PyTorch HF weights. Both must match."""
    cfg = json.load(open("models/serving/config.json"))
    hf_model = AutoModelForSequenceClassification.from_pretrained("models/hf_model")
    hf_tok = AutoTokenizer.from_pretrained("models/serving/tokenizer")
    hf_model.eval()

    smiles = [SUCROSE, CAFFEINE, CITRIC_ACID, L_GLUTAMATE, VANILLIN]
    inputs = hf_tok(
        smiles,
        padding=True,
        truncation=True,
        max_length=int(cfg["max_length"]),
        return_tensors="pt",
    )
    with torch.no_grad():
        expected = torch.softmax(hf_model(**inputs).logits, dim=1).numpy()

    actual = predictor.predict_proba(smiles, canonicalize=False)
    assert np.allclose(actual, expected, atol=1e-4)
