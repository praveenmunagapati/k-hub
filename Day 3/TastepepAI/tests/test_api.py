"""API, ONNX-vs-PyTorch/sklearn parity, and peptide workflow tests (requires trained models/)."""
import json

import joblib
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.main import app, predictor
from src.features import compute_model_feature_matrix, encode_vae_sequences
from src.model import LAVAE

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "case_study" in body["lavae_models"]
    assert "universal" in body["lavae_models"]
    assert set(body["tox_models"]) == {"rf", "lgb", "xgb", "knn", "lr"}
    assert body["curated_peptides"] >= 100


def test_predict_toxicity_and_logs(tmp_path, monkeypatch):
    log_file = tmp_path / "p.jsonl"
    monkeypatch.setattr("app.main.LOG_PATH", log_file)
    r = client.post("/predict", json={"sequence": "AKDEKEL"})
    assert r.status_code == 200
    body = r.json()
    assert body["sequence"] == "AKDEKEL"
    assert body["toxicity_status"] in {"Toxic", "Non-toxic"}
    assert 0.0 <= body["toxicity_probability"] <= 1.0
    assert set(body["model_probabilities"]) == {"rf", "lgb", "xgb", "knn", "lr"}
    assert "molecular_weight" in body["physicochemical"]
    assert log_file.exists()
    entry = json.loads(log_file.read_text(encoding="utf-8").strip())
    assert {"seq_length", "molecular_weight", "charge_at_ph7", "gravy", "toxicity_status"}.issubset(entry)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"sequence": ""},
        {"sequence": "AKDXKEL"},
        {"sequence": "A" * 26},
    ],
)
def test_predict_rejects_invalid_peptides(payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_design_peptides_case_study_and_custom_pattern():
    r = client.post(
        "/design",
        json={"pattern": "x10xx,xx01x,xx0x1", "n_samples": 150, "max_candidates": 8, "seed": 42},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["lavae_model"] == "case_study"
    assert body["taste_avoidance"] is True
    assert len(body["candidates"]) >= 1
    first = body["candidates"][0]
    assert 2 <= first["length"] <= 14
    assert first["toxicity_status"] in {"Toxic", "Non-toxic"}
    assert "gravy" in first["physicochemical"]

    # Arbitrary single-pattern mode routed to universal LA-VAE + dynamic latent bank
    r2 = client.post(
        "/design",
        json={"pattern": "xxxx1", "n_samples": 120, "max_candidates": 5, "seed": 42},
    )
    assert r2.status_code == 200
    assert r2.json()["lavae_model"] == "universal"
    assert len(r2.json()["candidates"]) >= 1


def test_design_rejects_bad_pattern():
    assert client.post("/design", json={"pattern": "invalid"}).status_code == 422


def test_peptides_search_tastepemap():
    r = client.get("/peptides", params={"taste": "umami", "limit": 10})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] >= 1
    assert all("umami" in row["tastes"] for row in body["results"])


def test_tox_onnx_matches_sklearn_reference():
    seqs = ["AKDEKEL", "VAEDLL", "KWKLFKKIGAVLKVL", "GEG", "ESPERPFL"]
    for name in predictor.tox_sessions:
        pipe = joblib.load(f"models/reference/tox/{name}.joblib")
        X_sel = compute_model_feature_matrix(seqs, name)[:, predictor.tox_indices[name]]
        expected = pipe.predict_proba(X_sel)[:, 1]
        actual = predictor._run_tox_model(name, seqs)
        assert np.allclose(actual, expected, atol=1e-4), f"ONNX parity mismatch for {name}"


def test_lavae_onnx_matches_pytorch_reference():
    seqs = ["AKDEKEL", "VAEDLL", "ESPERPFL"]
    x_oh = encode_vae_sequences(seqs)
    x_tensor = torch.tensor(x_oh, dtype=torch.float32)

    for key, bundle in predictor.lavae_bundles.items():
        pt_model = LAVAE(
            seq_len=int(bundle["meta"]["seq_len"]),
            vocab_size=int(bundle["meta"]["vocab_size"]),
            latent_dim=int(bundle["meta"]["latent_dim"]),
        )
        pt_model.load_state_dict(torch.load(f"models/torch/lavae_{key}.pt", map_location="cpu"))
        pt_model.eval()
        with torch.no_grad():
            zm_pt, zlv_pt = pt_model.encode(x_tensor)
            dec_pt = pt_model.decode(zm_pt)

        zm_ox, zlv_ox = bundle["encoder"].run(
            ["z_mean", "z_log_var"], {bundle["encoder"].get_inputs()[0].name: x_oh}
        )
        dec_ox = bundle["decoder"].run(["probs"], {bundle["decoder"].get_inputs()[0].name: zm_ox})[0]

        assert np.allclose(zm_ox, zm_pt.numpy(), atol=1e-4), f"Encoder z_mean mismatch for {key}"
        assert np.allclose(zlv_ox, zlv_pt.numpy(), atol=1e-4), f"Encoder z_log_var mismatch for {key}"
        assert np.allclose(dec_ox, dec_pt.numpy(), atol=1e-4), f"Decoder probs mismatch for {key}"
