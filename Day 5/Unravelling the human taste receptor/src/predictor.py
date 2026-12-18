"""Load the saved model once and predict, using NumPy only.

Training needs PyTorch; serving does not. At prediction time fastText is just
"average some embedding rows, multiply by one matrix, softmax", so the API runs on
NumPy. That keeps the Docker image small and the server under ~100 MB of RAM,
which matters on free hosting (Render's free instance has 512 MB).
tests/test_api.py::test_numpy_matches_pytorch checks both give the same answer.
"""
import json
from pathlib import Path

import numpy as np

from src.features import Featurizer


class Predictor:
    def __init__(self, model_dir="models"):
        d = Path(model_dir)
        self.config = json.load(open(d / "config.json"))
        self.labels = self.config["labels"]
        self.feat = Featurizer.load(d / "featurizer.json")
        w = np.load(d / "weights.npz")
        self.emb, self.fc_w, self.fc_b = w["embedding"], w["fc_weight"], w["fc_bias"]

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        hidden = np.stack([self.emb[self.feat.transform_one(t)].mean(axis=0) for t in texts])
        logits = hidden @ self.fc_w.T + self.fc_b
        logits -= logits.max(axis=1, keepdims=True)          # numerically stable softmax
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, text: str, k: int = 3) -> dict:
        probs = self.predict_proba([text])[0]
        top = np.argsort(-probs)[: min(k, len(self.labels))]
        ranked = [{"queue": self.labels[i], "score": round(float(probs[i]), 4)} for i in top]
        return {"queue": ranked[0]["queue"], "confidence": ranked[0]["score"], "top_k": ranked}
