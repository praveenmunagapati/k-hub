"""FART API: molecular taste prediction from SMILES using ONNX Runtime.

GET  /          interactive chemical demo UI with sample tastants
GET  /health    liveness + model version + label set
POST /predict   {"smiles": "...", "use_ensemble": false} -> taste, confidence, probabilities
Every prediction appends structural telemetry (no proprietary query structures) to logs/predictions.jsonl.
"""
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.features import canonicalize_smiles, molecule_stats
from src.predictor import Predictor

MODEL_DIR = os.getenv("MODEL_DIR", "models")
LOG_PATH = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
logging.basicConfig(level=logging.INFO, format='{"level":"%(levelname)s","msg":%(message)s}')
log = logging.getLogger("fart-api")

app = FastAPI(
    title="FART — Molecular Taste Predictor",
    version="1.0.0",
    description=(
        "Predicts human taste (bitter, sour, sweet, umami, undefined) from SMILES. "
        "Reproduces Zimmermann et al. (npj Science of Food, 2025) served via ONNX Runtime."
    ),
)
predictor = Predictor(MODEL_DIR)


class MoleculeRequest(BaseModel):
    smiles: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        examples=["Cn1cnc2c1c(=O)n(C)c(=O)n2C"],
    )
    use_ensemble: bool = Field(
        False,
        description="If true, generates up to 10 random SMILES variants and checks consensus agreement.",
    )


class TastePrediction(BaseModel):
    taste: str
    confidence: float
    canonical_smiles: str
    probabilities: dict[str, float]
    top_k: list[dict]
    consensus: bool
    vote_count: int
    ensemble_size: int
    latency_ms: float
    model_run_id: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_run_id": predictor.config["mlflow_run_id"],
        "tastes": len(predictor.labels),
        "labels": predictor.labels,
    }


@app.post("/predict", response_model=TastePrediction)
def predict(req: MoleculeRequest):
    canon = canonicalize_smiles(req.smiles)
    if canon is None:
        raise HTTPException(status_code=422, detail="Invalid SMILES string: could not parse molecule.")

    t0 = time.perf_counter()
    out = predictor.predict(canon, ensemble_n=10 if req.use_ensemble else 0)
    latency = round((time.perf_counter() - t0) * 1000, 2)

    stats = molecule_stats(canon)
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "smiles_length": stats["smiles_length"],
        "atom_count": stats["atom_count"],
        "mol_weight": stats["mol_weight"],
        "taste": out["taste"],
        "confidence": out["confidence"],
        "latency_ms": latency,
    }
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(record) + "\n")
    log.info(json.dumps(record))
    return {**out, "latency_ms": latency, "model_run_id": predictor.config["mlflow_run_id"]}


@app.get("/", response_class=HTMLResponse)
def home():
    return """<!doctype html><html><head><meta charset="utf-8"><title>FART Taste Predictor</title>
<style>body{font-family:system-ui;max-width:680px;margin:40px auto;padding:0 16px;line-height:1.5}
input{width:100%;padding:8px;margin:6px 0 12px;box-sizing:border-box;font-family:monospace}
button{padding:8px 14px;margin:4px 4px 10px 0;cursor:pointer}
.samples button{background:#f0f4f8;border:1px solid #cbd5e1;border-radius:4px;font-size:13px}
pre{background:#f4f4f4;padding:12px;white-space:pre-wrap;border-radius:6px}</style></head>
<body><h1>FART — Molecular Taste Predictor</h1>
<p>Chemical language model (ChemBERTa ONNX) predicting molecular taste from SMILES strings.</p>
<div class="samples"><strong>Try examples:</strong><br>
<button onclick="setSmi('OC[C@H]1O[C@H](O[C@]2(CO)O[C@H](CO)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@@H]1O')">
Sucrose (Sweet)</button>
<button onclick="setSmi('Cn1cnc2c1c(=O)n(C)c(=O)n2C')">Caffeine (Bitter)</button>
<button onclick="setSmi('OC(=O)CC(O)(CC(=O)O)C(=O)O')">Citric Acid (Sour)</button>
<button onclick="setSmi('N[C@@H](CCC(=O)O)C(=O)O')">L-Glutamic Acid (Umami)</button>
<button onclick="setSmi('COc1cc(C=O)ccc1O')">Vanillin (Undefined/Aroma)</button>
</div>
<label>SMILES<input id="s" value="Cn1cnc2c1c(=O)n(C)c(=O)n2C"></label>
<label><input type="checkbox" id="ens" style="width:auto">
Use 10x SMILES consensus voting (slower, higher confidence)</label><br><br>
<button onclick="go()">Predict taste</button><pre id="out"></pre>
<script>
function setSmi(v){document.getElementById('s').value=v;}
async function go(){
  const r=await fetch('predict',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({smiles:document.getElementById('s').value,use_ensemble:document.getElementById('ens').checked})});
  document.getElementById('out').textContent=JSON.stringify(await r.json(),null,2);
}
</script>
<p><a href="docs">API docs</a> · <a href="health">health</a></p></body></html>"""
