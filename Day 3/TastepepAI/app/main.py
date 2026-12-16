"""TastePepAI FastAPI service (ONNX Runtime + BioPython, no PyTorch/TensorFlow/sklearn).

Endpoints:
  GET  /          Interactive web UI (TastePepAI De Novo Design + SpepToxPred + TastePepMap)
  GET  /health    Liveness, MLflow run ID, loaded LA-VAE & SpepToxPred models
  POST /design    De novo taste peptide generation via LA-VAE + contrastive filtering + SpepToxPred
  POST /predict   Short-peptide toxicity prediction (`<= 25 AA`) + physicochemical properties
  GET  /peptides  Search the curated 1,131-peptide TastePepMap database
"""
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.features import TOX_MAX_LEN, parse_taste_patterns, peptide_stats, validate_peptide
from src.predictor import Predictor

MODEL_DIR = os.getenv("MODEL_DIR", "models")
LOG_PATH = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
logging.basicConfig(level=logging.INFO, format='{"level":"%(levelname)s","msg":%(message)s}')
log = logging.getLogger("tastepepai-api")

app = FastAPI(
    title="TastePepAI — Taste Peptide Design & Safety Platform",
    version="1.0.0",
    description=(
        "De novo taste peptide generation (LA-VAE), short-peptide toxicity screening (SpepToxPred), "
        "physicochemical profiling, and TastePepMap lookup based on Yue et al. (PLOS Comput Biol 2025)."
    ),
)
predictor = Predictor(MODEL_DIR)


class DesignRequest(BaseModel):
    pattern: str = Field(
        "x10xx,xx01x,xx0x1",
        min_length=5,
        max_length=120,
        description="Comma-separated 5-char codes (`0`/`1`/`x`) for Sour, Sweet, Bitter, Salty, Umami.",
        examples=["x10xx,xx01x,xx0x1", "xxxx1", "x1011"],
    )
    n_samples: int = Field(500, ge=50, le=5000, description="Number of latent vectors to sample.")
    max_candidates: int = Field(15, ge=1, le=50, description="Max clustered candidates to return.")
    only_non_toxic: bool = Field(False, description="If true, filter out peptides predicted Toxic.")
    seed: int | None = Field(42, description="Optional RNG seed for reproducible generation.")


class PeptideRequest(BaseModel):
    sequence: str = Field(
        ...,
        min_length=1,
        max_length=100,
        examples=["AKDEKEL", "KWKLFKKIGAVLKVL"],
    )


class ToxicityResponse(BaseModel):
    sequence: str
    length: int
    toxicity_probability: float
    non_toxic_probability: float
    toxicity_status: str
    is_toxic: bool
    model_probabilities: dict[str, float]
    physicochemical: dict[str, float | int]
    latency_ms: float
    model_run_id: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_name": predictor.config.get("model_name", "tastepepai-platform"),
        "model_run_id": predictor.config["mlflow_run_id"],
        "lavae_models": list(predictor.lavae_bundles.keys()),
        "tox_models": list(predictor.tox_sessions.keys()),
        "curated_peptides": len(predictor.taste_peptides),
    }


@app.post("/design")
def design(req: DesignRequest):
    try:
        parse_taste_patterns(req.pattern)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    t0 = time.perf_counter()
    try:
        out = predictor.design_peptides(
            pattern=req.pattern,
            n_samples=req.n_samples,
            max_candidates=req.max_candidates,
            only_non_toxic=req.only_non_toxic,
            seed=req.seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    latency = round((time.perf_counter() - t0) * 1000, 2)
    return {
        **out,
        "latency_ms": latency,
        "model_run_id": predictor.config["mlflow_run_id"],
    }


@app.post("/predict", response_model=ToxicityResponse)
def predict(req: PeptideRequest):
    clean = validate_peptide(req.sequence, max_len=TOX_MAX_LEN, min_len=1)
    if clean is None:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid peptide sequence: must be 1-{TOX_MAX_LEN} standard amino acids (ACDEFGHIKLMNPQRSTVWY).",
        )

    t0 = time.perf_counter()
    out = predictor.predict_toxicity(clean, include_physchem=True)
    latency = round((time.perf_counter() - t0) * 1000, 2)

    stats = peptide_stats(clean)
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "seq_length": stats["seq_length"],
        "molecular_weight": stats["molecular_weight"],
        "charge_at_ph7": stats["charge_at_ph7"],
        "gravy": stats["gravy"],
        "toxicity_probability": out["toxicity_probability"],
        "toxicity_status": out["toxicity_status"],
        "latency_ms": latency,
    }
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    log.info(json.dumps(record))
    return {**out, "latency_ms": latency, "model_run_id": predictor.config["mlflow_run_id"]}


@app.get("/peptides")
def peptides(
    sequence: str = Query("", description="Substring sequence filter (e.g. DE, EGS)"),
    taste: str = Query("", description="Comma-separated taste filters (sour,sweet,bitter,salty,umami)"),
    limit: int = Query(30, ge=1, le=200),
):
    rows = predictor.search_peptides(sequence=sequence, taste=taste, limit=limit)
    return {"count": len(rows), "total_curated": len(predictor.taste_peptides), "results": rows}


@app.get("/", response_class=HTMLResponse)
def home():
    html = """<!doctype html><html><head><meta charset="utf-8">
<title>TastePepAI — Taste Peptide Design & Safety Platform</title>
<style>
body{font-family:system-ui,-apple-system,sans-serif;max-width:960px;margin:32px auto;
padding:0 16px;line-height:1.5;color:#1e293b}
h1{margin-bottom:4px} .sub{color:#475569;margin-top:0}
.tabs{display:flex;gap:8px;margin:20px 0 16px;border-bottom:1px solid #cbd5e1;padding-bottom:8px}
.tab{padding:8px 14px;border:1px solid #cbd5e1;background:#f8fafc;border-radius:6px;cursor:pointer;font-weight:600}
.tab.active{background:#0f172a;color:#fff;border-color:#0f172a}
.panel{display:none} .panel.active{display:block}
.card{background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:16px;margin-bottom:16px}
input,select{padding:8px;border:1px solid #cbd5e1;border-radius:4px;font-family:monospace}
button.primary{background:#2563eb;color:#fff;border:none;padding:9px 16px;
border-radius:6px;cursor:pointer;font-weight:600}
button.preset{background:#e2e8f0;border:none;padding:5px 10px;
border-radius:4px;cursor:pointer;margin:2px;font-size:12px}
table{width:100%;border-collapse:collapse;font-size:13px;margin-top:10px}
th,td{border:1px solid #e2e8f0;padding:6px 8px;text-align:left} th{background:#f1f5f9}
.badge-ok{background:#dcfce7;color:#166534;padding:2px 7px;border-radius:10px;font-weight:600}
.badge-tox{background:#fee2e2;color:#991b1b;padding:2px 7px;border-radius:10px;font-weight:600}
pre{background:#0f172a;color:#e2e8f0;padding:12px;border-radius:6px;overflow-x:auto;font-size:12px}
</style></head>
<body>
<h1>TastePepAI Platform</h1>
<p class="sub">De novo taste peptide design (LA-VAE), toxicity screening (SpepToxPred),
physicochemical profiling &amp; TastePepMap (PLOS Comput Biol 2025).</p>

<div class="tabs">
  <button class="tab active" onclick="showTab('design',this)">1. TastePepAI Designer</button>
  <button class="tab" onclick="showTab('tox',this)">2. SpepToxPred Toxicity</button>
  <button class="tab" onclick="showTab('map',this)">3. TastePepMap Search</button>
</div>

<div id="design" class="panel active">
  <div class="card">
    <strong>5-Digit Taste Code (Sour &middot; Sweet &middot; Bitter &middot; Salty &middot; Umami):</strong>
    <code>1</code>=Desired, <code>0</code>=Avoid, <code>x</code>=Any<br><br>
    <button class="preset" onclick="setPattern('x10xx,xx01x,xx0x1')">
      Paper Case Study: Sweet/Salty/Umami, No Bitter (x10xx,xx01x,xx0x1)</button>
    <button class="preset" onclick="setPattern('xxxx1')">Umami (xxxx1)</button>
    <button class="preset" onclick="setPattern('x10xx')">Sweet, Avoid Bitter (x10xx)</button>
    <button class="preset" onclick="setPattern('1xxx1')">Sour + Umami (1xxx1)</button><br><br>
    <label>Pattern(s): <input id="pat" value="x10xx,xx01x,xx0x1" style="width:240px"></label>
    <label style="margin-left:10px">Samples:
      <input id="nsamp" type="number" value="400" min="50" max="3000" style="width:80px"></label>
    <label style="margin-left:10px"><input id="nontox" type="checkbox" checked> Non-toxic only</label>
    <button class="primary" style="margin-left:12px" onclick="runDesign()">Generate Peptides</button>
  </div>
  <div id="designOut"></div>
</div>

<div id="tox" class="panel">
  <div class="card">
    <strong>Short Peptide Toxicity Predictor (&le; 25 AA):</strong><br><br>
    <button class="preset" onclick="setSeq('AKDEKEL')">TaPep1 (AKDEKEL)</button>
    <button class="preset" onclick="setSeq('VAEDLL')">TaPep8 (VAEDLL)</button>
    <button class="preset" onclick="setSeq('KWKLFKKIGAVLKVL')">Positive Toxic Ref (KWKLFKKIGAVLKVL)</button><br><br>
    <label>Sequence: <input id="seq" value="AKDEKEL" style="width:260px"></label>
    <button class="primary" style="margin-left:10px" onclick="runTox()">Predict Toxicity</button>
  </div>
  <pre id="toxOut">Click Predict Toxicity to evaluate a peptide.</pre>
</div>

<div id="map" class="panel">
  <div class="card">
    <label>Sequence motif: <input id="mapSeq" placeholder="e.g. DE or EGS" style="width:160px"></label>
    <label style="margin-left:10px">Taste:
      <input id="mapTaste" placeholder="e.g. umami or sweet,umami" style="width:200px"></label>
    <button class="primary" style="margin-left:10px" onclick="runMap()">Search TastePepMap</button>
  </div>
  <div id="mapOut"></div>
</div>

<p><a href="docs">Swagger API Docs</a> &middot; <a href="health">Health JSON</a></p>

<script>
function showTab(id, btn){
  document.querySelectorAll('.panel').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t=>t.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}
function setPattern(v){document.getElementById('pat').value=v;}
function setSeq(v){document.getElementById('seq').value=v;}

async function runDesign(){
  const el=document.getElementById('designOut');
  el.innerHTML='<p>Sampling LA-VAE &amp; screening with SpepToxPred...</p>';
  const r=await fetch('design',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({
      pattern:document.getElementById('pat').value,
      n_samples:parseInt(document.getElementById('nsamp').value),
      only_non_toxic:document.getElementById('nontox').checked,
      max_candidates:15
    })});
  const d=await r.json();
  if(!r.ok){el.innerHTML='<pre>'+JSON.stringify(d,null,2)+'</pre>';return;}
  let html='<p><strong>Model:</strong> '+d.lavae_model+
    ' | <strong>Valid:</strong> '+d.n_valid+'/'+d.n_sampled+
    ' | <strong>Clusters:</strong> '+d.n_clusters+
    ' | <strong>Latency:</strong> '+d.latency_ms+' ms</p>';
  html+='<table><tr><th>Sequence</th><th>Len</th><th>VAE Conf</th>'+
    '<th>Pos Dist</th><th>Neg Dist</th><th>Toxicity</th>'+
    '<th>MW</th><th>pI</th><th>GRAVY</th></tr>';
  for(const c of d.candidates){
    const badge=c.toxicity_status==='Non-toxic'?'badge-ok':'badge-tox';
    const novel=c.is_novel?' <small>(novel)</small>':'';
    const neg=c.avg_dist_to_negative??'-';
    html+='<tr><td><b>'+c.sequence+'</b>'+novel+'</td><td>'+c.length+'</td>'+
      '<td>'+c.vae_confidence+'</td><td>'+c.avg_dist_to_positive+'</td>'+
      '<td>'+neg+'</td><td><span class="'+badge+'">'+c.toxicity_status+
      ' ('+c.toxicity_probability+')</span></td>'+
      '<td>'+c.physicochemical.molecular_weight+'</td>'+
      '<td>'+c.physicochemical.isoelectric_point+'</td>'+
      '<td>'+c.physicochemical.gravy+'</td></tr>';
  }
  el.innerHTML=html+'</table>';
}

async function runTox(){
  const r=await fetch('predict',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({sequence:document.getElementById('seq').value})});
  document.getElementById('toxOut').textContent=JSON.stringify(await r.json(),null,2);
}

async function runMap(){
  const q=new URLSearchParams({
    sequence:document.getElementById('mapSeq').value,
    taste:document.getElementById('mapTaste').value,
    limit:30
  });
  const r=await fetch('peptides?'+q.toString());
  const d=await r.json();
  let html='<p>Found '+d.count+' (of '+d.total_curated+' curated peptides)</p>'+
    '<table><tr><th>Sequence</th><th>Code</th><th>Tastes</th><th>Len</th></tr>';
  for(const row of d.results){
    html+='<tr><td><b>'+row.sequence+'</b></td><td><code>'+row.taste_code+'</code></td>'+
      '<td>'+row.tastes.join(', ')+'</td><td>'+row.length+'</td></tr>';
  }
  document.getElementById('mapOut').innerHTML=html+'</table>';
}
</script></body></html>"""
    return html
