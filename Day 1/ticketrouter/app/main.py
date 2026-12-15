"""TicketRouter API: serve the trained model.

GET  /          tiny web form for the demo
GET  /health    liveness + model version (used by uptime monitors and CI smoke tests)
POST /predict   {"subject": "...", "body": "..."} -> queue, confidence, top-3
Every prediction is appended to logs/predictions.jsonl for drift monitoring.
"""
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.predictor import Predictor

MODEL_DIR = os.getenv("MODEL_DIR", "models")
LOG_PATH = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
logging.basicConfig(level=logging.INFO, format='{"level":"%(levelname)s","msg":%(message)s}')
log = logging.getLogger("ticketrouter")

app = FastAPI(title="TicketRouter", version="1.0.0",
              description="Routes support tickets to a queue. fastText (Joulin et al., 2016) reimplemented in PyTorch.")
predictor = Predictor(MODEL_DIR)


class Ticket(BaseModel):
    subject: str = Field("", max_length=300, examples=["Charged twice this month"])
    body: str = Field(..., min_length=3, max_length=10_000,
                      examples=["My card was charged twice for the same subscription."])


class Prediction(BaseModel):
    queue: str
    confidence: float
    top_k: list[dict]
    latency_ms: float
    model_run_id: str


@app.get("/health")
def health():
    return {"status": "ok", "model_run_id": predictor.config["mlflow_run_id"],
            "queues": len(predictor.labels)}


@app.post("/predict", response_model=Prediction)
def predict(ticket: Ticket):
    t0 = time.perf_counter()
    text = f"{ticket.subject} {ticket.body}".strip()
    out = predictor.predict(text)
    latency = round((time.perf_counter() - t0) * 1000, 2)
    record = {"ts": datetime.now(timezone.utc).isoformat(), "text_length": len(text),
              "word_count": len(text.split()), "queue": out["queue"],
              "confidence": out["confidence"], "latency_ms": latency}
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(record) + "\n")
    log.info(json.dumps(record))
    return {**out, "latency_ms": latency, "model_run_id": predictor.config["mlflow_run_id"]}


@app.get("/", response_class=HTMLResponse)
def home():
    return """<!doctype html><html><head><meta charset="utf-8"><title>TicketRouter</title>
<style>body{font-family:system-ui;max-width:640px;margin:40px auto;padding:0 16px}
input,textarea{width:100%;padding:8px;margin:6px 0 14px;box-sizing:border-box}
button{padding:10px 18px}pre{background:#f4f4f4;padding:12px;white-space:pre-wrap}</style></head>
<body><h1>TicketRouter</h1><p>Paste a support ticket; the model picks the queue.</p>
<label>Subject<input id="s" value="Charged twice"></label>
<label>Body<textarea id="b" rows="6">My card was charged twice for the same subscription this month.</textarea></label>
<button onclick="go()">Route ticket</button><pre id="out"></pre>
<script>async function go(){const r=await fetch('predict',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({subject:document.getElementById('s').value,body:document.getElementById('b').value})});
document.getElementById('out').textContent=JSON.stringify(await r.json(),null,2);}</script>
<p><a href="docs">API docs</a> · <a href="health">health</a></p></body></html>"""
