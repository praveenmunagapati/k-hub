# TicketRouter — paper to production in one week

Reference implementation for the **FDE Paper-to-Production Workshop**.
It reimplements **fastText** ([Joulin et al., 2016, *Bag of Tricks for Efficient Text Classification*](https://arxiv.org/abs/1607.01759))
in PyTorch, adapts it to customer-support ticket routing, and ships it as a monitored API using only open-source tools.

```
paper ─► reproduce (AG News) ─► adapt (support tickets) ─► gate + registry ─► API ─► Docker ─► CI ─► deploy ─► drift monitoring
```

## Repo map

| Path | What it is | Day |
|---|---|---|
| `docs/paper_card.md` | Template: turn the paper into an implementation spec | 1 |
| `params.yaml` | Every tunable setting (data source, n-grams, h, lr, gate) | 1–3 |
| `dvc.yaml` | Pipeline: prepare → baseline → train → evaluate → gate | 1–3 |
| `src/prepare.py` | Download data, write `data/prepared/{train,test}.csv` | 1 |
| `src/features.py` | Tokeniser, vocabulary, hashed bigrams (paper §2.2) | 2 |
| `src/model.py` | fastText model: `EmbeddingBag(mean)` → `Linear` (paper §2, Fig. 1) | 2 |
| `src/baseline.py` | TF-IDF + logistic regression baseline | 2 |
| `src/train.py` | SGD + linear LR decay, MLflow logging, pyfunc model | 2 |
| `src/evaluate.py` | Accuracy, macro-F1, per-queue report, latency | 3 |
| `src/gate.py` | Release gate + MLflow registry (`@champion` alias) | 3 |
| `src/predictor.py` | NumPy-only inference (serving needs no PyTorch) | 4 |
| `app/main.py` | FastAPI: `/`, `/health`, `/predict`, `/docs` | 4 |
| `tests/` | Unit, API and behavioural tests | 4 |
| `Dockerfile` | Small serving image, no PyTorch (`$PORT`, default 7860) | 4 |
| `.github/workflows/ci.yml` | Lint → test → train on sample → gate → build → smoke test | 4 |
| `deploy/push_to_render.py` | Deploy `@champion` to Render (free) via a `deploy` branch | 5 |
| `deploy/push_to_space.py` | Optional: Hugging Face Docker Space (needs PRO since mid-2026) | 5 |
| `monitoring/` | Traffic simulator + Evidently drift report | 5 |
| `scripts/make_sample.py` | Builds the synthetic offline sample (CI / no-internet labs) | — |
| `scripts/colab_state.py` | Save/restore MLflow, DVC cache and models to Google Drive between Colab sessions | 1–5 |
| `notebooks/ticketrouter_session.ipynb` | Colab notebook for every session: start, work helpers, end | 1–5 |

## Working in Google Colab (workshop default)

Open `notebooks/ticketrouter_session.ipynb` in Colab (File → Open notebook → GitHub, or upload it) and use it for every session:

* **A. Start:** mount Drive → clone/pull the repo into `/content/ticketrouter` with a GitHub token from Colab Secrets → install → `python scripts/colab_state.py restore`.
* **B. Work:** write files with `%%writefile path`, run commands with `!dvc repro`, `!pytest -q`. Helper cells show MLflow runs as a table, open the MLflow UI, and start the API with a browser link.
* **C. End:** `python scripts/colab_state.py save` (MLflow runs, registry, DVC cache, models → Drive), then commit and push to GitHub.

Colab cannot run Docker: the image is built and smoke-tested by GitHub Actions (CI) and by Render on deploy.

## Quick start (laptop, CPU only)

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

git init && dvc init && git add -A && git commit -m "start"   # skip if cloned

# 1. Smoke run on the synthetic sample (about 1 minute)
dvc repro
dvc metrics show

# 2. Reproduce the paper: set data.source: ag_news in params.yaml
#    (target: 92.5% with h=10 + bigrams, 91.5% without bigrams; paper Table 1)
dvc repro

# 3. Customer domain: set data.source: tickets in params.yaml
dvc repro
dvc metrics diff                 # compare with the previous commit

# Look at every run
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://localhost:5000

# Serve
uvicorn app.main:app --reload --port 8000             # http://localhost:8000 and /docs
pytest -q

# Monitor
python -m monitoring.simulate_traffic --n 200
python -m monitoring.simulate_traffic --n 200 --drift
python -m monitoring.drift_report --tail 200          # writes reports/drift.html

# Deploy to Render (free): stage, inspect, push to the `deploy` branch
python -m deploy.push_to_render --dry-run && ls -R build/render
python -m deploy.push_to_render
# First time only: Render dashboard -> New -> Blueprint -> pick this repo, branch `deploy`
```

## Notes

* **Data sources.** `ag_news` = `fancyzhx/ag_news`; `tickets` = `Tobi-Bueck/customer-support-tickets` (CC BY-NC 4.0, non-commercial use);
  `sample` = 1,200 synthetic template tickets for CI and offline labs. Both models reach 100% on the sample: it checks that the pipeline works, not that the model is good.
* **Learning rate.** The paper updates after every example. We train in mini-batches and **sum** the loss over the batch, which keeps the paper's per-example step size, so its learning rates (0.05–0.5) still apply.
* **Hashing.** Bigrams are hashed with `zlib.crc32`, not Python's `hash()`, which changes between processes and would silently break a saved model.
* **Buckets.** The paper uses 10M buckets; we default to 200k to keep the model about 8 MB. Try both and compare the result in MLflow.
* **Serving without PyTorch.** Training saves `models/weights.npz`; the API averages embedding rows and applies the linear layer in NumPy. The server uses about 90 MB of RAM (with PyTorch: over 500 MB), so it fits Render's free 512 MB instance. `test_numpy_matches_pytorch` checks both give the same probabilities.
* **MLflow.** Runs and the model registry live in `mlflow.db` (SQLite). Set `MLFLOW_TRACKING_URI` to share one server across a team.
