# Operations Runbook — `tastepepai-platform`

## 1. Service Overview
FastAPI + ONNX Runtime web service implementing TastePepAI (LA-VAE peptide design, SpepToxPred toxicity screening, BioPython physicochemical analysis, and TastePepMap lookup).

## 2. Endpoints
- `GET /` — Interactive 3-tab web interface (Designer, SpepToxPred, TastePepMap).
- `GET /health` — Returns status, `model_run_id`, loaded `lavae_models`, `tox_models`, and curated peptide count.
- `POST /design` — Accepts `{"pattern": "x10xx,xx01x,xx0x1", "n_samples": 500, "max_candidates": 15, "only_non_toxic": false}`.
- `POST /predict` — Accepts `{"sequence": "AKDEKEL"}`. Returns toxicity probability, status, per-model breakdown, and physicochemical properties. Logs non-sensitive telemetry to `logs/predictions.jsonl`.
- `GET /peptides` — Queries the 1,131 curated TastePepMap peptides (`?sequence=...&taste=...&limit=30`).
- `GET /docs` — Swagger / OpenAPI UI.

## 3. Deploy to Render (`@champion` from MLflow)
```bash
# 1. Stage ONNX serving bundle into build/render/ (dry run)
python -m deploy.push_to_render --dry-run

# 2. Push build/render/ to the `deploy` branch of your GitHub repository
python -m deploy.push_to_render --remote https://github.com/<user>/<repo>.git
```
On Render, create a **Web Service** connected to that GitHub repository on branch `deploy` (`runtime: docker`, `plan: free`, `healthCheckPath: /health`, or import `render.yaml`).

## 4. Rollback
1. Inspect versions in MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`) -> Models -> `tastepepai-platform`.
2. Reassign `@champion` alias to the previous version (`MlflowClient().set_registered_model_alias("tastepepai-platform", "champion", "<version>")`).
3. Re-run `python -m deploy.push_to_render --remote <url>`.

## 5. Drift Monitoring
```bash
python -m monitoring.simulate_traffic --n 150
python -m monitoring.simulate_traffic --n 150 --drift
python -m monitoring.drift_report --tail 150 --fail-on-drift
```
Inspect `reports/drift.html`.
