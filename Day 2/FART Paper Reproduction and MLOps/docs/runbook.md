# Operations Runbook — `fart-taste-predictor`

## 1. What It Is
FastAPI service predicting molecular taste (`bitter`, `sour`, `sweet`, `umami`, `undefined`) from SMILES strings using an ONNX-exported ChemBERTa model (`FART`), backed by DVC pipelines, MLflow Model Registry (`@champion`), Docker CI, and Evidently drift monitoring.

## 2. Endpoints & Health Check
- `GET /` — Interactive web demo with sample tastant buttons (Sucrose, Caffeine, Citric Acid, L-Glutamic Acid, Ethanol).
- `GET /health` — Returns `{"status": "ok", "model_run_id": "...", "tastes": 5, "labels": [...]}`.
- `POST /predict` — Accepts `{"smiles": "<SMILES>", "use_ensemble": false}`. Returns predicted taste, canonical SMILES, confidence, full 5-class probabilities, top-k ranking, latency, and `model_run_id`. Rejects invalid SMILES with HTTP `422`.
- `GET /docs` — Swagger / OpenAPI UI.

## 3. How to Deploy (`@champion` from MLflow Registry)
```bash
# Dry-run: inspect exact files staged from MLflow models:/fart-taste-predictor@champion
python -m deploy.push_to_render --dry-run

# Push staged ONNX serving bundle to `deploy` branch (triggers Render rebuild)
python -m deploy.push_to_render
```
Only models that passed `src/gate.py` carry the `@champion` alias in MLflow (`sqlite:///mlflow.db`).

## 4. How to Roll Back
1. Open MLflow UI (`mlflow ui --backend-store-uri sqlite:///mlflow.db`) → **Models** → `fart-taste-predictor` (or use `MlflowClient().set_registered_model_alias("fart-taste-predictor", "champion", "<previous_version>")`).
2. Re-run `python -m deploy.push_to_render`.
3. Verify `GET /health` returns the previous `model_run_id`.

## 5. How to Check for Data Drift
Every `/predict` call logs non-sensitive structural telemetry (`smiles_length`, `atom_count`, `mol_weight`, `taste`, `confidence`, `latency_ms`) to `logs/predictions.jsonl`.
```bash
# Generate report comparing live traffic against data/prepared/test.csv
python -m monitoring.drift_report --tail 200

# Exit non-zero if >= 50% of monitored columns drift (p < 0.05)
python -m monitoring.drift_report --tail 200 --fail-on-drift
```
Inspect `reports/drift.html`.

## 6. When to Retrain
- **Confidence drift** (confidence p < 0.05) or **molecular property drift** (`mol_weight` / `atom_count` p < 0.05): incoming molecules differ structurally from FartDB (e.g., peptides, macrocycles, or novel sweeteners). Curate labeled molecules, update `data/prepared` or switch to `fart_sanitized`, run `dvc repro`, verify `src/gate.py` passes, and redeploy.
- **Label/curation update:** When incorporating newly validated sensory data (e.g., addressing Matters Arising pKa sour exclusions), log a new MLflow experiment and compare macro-F1 before moving `@champion`.

## 7. Escalation / Ownership
- Pipeline & MLflow registry: ML Engineering / FDE team.
- Taste label curation & chemical validity questions: Cheminformatics / Sensory Science lead.
