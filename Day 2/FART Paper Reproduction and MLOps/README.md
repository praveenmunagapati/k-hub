# FART MLOps — Chemical Language Model for Molecular Taste Prediction

End-to-end **Paper-to-Production** reproduction and MLOps pipeline for **FART (Flavor Analysis and Recognition Transformer)** ([Zimmermann et al., *npj Science of Food* 2025, 9:122](https://doi.org/10.1038/s41538-025-00474-z)), including the 2026 *Matters Arising* sanitized benchmark ([Burns et al., *npj Science of Food* 2026, 10:395](https://github.com/jacksonburns/zimmermann_et_al_matters_arising)) and FART's alternate standardization robustness test.

```
paper (FART) ─► reproduce (FartDB + 10x SMILES aug) ─► adapt (Matters Arising sanitized) ─► gate + MLflow registry ─► ONNX FastAPI ─► Docker ─► CI ─► deploy ─► drift monitoring
```

## Repo Map

| Path | What it is |
|---|---|
| `docs/paper_card.md` | Implementation spec, Table 1 numbers, and paper-vs-notebook discrepancies |
| `docs/brief.md` | Problem statement, class-imbalance findings, and evaluation requirements |
| `docs/model_card.md` | Data sources, metrics, known limitations (`umami` support, pKa sour heuristic) |
| `docs/runbook.md` | Production operations: deploy, rollback via `@champion`, drift checks |
| `params.yaml` | All pipeline parameters (`data.source`, SMILES augmentation, ChemBERTa hyperparams, gate) |
| `dvc.yaml` | 5-stage DVC pipeline: `prepare` → `baseline` → `train` → `evaluate` → `gate` |
| `src/prepare.py` | Downloads & prepares `fart`, `fart_sanitized`, `fart_alt`, or `sample` into `data/prepared/{train,val,test}.csv` |
| `src/features.py` | RDKit SMILES canonicalization, 10x random SMILES enumeration, Morgan fingerprints (1024-bit, r=2) |
| `src/model.py` | ChemBERTa (`RobertaForSequenceClassification`), optional `WeightedTrainer`, ONNX export |
| `src/baseline.py` | XGBoost + 1024-bit Morgan fingerprint baseline (Table 1) |
| `src/train.py` | Fine-tunes ChemBERTa, logs per-epoch metrics to MLflow, exports ONNX + HF + pyfunc |
| `src/evaluate.py` | Accuracy, Macro-F1, Macro-AUROC, per-taste report (`metrics/per_taste.txt`), optional 10-vote confidence mode |
| `src/gate.py` | Automated release gate (accuracy, macro-F1, baseline gap) + MLflow `@champion` registration |
| `src/predictor.py` | PyTorch-free serving inference using **ONNX Runtime + `tokenizers` + RDKit** |
| `app/main.py` | FastAPI service: `/`, `/health`, `/predict`, `/docs` with RDKit SMILES validation & structural telemetry logging |
| `tests/` | Unit, API, ONNX-vs-PyTorch parity, and chemical taste behavioural tests |
| `Dockerfile` | PyTorch-free slim serving image (`$PORT`, default 7860) |
| `.github/workflows/ci.yml` | Lint → unit tests → fast sample `dvc repro` → API tests → Docker build → container smoke test |
| `deploy/` | Stage `@champion` from MLflow and push to Render (`deploy` branch) or HF Spaces |
| `monitoring/` | Traffic simulator (`--drift` sends large out-of-distribution molecules) + Evidently drift report |
| `scripts/make_sample.py` | Generates `data/sample_molecules.csv` (250 valid molecules across 5 taste classes for offline/CI runs) |
| `scripts/colab_state.py` | Saves/restores `mlflow.db`, `mlruns`, `.dvc/cache`, `models`, `data/`, `metrics` to Google Drive |
| `notebooks/fart_colab_reproduction.ipynb` | Complete Google Colab reproduction & MLOps workbook (T4 GPU reproduction + Matters Arising + serving) |
| `notebooks/ticketrouter_session.ipynb` | Workshop session notebook (updated for FART Colab A→B→C workflow) |

## Reproducing the Paper in Google Colab (Recommended)

Open **`notebooks/fart_colab_reproduction.ipynb`** in Google Colab (`Runtime -> Change runtime type -> T4 GPU`) or **`notebooks/ticketrouter_session.ipynb`**:

1. **Mount Drive & Clone/Pull Repo:** Set `GITHUB_TOKEN` in Colab Secrets, run Section A to clone/pull into `/content/ticketrouter` and restore state via `python scripts/colab_state.py restore`.
2. **Smoke Check (`sample`):** Run `!dvc repro` on `data.source: sample` (~30s) to verify the full 5-stage pipeline.
3. **Reproduce FART Canonical (`fart`):** Set `data.source: fart`, `features.augmentation: false`, `train.epochs: 20`, `train.lr: 1e-5`, then `!dvc repro`.
4. **Reproduce FART Augmented + Confidence (`fart`):** Set `features.augmentation: true`, `features.augment_eval: true`, `train.epochs: 2`, `eval.confidence_voting: true`, then `!dvc repro`.
5. **Matters Arising Comparison (`fart_sanitized`):** Set `data.source: fart_sanitized` and compare XGBoost vs FART in MLflow.
6. **Save State & Push:** Run `python scripts/colab_state.py save` and push code changes to GitHub.

## Quick Start (Local CPU / CI Mode)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 1. Smoke run on synthetic sample (data.source: sample)
dvc repro
dvc metrics show

# 2. Inspect runs in MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://localhost:5000

# 3. Serve the ONNX API locally
uvicorn app.main:app --reload --port 8000             # http://localhost:8000 and /docs
pytest -q

# 4. Run drift monitoring
python -m monitoring.simulate_traffic --n 150
python -m monitoring.simulate_traffic --n 150 --drift
python -m monitoring.drift_report --tail 150          # writes reports/drift.html
```

## Notes
- **PyTorch-free serving:** `src/train.py` exports the fine-tuned ChemBERTa model to `models/model.onnx` alongside `models/tokenizer/tokenizer.json`. Both `src/evaluate.py` and `app/main.py` run via `src/predictor.py` (`onnxruntime` + `tokenizers` + `rdkit`), eliminating PyTorch and `transformers` from `requirements-serve.txt` and `Dockerfile`. `tests/test_api.py::test_onnx_matches_pytorch` verifies ONNX and PyTorch probabilities match.
- **Data sources (`params.yaml -> data.source`):**
  - `sample`: 250 RDKit-validated molecules (`data/sample_molecules.csv`) for CI and offline checks.
  - `fart`: Official FartDB splits from `fart-lab/fart` (10,517 train / 2,254 val / 2,254 test).
  - `fart_sanitized`: Cleaned dataset from the 2026 *Matters Arising* (`JacksonBurns/zimmermann_et_al_matters_arising`, 12,486 molecules).
  - `fart_alt`: FART authors' alternate standardization dataset (14,810 molecules / 2,237 cleaned test).
