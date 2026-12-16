# TastePepAI MLOps — Paper-to-Production Peptide Design & Safety Platform

End-to-end **Paper-to-Production** reproduction and MLOps pipeline for **TastePepAI** ([Yue et al., *PLOS Computational Biology* 2025, 21(10):e1013602](https://doi.org/10.1371/journal.pcbi.1013602); upstream code: [leleshidawang/TastePepAI](https://github.com/leleshidawang/TastePepAI)).

```
paper (TastePepAI) ─► LA-VAE + SpepToxPred (DVC) ─► gate + MLflow @champion ─► ONNX FastAPI ─► Render Docker ─► Evidently drift
```

## Repo Map

| Path | What it is |
|---|---|
| `paper/journal.pcbi.1013602.pdf` | Reference TastePepAI paper |
| `docs/paper_card.md` | Mathematical spec, architecture, and paper-vs-code notes |
| `docs/brief.md` | Problem statement and production engineering requirements |
| `docs/model_card.md` | Data splits, components, and known limitations |
| `docs/runbook.md` | Render deployment, rollback via `@champion`, and drift checks |
| `params.yaml` | Tunable pipeline config (`data.source`, `train` hyperparams, `eval`, `gate`) |
| `dvc.yaml` | 5-stage DVC pipeline: `prepare` → `baseline` → `train` → `evaluate` → `gate` |
| `src/prepare.py` | Prepares `Input_taste_peptides.fasta` (1,131) & `pos_train`/`neg_train.fasta` (5,076) |
| `src/features.py` | Peptide validation, 5-digit taste matching, `(14, 21)` encoding, 20 SpepToxPred descriptors, NW clustering, physicochemical properties |
| `src/model.py` | PyTorch `LAVAE` (3-phase loss supervision) + SpepToxPred estimators + ONNX export |
| `src/baseline.py` | Single-model SpepToxPred baselines (`RF`, `LGBM`, `XGB`, `KNN`, `LR`) |
| `src/train.py` | Trains SpepToxPred ensemble + LA-VAE (`universal` & `case_study`), exports ONNX, logs MLflow |
| `src/evaluate.py` | Evaluates ONNX SpepToxPred (MCC, Acc, F1, AUROC) & LA-VAE (validity, novelty, toxicity pass rate) |
| `src/gate.py` | Automated release gate + MLflow `@champion` registration |
| `src/predictor.py` | PyTorch/sklearn-free serving engine using **ONNX Runtime + BioPython + NumPy** |
| `app/main.py` | FastAPI web UI & API (`/`, `/health`, `/design`, `/predict`, `/peptides`, `/docs`) |
| `deploy/` | Stages `@champion` into `build/render/` (`Dockerfile` + `render.yaml`) and pushes `deploy` branch |
| `monitoring/` | Traffic simulator (`--drift` sends membrane-active motifs) + Evidently drift report |
| `notebooks/tastepepai_colab_reproduction.ipynb` | Google Colab GPU reproduction & MLOps notebook |
| `tests/` | Unit, ONNX parity, API, and workflow tests |

## Quick Start

```bash
# 1. Activate environment and install dependencies
pip install -r requirements.txt

# 2. Run the full 5-stage DVC pipeline (prepare -> baseline -> train -> evaluate -> gate)
dvc repro
dvc metrics show

# 3. Verify tests & linter
ruff check src app monitoring tests deploy scripts
pytest -q

# 4. Run the ONNX FastAPI service locally
uvicorn app.main:app --reload --port 8000     # http://localhost:8000 and /docs

# 5. Stage Render deployment bundle (build/render/)
python -m deploy.push_to_render --dry-run
# Push to GitHub `deploy` branch once your remote is configured:
# python -m deploy.push_to_render --remote https://github.com/<user>/<repo>.git

# 6. Run Evidently drift monitoring
python -m monitoring.simulate_traffic --n 150
python -m monitoring.simulate_traffic --n 150 --drift
python -m monitoring.drift_report --tail 150
```
