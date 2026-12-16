# Project Brief — TastePepAI MLOps

## 1. Problem Statement
Food scientists and peptide engineers need to rapidly design short, safe, multi-taste peptides (sweet, salty, umami) while suppressing bitter off-notes and screening out toxic sequences before synthesis and electronic-tongue validation.

## 2. Production Requirements
- **Strict sequence validation:** Reject non-standard amino acid characters or oversized sequences (`> 25 AA` for toxicity, `> 14 AA` for LA-VAE) with HTTP `422`.
- **Unified end-to-end inference:** Combine LA-VAE *de novo* generation, bilateral latent contrastive screening, Needleman-Wunsch homology clustering, SpepToxPred toxicity filtering, physicochemical profiling, and TastePepMap search behind one FastAPI service.
- **Slim Render deployment (512 MB RAM):** Export both PyTorch LA-VAE and SpepToxPred models to **ONNX Runtime** (`requirements-serve.txt`), eliminating PyTorch, TensorFlow, and scikit-learn from production serving.
- **Honest baselines & gating:** Compare the 5-model SpepToxPred ensemble against its individual base classifiers (`RF`, `LGBM`, `XGB`, `KNN`, `LR`) and verify LA-VAE generation validity, novelty (`< 50%` NW identity), contrastive margin, and non-toxic pass rate before `@champion` registration.
- **Drift telemetry:** Track live sequence length, molecular weight, charge at pH 7, GRAVY, and predicted toxicity probability in `logs/predictions.jsonl` for Evidently drift checks.
