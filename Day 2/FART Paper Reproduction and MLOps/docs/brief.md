# Project Brief — Molecular Taste Prediction (FART MLOps)

## 1. Who uses this system, and what goes wrong today?
Formulation scientists, flavor chemists, and nutraceutical researchers evaluate thousands of candidate small molecules for taste profiles (**sweet, bitter, sour, umami, or undefined**) during early-stage screening. Human sensory panels and receptor assays are slow, costly, and cannot scale to virtual compound libraries. Existing computational predictors mostly build narrow **binary** models (e.g., sweet vs. non-sweet) that cannot distinguish bitter off-notes from sweet or umami activity simultaneously.

## 2. What does "good" mean?
- **Primary scientific metrics:** Multi-class **Accuracy**, **Macro-F1** (essential because `sweet` is >60% of FartDB while `umami` is <0.5% — accuracy alone hides failure on `umami` and `sour`), and **Macro One-vs-Rest AUROC**.
- **Honest baseline comparison:** Must be compared side-by-side against an **XGBoost + 1024-bit Morgan Fingerprint** baseline (which is fast, interpretable via substructures, and competitive on sanitized datasets).
- **Production constraints:**
  - Validate SMILES chemically via RDKit before inference (reject malformed strings with HTTP 422).
  - Serve via **ONNX Runtime** (no PyTorch/Transformers in the serving container) with low latency and low memory footprint.
  - Provide optional 10x SMILES-enumeration **consensus confidence** (`use_ensemble: true`) for high-stakes candidate triage.
  - Track molecular descriptor drift (SMILES length, atom count, molecular weight, confidence, predicted taste) on live traffic.

## 3. Data exploration risks & key findings
- **Severe class imbalance:** In official `fart_train.csv` (10,517 rows): `sweet` = 6,612 (62.9%), `undefined` = 1,479 (14.1%), `bitter` = 1,241 (11.8%), `sour` = 1,132 (10.8%), `umami` = 53 (0.5%). In `fart_val` and `fart_test` (2,254 each), `umami` has only 3 and 6 molecules respectively!
- **Multi-label entries in training split:** 871 rows in `fart_train.csv` share a `Canonicalized SMILES` with multiple taste labels (`is_multiclass == 1`, e.g., bittersweet compounds), whereas `val` and `test` only contain single-label rows (`is_multiclass == 0`).
- **Matters Arising (2026) data-cleaning sensitivity:** `zimmermann_et_al_flavors_sanitized.csv` (12,486 rows) removes pKa-inferred sour compounds (`sour` drops from ~1,607 total to 31!) and merges InChI tautomer/salt/stereo variants, making `umami` (43) and `sour` (31) extreme minority classes.
