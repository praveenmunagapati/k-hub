# Model Card — `fart-taste-predictor`

## 1. Intended Use
Multi-class prediction of molecular taste (`bitter`, `sour`, `sweet`, `umami`, `undefined`) from SMILES strings for research prioritization and virtual screening in food science and nutraceuticals. **Not** intended for toxicology, allergenicity, or regulatory safety certification.

## 2. Model Architecture
- **Backbone:** ChemBERTa (`seyonec/SMILES_tokenized_PubChem_shard00_160k`, 6-layer RoBERTa, 768 hidden size, 12 heads, ~83.5M parameters).
- **Serving runtime:** Exported ONNX graph (`models/model.onnx`) + Rust `tokenizers` (`models/tokenizer/tokenizer.json`) + RDKit SMILES canonicalizer (`src/predictor.py`), removing PyTorch and Transformers from production serving.

## 3. Training & Evaluation Data
- **Official Paper Benchmark (`data.source: fart`):** FartDB splits from `fart-lab/fart` (`train`: 10,517, `val`: 2,254, `test`: 2,254; total 15,025 molecules aggregated from ChemTastesDB, FlavorDB, PlantMolecularTasteDB, TAS2R agonists, IUPAC pKa acids, and Suess et al. umami compounds).
- **Matters Arising Cleaned Benchmark (`data.source: fart_sanitized`):** 12,486 deduplicated molecules from `JacksonBurns/zimmermann_et_al_matters_arising` (excludes pKa-inferred sour labels, contradictory entries, and multi-label duplicates; deduplicated on sanitized InChI).
- **CI Smoke Fallback (`data.source: sample`):** Synthetic/curated 250-molecule benchmark (`data/sample_molecules.csv`) used exclusively for fast CI and offline pipeline verification.

## 4. Reference Results (Paper Table 1 vs. Baseline)
| Setting / Dataset | Accuracy | Macro-F1 | Macro-AUROC | Notes |
|---|---|---|---|---|
| Paper: XGBoost (Morgan FP) on FartDB | 0.8988 | 0.7661 | 0.8520* | *Hard-label AUROC in original notebook (~0.96 with probs) |
| Paper: FART Canonical on FartDB | 0.8860 | 0.7118 | 0.9639 | 20 epochs, no SMILES augmentation |
| Paper: FART Augmented on FartDB | 0.8940 | 0.7737 | 0.9744 | 2 epochs, 10x SMILES enumeration |
| Paper: FART Augmented + Confidence | 0.9155 | 0.7956 | 0.9806 | 94% test support (10/10 unanimous vote) |

*(Update with your Colab reproduction run results from `dvc metrics show` and MLflow!)*

## 5. Known Limitations & Weakest Classes
- **Minority classes (`umami`, `sour` in sanitized set):** `fart_test.csv` contains only 6 `umami` molecules, causing high variance in `umami` F1 (0.25 canonical → 0.50 augmented in paper).
- **pKa sourness bias in FartDB:** ~1,513 sour entries in raw FartDB were inferred from aqueous pKa (2–7) rather than human tasting, causing false sour predictions for acidic non-sour compounds (e.g., saccharin) unless trained on `fart_sanitized`.
- **Single-label prediction head:** Compounds that taste both bitter and sweet are forced into softmax probabilities over 5 mutually exclusive classes; inspect `probabilities` rather than argmax alone for bittersweet candidates.
- **Context limit:** Molecules exceeding `max_length` tokens (or MW > 2000 Da) are truncated.

## 6. How to Retrain
1. Select dataset and training recipe in `params.yaml` (`data.source: fart` or `fart_sanitized`, `features.augmentation: true/false`, `train.epochs`).
2. Run `dvc repro` (on Colab T4 GPU for full FartDB) and verify `metrics/eval.json`, `metrics/per_taste.txt`, and `metrics/gate.json`.
3. Only models passing `src/gate.py` are registered and assigned `@champion` in MLflow.
