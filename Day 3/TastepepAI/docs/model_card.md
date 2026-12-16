# Model Card — `tastepepai-platform`

## 1. Intended Use
Research and virtual screening tool for:
1. *De novo* generation of candidate short taste peptides (`2-14 AA`) matching customizable 5-digit taste profiles (`>abcde` for Sour, Sweet, Bitter, Salty, Umami).
2. Rapid toxicity risk screening for short peptides (`<= 25 AA`) using SpepToxPred.
3. Physicochemical characterization and lookup against the 1,131 curated TastePepMap peptides.

Not a substitute for experimental synthesis, cell viability, hemolysis, or sensory assays.

## 2. Model Components
- **LA-VAE (`models/serving/lavae/{universal,case_study}/`):** PyTorch Conv1D+Dense VAE (`14 x 21 -> 2000 -> 14 x 21`) trained with Phase I/II/III loss supervision, exported to `encoder.onnx` + `decoder.onnx` with encoded reference `latent_bank.npz`.
- **SpepToxPred (`models/serving/tox/{rf,lgb,xgb,knn,lr}.onnx`):** Weighted ensemble (`RF 0.3, LGBM 0.1, XGB 0.2, KNN 0.2, LR 0.2`) using RF-selected subsets of the 20 paper sequence descriptors (`439, 391, 105, 422, 386` features), exported to ONNX with `StandardScaler` inside each graph.

## 3. Training & Evaluation Data
- **Taste peptides:** `data/raw/Input_taste_peptides.fasta` (`1,131` peptides, length `1-14 AA`, 20 standard amino acids).
- **Toxicity peptides:** `data/raw/pos_train.fasta` (`2,538` toxic `<= 25 AA`) and `data/raw/neg_train.fasta` (`2,538` non-toxic `<= 25 AA`), split stratified `80/10/10` (`4,060 / 508 / 508`) in `src/prepare.py`.

## 4. Known Limitations
- **Sequence length bounds:** LA-VAE generates sequences up to `14 AA`; SpepToxPred accepts peptides up to `25 AA`.
- **Uncertainty labels (`x`) in taste data:** Unreported taste modalities in literature are annotated as `x` (uncertain) rather than confirmed absent; absence of a bitter label in training data does not guarantee zero bitterness at high concentration (paper Section 2.4).
- **Training vs. ONNX serving:** Custom pattern-specific retraining of LA-VAE runs via `src/train.py` or Colab; the Render service executes arbitrary patterns instantaneously via the universal ONNX model + dynamic latent bank partitioning.
