# Paper card — FART (Zimmermann et al., 2025) & Matters Arising (Burns et al., 2026)

**Primary Paper:** A chemical language model for molecular taste prediction (Zimmermann, Sieben, Seng, Pestlin & Görlich, *npj Science of Food* **9**, 122, 2025) — https://doi.org/10.1038/s41538-025-00474-z  
**Code & Data:** https://github.com/fart-lab/fart (models also on Hugging Face under `FartLabs/`)  
**Follow-up Critique:** Matters arising: a chemical language model for molecular taste prediction (Burns, Zheng & Green, *npj Science of Food* **10**, 395, 2026) — https://github.com/jacksonburns/zimmermann_et_al_matters_arising

## 1. Problem (one sentence, in the customer's words)
We need to screen candidate small molecules for their human taste profile (sweet, bitter, sour, umami, or undefined) directly from chemical structure (SMILES) before running expensive sensory panels or wet-lab assays.

## 2. Input → output
| | |
|---|---|
| Input | Canonical (or randomized) SMILES string of a small molecule (MW ≤ 2000 Da, single neutral fragment) |
| Output | Predicted taste class + 5-class probability distribution (plus optional 10-SMILES consensus confidence flag) |
| Label set (alphabetical) | `0: bitter`, `1: sour`, `2: sweet`, `3: umami`, `4: undefined` |

## 3. Method
- **Representation of a molecule:** Tokenized SMILES string using ChemBERTa's Byte-Level BPE tokenizer (`seyonec/SMILES_tokenized_PubChem_shard00_160k`, vocab size 52,000, max context 514 tokens).
- **Backbone:** Pre-trained ChemBERTa (`RobertaForSequenceClassification`: 6 Transformer layers, hidden size 768, 12 attention heads, ~83.5M parameters, pre-trained via MLM on PubChem SMILES).
- **Classification head + loss:** Sequence classification head over the `[CLS]` (`<s>`) representation → linear layer to 5 logits → categorical Cross-Entropy loss (with optional inverse-frequency class weights via `CustomTrainer`).
- **Tricks in the paper:**
  1. **10x SMILES augmentation (`FART augmented`):** Generating up to 10 unique non-canonical random SMILES strings per molecule via RDKit (`Chem.MolToSmiles(mol, canonical=False, doRandom=True)`) to overcome SMILES non-uniqueness and improve generalization on uncanonicalized inputs.
  2. **Consensus voting confidence (`FART augmented + confidence`):** At inference, running 10 random SMILES variants per molecule and accepting a prediction only on 10/10 agreement (~94% test coverage, boosting accuracy to 91.55%).
  3. **Production serving optimization (our MLOps extension):** Exporting the fine-tuned PyTorch model to ONNX (`onnxruntime` + Rust `tokenizers` + RDKit canonicalization) so serving needs **no PyTorch** and **no Transformers** in the container.

## 4. Training & baseline recipe
| Setting | Paper value | Our value | Why different / notes |
|---|---|---|---|
| Pretrained checkpoint | `seyonec/SMILES_tokenized_PubChem_shard00_160k` | Same (default) | Exact paper checkpoint |
| Max sequence length | 512 | 256 (dynamic padding) | Max FartDB SMILES is 282 chars (~150 tokens); dynamic padding gives ~5–8x faster GPU training with identical math |
| Epochs (canonical) | 20 | 20 (`fart`), 2–3 (`sample` CI) | CI uses `sample` mode for fast ~1-min checks |
| Epochs (10x augmented) | 2 | 2 (`fart` augmented) | Same as paper |
| Learning rate | `1e-5` (Methods text) / `5e-5` (HF default in `FART_Models.ipynb`) | `1e-5` (configurable in `params.yaml`) | Documented discrepancy below |
| Batch size | 16 | 16 | Same as paper |
| Weight decay | 0.01 | 0.01 | Same as paper |
| Best checkpoint metric | Lowest eval loss (`load_best_model_at_end=True`) | `eval_loss` (epoch strategy) | Matches paper Methods text |
| Baseline | XGBoost on 1024-bit Morgan FP (r=2) + optional 15 Mordred descriptors | XGBoost on 1024-bit Morgan FP (r=2) | Mordred omitted by default due to legacy dependency constraints; paper noted descriptors added no gain |

## 5. Numbers to reproduce (Paper Table 1, FartDB official test split n=2,254)
| Model | Paper Accuracy | Paper Macro-P | Paper Macro-R | Paper Macro-F1 | Paper AUROC | Support | Our result | Gap & Notes |
|---|---|---|---|---|---|---|---|---|
| XGBoost: Morgan FP (baseline) | 0.8988 | 0.8169 | 0.7400 | 0.7661 | 0.8520* | 100% | *(run in Colab)* | *Paper's `Tree-Baseline-Models.ipynb` passed hard labels (`label_binarize(y_pred)`) to `roc_auc_score`; probability-based OvR AUROC is ~0.96 |
| FART (canonical) | 0.8860 | 0.7720 | 0.6873 | 0.7118 | 0.9639 | 100% | *(run in Colab)* | |
| FART augmented (10x SMILES) | 0.8940 | 0.8789 | 0.7388 | 0.7737 | 0.9744 | 100% | *(run in Colab)* | |
| FART augmented + confidence (10/10 vote) | 0.9155 | 0.9000 | 0.7617 | 0.7956 | 0.9806 | 94% | *(run in Colab)* | Abstains on ~6% of ambiguous molecules |

## 6. What the paper and original notebook leave unclear (or contain bugs in)
1. **Learning rate mismatch:** Methods text states `1e-5`, whereas `models/FART_Models.ipynb` omitted `learning_rate` in `TrainingArguments` (falling back to HuggingFace's default `5e-5`). We expose `train.lr` in `params.yaml` (defaulting to `1e-5` per paper text).
2. **`CustomTrainer` undefined in `FART_Models.ipynb`:** Cell 11 instantiates `CustomTrainer` for optional class-weighted loss, without defining it in the notebook. We implement `WeightedTrainer` explicitly behind `train.class_weights: true/false`.
3. **Augmentation loop bug in `FART_Models.ipynb` Cell 5:** The original notebook iterates over `for taste in tastes:` around `for entry in dataset:` with an `else: augmented_data.append(entry)`, duplicating every entry 4 extra times per non-matching taste! We fix this to augment each molecule exactly once (`augmentation_factor` random SMILES per molecule).
4. **Hard-label vs probability AUROC in `Tree-Baseline-Models.ipynb`:** Tree baselines computed `roc_auc_score` on binarized hard predictions instead of `predict_proba`, artificially depressing XGBoost AUROC from ~0.96 to `0.8520`. Our `src/baseline.py` computes true probability-based macro OvR AUROC.
5. **Label encoding bug in `FART_Models.ipynb` Cell 8:** `label_encoder.fit_transform` was called separately on train, val, and test (safe only if all 5 classes appear in every split, risky on small subsets). We fix a canonical `TASTE_LABELS = ["bitter", "sour", "sweet", "umami", "undefined"]`.

## 7. Domain adaptation & 2026 Matters Arising plan (`fart_sanitized` & `fart_alt`)
- **Matters Arising critique (`data.source: fart_sanitized`):** Burns et al. (2026) identified that (a) 1,513 IUPAC pKa 2–7 acids were assumed sour without sensory validation (mislabeling saccharin, caffeic acid, L-glutamic acid), (b) salt/tautomer/stereoisomer variants leaked across splits (~12,486 sanitized entries after InChI deduplication), and (c) abstaining on 6% low-confidence molecules inflates reported metrics when compared against non-abstaining baselines.
- **FART authors' robustness check (`data.source: fart_alt` / `use_alt_test: true`):** Zimmermann et al. published `dataset_alternate_standardization` (14,810 entries, 2,237 cleaned test molecules) showing why aggressive tautomer/stereo stripping can erase real taste biology (e.g., L- vs D-glutamate umami, aspartame enantiomers sweet vs bitter).
- **Our MLOps pipeline supports all three datasets** (`fart`, `fart_sanitized`, `fart_alt`) plus `sample` for fast CI, evaluating every model honestly with **macro-F1**, **macro-AUROC**, **per-taste breakdown**, and **XGBoost baseline comparison** behind an automated release gate.
