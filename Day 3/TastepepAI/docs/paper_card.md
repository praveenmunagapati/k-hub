# Paper Card — TastePepAI (Yue et al., *PLOS Computational Biology* 2025)

**Primary Paper:** TastepepAI: An artificial intelligence platform for taste peptide *de novo* design (Jianda Yue, Tingting Li, ..., Zhonghua Liu, Ying Wang, *PLOS Comput Biol* **21**(10): e1013602, Oct 16, 2025) — https://doi.org/10.1371/journal.pcbi.1013602  
**Official Code & Datasets:** https://github.com/leleshidawang/TastePepAI

## 1. Problem
Identify and *de novo* design short taste-active peptides (`<= 14 AA`, e.g., sweet, salty, umami) while selectively avoiding unwanted tastes (e.g., bitterness) and screening out toxic candidates (`<= 25 AA`) prior to costly peptide synthesis and electronic-tongue / wet-lab testing.

## 2. Architecture & Methods
### A. LA-VAE (Loss-supervised Adaptive Variational Autoencoder)
- **Interactive 5-digit taste pattern (`>abcde`):** `[Sour, Sweet, Bitter, Salty, Umami]` using `1` (desired), `0` (avoid), `x` (no preference). Supports Single Pattern Mode (`>xxxx1`) and Multiple Pattern Mode (`>x10xx,xx01x,xx0x1`).
- **Representation:** One-hot matrix `(14, 21)` using `XACDEFGHIKLMNPQRSTVWY` (`X` padding).
- **Network:** Encoder `Conv1D(32, k=3)` -> Flatten -> `Dense(2000)` (`z_mean`, `z_log_var`); Reparameterization; Mirror Decoder `Dense(448)` -> `Conv1D(32, k=3)` -> `Dense(294)` -> Reshape `(14, 21)` -> Softmax.
- **Loss & 3-Phase Loss Supervision:** `Loss_total = 294 * BCE(x, x_hat) + KL`. Phase I (first half of epochs) tracks lowest `(total, rec, kl)`; Phase II stops when all three improve simultaneously; Phase III triggers elastic extension epochs if Phase II has not converged.
- **Taste-Avoidance Contrastive Screening & Clustering:** Computes `k=5` Euclidean distances in latent space (`avg_dist_to_positive`, `avg_dist_to_negative`, `diff_avg_dist_pos_neg`), scores VAE uncertainty (`1 / (1 + exp(mean(exp(z_log_var)) - 5))`), keeps top 25%, and selects cluster representatives via Needleman-Wunsch global alignment (`>= 70%` similarity graph).

### B. SpepToxPred (Short-Peptide Toxicity Predictor, `<= 25 AA`)
- **Features:** 20 sequence encoding descriptors (`AAC`, `DPC`, `TPC`, `GAAC`, `GDPC`, `GTPC`, `CTDC`, `CTDT`, `CTDD`, `Ctriad`, `EAAC`, `EGAAC`, `CKSAAP`, `Binary`, `BLOSUM62`, `DDE`, `PAAC`, `APAAC`, `Z-scale`) normalized with `StandardScaler` and filtered by Random Forest feature importance.
- **Ensemble (Paper Fig 4A Model 1):** Weighted voting across `RF (0.3)`, `LGBM (0.1)`, `XGB (0.2)`, `KNN (0.2)`, and `LR (0.2)` (paper independent test MCC `0.7019`, accuracy `0.8445`).

### C. Physicochemical Analysis & Serving Optimization
- **Physicochemical profiling:** BioPython `ProteinAnalysis` (MW, pI, net charge at pH 7.0, GRAVY, aromaticity, instability index, secondary structure fractions, molar extinction) + aliphatic index, charge density, hydrophobic ratio, and Eisenberg hydrophobic moment.
- **Production ONNX Serving (MLOps Extension):** Exports both LA-VAE (`encoder.onnx` + `decoder.onnx`) and all 5 SpepToxPred pipelines (`{rf,lgb,xgb,knn,lr}.onnx`) to ONNX Runtime so Render deployment needs **no PyTorch, TensorFlow, or scikit-learn**.

## 3. Code vs. Paper Alignment Notes
1. **SpepToxPred ensemble weights:** The paper text & Fig 4A report Model 1 (`RF 0.3, LGBM 0.1, XGB 0.2, KNN 0.2, LR 0.2`, MCC=0.7019), whereas the upstream script `03-TasToxPred.py` had a hardcoded exploratory dict (`xgb 0.3, svm 0.1, knn 0.2, lr 0.3, adb 0.1`). We follow the paper's published Model 1 weights in `params.yaml`.
2. **KL reduction & L1 regularization:** Upstream `02_LA-VAE.py` computes `tf.reduce_mean(kl_loss)` and omits Keras `self.losses` from the `GradientTape` loss, which produces the paper's reported `Loss_tol ~ 0.18`. Our PyTorch implementation reproduces this exact training objective (`l1_reg=0.0` default, configurable in `params.yaml`).
3. **Held-out toxicity test split & leak-free feature selection:** Upstream `TasToxPred/dataset/` provides the `2,538 + 2,538` training pool (`pos_train.fasta`, `neg_train.fasta`); `src/prepare.py` constructs a stratified `80/10/10` (`4,060 / 508 / 508`) split and fits `StandardScaler` + RF feature selection strictly on `tox_train` (preventing the CV feature-selection leakage present in `03-TasToxPred.py`). On this leak-free split, SpepToxPred achieves `MCC ~0.62` on `tox_val` and `~0.55` on `tox_test` while outperforming every individual base classifier.
4. **ONNX scaler precision:** `StandardScaler` statistics (`mean`, `scale`) are stored in `config.json` and applied in float64 NumPy before calling standalone ONNX classifier graphs, preserving `< 1e-6` parity across `RF`, `LGBM`, `XGB`, `KNN`, and `LR`.
