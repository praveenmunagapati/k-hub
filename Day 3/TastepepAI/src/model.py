"""TastePepAI models: LA-VAE (PyTorch + loss-supervised adaptive training + ONNX export)
and SpepToxPred (5-model weighted voting ensemble + ONNX export).

Matches the mathematical specification in `paper/journal.pcbi.1013602.pdf`:
  * Section 4.3.2: LA-VAE (Conv1D=32, k=3 -> 2000-D Gaussian latent space -> mirror decoder,
    scaled BCE*294 + KL loss, Phase I/II/III loss-supervised early stopping & extension).
  * Section 4.3.4 & Fig 4A: SpepToxPred (RF 0.3, LGBM 0.1, XGB 0.2, KNN 0.2, LR 0.2) with
    StandardScaler + Random Forest feature importance selection.
"""
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lightgbm import LGBMClassifier
from onnxmltools.convert.lightgbm.operator_converters.LightGbm import convert_lightgbm
from onnxmltools.convert.xgboost.operator_converters.XGBoost import convert_xgboost
from onnxruntime.quantization import QuantType, quantize_dynamic
from skl2onnx import convert_sklearn, update_registered_converter
from skl2onnx.common.data_types import FloatTensorType
from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from src.features import (
    MODEL_FEATURE_COUNTS,
    VAE_MAX_LEN,
    VAE_NUM_TOKENS,
    compute_model_feature_matrix,
)

# Register XGBoost and LightGBM converters with skl2onnx once at import time.
update_registered_converter(
    XGBClassifier,
    "XGBoostXGBClassifier",
    calculate_linear_classifier_output_shapes,
    convert_xgboost,
    options={"nocl": [True, False], "zipmap": [True, False, "columns"]},
)
update_registered_converter(
    LGBMClassifier,
    "LightGbmLGBMClassifier",
    calculate_linear_classifier_output_shapes,
    convert_lightgbm,
    options={"nocl": [True, False], "zipmap": [True, False, "columns"]},
)


class LAVAE(nn.Module):
    """Loss-supervised Adaptive Variational Autoencoder (LA-VAE) for 14-AA taste peptides."""

    def __init__(
        self,
        seq_len: int = VAE_MAX_LEN,
        vocab_size: int = VAE_NUM_TOKENS,
        conv_filters: int = 32,
        latent_dim: int = 2000,
        dropout_rate: float = 0.0,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.conv_filters = conv_filters
        self.latent_dim = latent_dim
        flat_dim = conv_filters * seq_len

        self.enc_conv = nn.Conv1d(vocab_size, conv_filters, kernel_size=3, padding=1)
        self.enc_drop = nn.Dropout(dropout_rate)
        self.fc_mean = nn.Linear(flat_dim, latent_dim)
        self.fc_log_var = nn.Linear(flat_dim, latent_dim)

        self.dec_fc = nn.Linear(latent_dim, flat_dim)
        self.dec_conv = nn.Conv1d(conv_filters, conv_filters, kernel_size=3, padding=1)
        self.dec_drop = nn.Dropout(dropout_rate)
        self.dec_out = nn.Linear(flat_dim, seq_len * vocab_size)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L, V) -> Conv1d expects (B, V, L)
        h = F.relu(self.enc_conv(x.transpose(1, 2)))
        h = self.enc_drop(h)
        h = h.transpose(1, 2).contiguous().flatten(1)
        return self.fc_mean(h), self.fc_log_var(h)

    def reparameterize(self, z_mean: torch.Tensor, z_log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * z_log_var)
        eps = torch.randn_like(std)
        return z_mean + std * eps

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.dec_fc(z)).view(-1, self.seq_len, self.conv_filters)
        h = F.relu(self.dec_conv(h.transpose(1, 2)))
        h = self.dec_drop(h)
        h = h.transpose(1, 2).contiguous().flatten(1)
        logits = self.dec_out(h).view(-1, self.seq_len, self.vocab_size)
        return F.softmax(logits, dim=-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_mean, z_log_var = self.encode(x)
        z = self.reparameterize(z_mean, z_log_var)
        recon = self.decode(z)
        return recon, z_mean, z_log_var


def lavae_loss(
    x: torch.Tensor,
    recon: torch.Tensor,
    z_mean: torch.Tensor,
    z_log_var: torch.Tensor,
    l1_reg: float = 0.0,
    vae: LAVAE | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute scaled BCE reconstruction loss (`* 294`) + KL divergence per paper Eq. 1-3."""
    scale = float(x.shape[1] * x.shape[2])  # 14 * 21 = 294
    recon_clamped = recon.clamp(1e-7, 1.0 - 1e-7)
    rec_loss = F.binary_cross_entropy(recon_clamped, x, reduction="mean") * scale
    kl_loss = -0.5 * torch.mean(1.0 + z_log_var - z_mean.pow(2) - torch.exp(z_log_var))
    total = rec_loss + kl_loss
    if l1_reg > 0.0 and vae is not None:
        l1_term = (
            vae.fc_mean.weight.abs().sum()
            + vae.fc_log_var.weight.abs().sum()
            + vae.dec_fc.weight.abs().sum()
            + vae.dec_out.weight.abs().sum()
        )
        total = total + l1_reg * l1_term
    return total, rec_loss, kl_loss


def train_lavae(
    x_onehot: np.ndarray,
    epochs: int = 500,
    extend_epochs: int = 500,
    batch_size: int = 16,
    lr: float = 0.001,
    latent_dim: int = 2000,
    conv_filters: int = 32,
    dropout_rate: float = 0.0,
    l1_reg: float = 0.0,
    seed: int = 42,
    device: str | None = None,
) -> tuple[LAVAE, dict]:
    """Train LA-VAE using 3-phase loss-supervised adaptive optimization (Section 2.2 & Fig 3A)."""
    if len(x_onehot) == 0:
        raise ValueError("Cannot train LA-VAE on empty dataset.")

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    vae = LAVAE(
        seq_len=x_onehot.shape[1],
        vocab_size=x_onehot.shape[2],
        conv_filters=conv_filters,
        latent_dim=latent_dim,
        dropout_rate=dropout_rate,
    ).to(dev)
    optimizer = torch.optim.Adam(vae.parameters(), lr=lr)

    tensor_x = torch.tensor(x_onehot, dtype=torch.float32)
    eff_bs = max(1, min(batch_size, len(x_onehot)))
    loader = DataLoader(TensorDataset(tensor_x), batch_size=eff_bs, shuffle=True)

    half_epoch = max(1, epochs // 2)
    best_phase1: tuple[float, float, float] | None = None
    best_overall_loss = float("inf")
    best_overall_state = copy.deepcopy(vae.state_dict())
    best_overall_metrics = (0.0, 0.0, 0.0, 1)
    history: list[dict] = []

    def _run_epoch(ep_idx: int, phase_name: str) -> tuple[float, float, float]:
        vae.train()
        tot_sum = rec_sum = kl_sum = 0.0
        n_batches = 0
        for (bx,) in loader:
            bx = bx.to(dev)
            optimizer.zero_grad()
            recon, zm, zlv = vae(bx)
            tot, rec, kl = lavae_loss(bx, recon, zm, zlv, l1_reg=l1_reg, vae=vae)
            tot.backward()
            optimizer.step()
            tot_sum += float(tot.item())
            rec_sum += float(rec.item())
            kl_sum += float(kl.item())
            n_batches += 1
        vals = (tot_sum / n_batches, rec_sum / n_batches, kl_sum / n_batches)
        history.append(
            {
                "epoch": ep_idx + 1,
                "phase": phase_name,
                "total_loss": vals[0],
                "rec_loss": vals[1],
                "kl_loss": vals[2],
            }
        )
        return vals

    stopped_phase = "best_overall"
    stopped_epoch = epochs

    # Phase I (exploration) + Phase II (convergence under dual strict constraint)
    for ep in range(epochs):
        phase = "phase1" if ep < half_epoch else "phase2"
        tot, rec, kl = _run_epoch(ep, phase)
        if tot < best_overall_loss:
            best_overall_loss = tot
            best_overall_state = copy.deepcopy(vae.state_dict())
            best_overall_metrics = (tot, rec, kl, ep + 1)

        if ep < half_epoch:
            if best_phase1 is None or tot < best_phase1[0]:
                best_phase1 = (tot, rec, kl)
        else:
            assert best_phase1 is not None
            if tot < best_phase1[0] and rec < best_phase1[1] and kl < best_phase1[2]:
                best_overall_state = copy.deepcopy(vae.state_dict())
                best_overall_metrics = (tot, rec, kl, ep + 1)
                stopped_phase = "phase2"
                stopped_epoch = ep + 1
                break
    else:
        # Phase III (elastic extension) if Phase II did not satisfy dual constraint
        for ext in range(extend_epochs):
            ep = epochs + ext
            tot, rec, kl = _run_epoch(ep, "phase3_extension")
            if tot < best_overall_loss:
                best_overall_loss = tot
                best_overall_state = copy.deepcopy(vae.state_dict())
                best_overall_metrics = (tot, rec, kl, ep + 1)
            assert best_phase1 is not None
            if tot < best_phase1[0] and rec < best_phase1[1] and kl < best_phase1[2]:
                best_overall_state = copy.deepcopy(vae.state_dict())
                best_overall_metrics = (tot, rec, kl, ep + 1)
                stopped_phase = "phase3_extension"
                stopped_epoch = ep + 1
                break
            stopped_epoch = ep + 1

    vae.load_state_dict(best_overall_state)
    vae.eval()
    summary = {
        "n_samples": int(len(x_onehot)),
        "stopped_phase": stopped_phase,
        "selected_epoch": int(best_overall_metrics[3]),
        "epochs_ran": int(stopped_epoch),
        "best_total_loss": float(best_overall_metrics[0]),
        "best_rec_loss": float(best_overall_metrics[1]),
        "best_kl_loss": float(best_overall_metrics[2]),
        "phase1_best_total_loss": float(best_phase1[0]) if best_phase1 else float(best_overall_metrics[0]),
        "history": history,
    }
    return vae, summary


class _LavaeEncoderWrapper(nn.Module):
    def __init__(self, vae: LAVAE):
        super().__init__()
        self.vae = vae

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.vae.encode(x)


class _LavaeDecoderWrapper(nn.Module):
    def __init__(self, vae: LAVAE):
        super().__init__()
        self.vae = vae

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.vae.decode(z)


def export_lavae_to_onnx(
    vae: LAVAE, out_dir: Path, quantize: bool = False
) -> tuple[Path, Path]:
    """Export trained LA-VAE encoder & decoder to ONNX."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_vae = copy.deepcopy(vae).to("cpu").eval()

    enc_path = out_dir / "encoder.onnx"
    dec_path = out_dir / "decoder.onnx"
    dummy_x = torch.zeros(2, cpu_vae.seq_len, cpu_vae.vocab_size, dtype=torch.float32)
    dummy_z = torch.zeros(2, cpu_vae.latent_dim, dtype=torch.float32)

    enc_raw = enc_path.with_suffix(".fp32.onnx") if quantize else enc_path
    dec_raw = dec_path.with_suffix(".fp32.onnx") if quantize else dec_path

    torch.onnx.export(
        _LavaeEncoderWrapper(cpu_vae).eval(),
        (dummy_x,),
        str(enc_raw),
        input_names=["x"],
        output_names=["z_mean", "z_log_var"],
        dynamic_axes={"x": {0: "batch"}, "z_mean": {0: "batch"}, "z_log_var": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    torch.onnx.export(
        _LavaeDecoderWrapper(cpu_vae).eval(),
        (dummy_z,),
        str(dec_raw),
        input_names=["z"],
        output_names=["probs"],
        dynamic_axes={"z": {0: "batch"}, "probs": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    if quantize:
        quantize_dynamic(str(enc_raw), str(enc_path), weight_type=QuantType.QInt8)
        quantize_dynamic(str(dec_raw), str(dec_path), weight_type=QuantType.QInt8)
        enc_raw.unlink(missing_ok=True)
        dec_raw.unlink(missing_ok=True)

    return enc_path, dec_path


def build_tox_estimator(model_name: str, seed: int = 42):
    """Construct one of the SpepToxPred candidate classifiers (paper Section 4.3.4)."""
    if model_name == "rf":
        return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    if model_name == "ert":
        return ExtraTreesClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    if model_name == "lgb":
        return LGBMClassifier(n_estimators=100, random_state=seed, n_jobs=-1, verbose=-1)
    if model_name == "xgb":
        return XGBClassifier(n_estimators=100, random_state=seed, eval_metric="logloss", n_jobs=-1)
    if model_name == "svm":
        return SVC(random_state=seed, probability=True)
    if model_name == "knn":
        return KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    if model_name == "lr":
        return LogisticRegression(max_iter=1000, random_state=seed)
    if model_name == "adb":
        return AdaBoostClassifier(random_state=seed)
    raise ValueError(f"Unsupported SpepToxPred model: {model_name!r}")


def train_tox_component(
    sequences: list[str],
    y: np.ndarray,
    model_name: str,
    seed: int = 42,
    selector_estimators: int = 100,
) -> tuple[Pipeline, list[int]]:
    """Train one SpepToxPred base model with StandardScaler + RF importance feature selection."""
    X_raw = compute_model_feature_matrix(sequences, model_name)
    scaler_full = StandardScaler()
    X_scaled = scaler_full.fit_transform(X_raw)

    rf_selector = RandomForestClassifier(n_estimators=selector_estimators, random_state=seed, n_jobs=-1)
    rf_selector.fit(X_scaled, y)
    n_keep = min(MODEL_FEATURE_COUNTS[model_name], X_raw.shape[1])
    selected = np.argsort(rf_selector.feature_importances_)[::-1][:n_keep].astype(int).tolist()

    X_sel = X_raw[:, selected]
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", build_tox_estimator(model_name, seed=seed))])
    pipe.fit(X_sel, y)
    return pipe, selected


def export_tox_component_to_onnx(
    pipeline: Pipeline, n_features: int, onnx_path: Path
) -> tuple[Path, list[float], list[float]]:
    """Export the fitted SpepToxPred classifier to ONNX and return `(path, mean, scale)`."""
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    scaler = pipeline.named_steps["scaler"]
    clf = pipeline.named_steps["clf"]
    onx = convert_sklearn(
        clf,
        initial_types=[("X", FloatTensorType([None, n_features]))],
        options={id(clf): {"zipmap": False}},
        target_opset={"": 17, "ai.onnx.ml": 3},
    )
    onnx_path.write_bytes(onx.SerializeToString())
    mean = scaler.mean_.astype(float).tolist()
    scale = scaler.scale_.astype(float).tolist()
    return onnx_path, mean, scale
