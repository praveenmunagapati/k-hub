"""Stage 3: train SpepToxPred ensemble & LA-VAE generative models, export ONNX, log to MLflow."""
import json
import shutil
import time
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import torch
import yaml
from mlflow import MlflowClient
from mlflow.entities import Metric

from src.baseline import compute_binary_metrics
from src.features import (
    SPEPTOXPRED_WEIGHTS,
    VAE_MAX_LEN,
    compute_model_feature_matrix,
    encode_vae_sequences,
    parse_taste_patterns,
    partition_taste_peptides,
)
from src.mlflow_model import TastePepAIModel
from src.model import (
    export_lavae_to_onnx,
    export_tox_component_to_onnx,
    train_lavae,
    train_tox_component,
)
from src.tracking import setup_mlflow

MODEL_DIR = Path("models")
TORCH_DIR = MODEL_DIR / "torch"
REF_DIR = MODEL_DIR / "reference"
SERVE_DIR = MODEL_DIR / "serving"


def _encode_latent_bank(vae, sequences: list[str], taste_codes: list[str]) -> np.ndarray:
    x_oh = encode_vae_sequences(sequences, max_len=VAE_MAX_LEN)
    dev = next(vae.parameters()).device
    vae.eval()
    with torch.no_grad():
        zm, _ = vae.encode(torch.tensor(x_oh, dtype=torch.float32, device=dev))
    return zm.cpu().numpy().astype(np.float32)


def main():
    params = yaml.safe_load(open("params.yaml"))
    dp, tp = params["data"], params["train"]
    seed = int(tp.get("seed", 42))
    np.random.seed(seed)
    torch.manual_seed(seed)

    for d in (TORCH_DIR, REF_DIR, SERVE_DIR):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    tox_train = pd.read_csv("data/prepared/tox_train.csv")
    tox_val = pd.read_csv("data/prepared/tox_val.csv")
    taste_df = pd.read_csv("data/prepared/taste_peptides.csv")

    train_seqs = tox_train["sequence"].astype(str).tolist()
    val_seqs = tox_val["sequence"].astype(str).tolist()
    y_train = tox_train["label"].to_numpy(dtype=int)
    y_val = tox_val["label"].to_numpy(dtype=int)

    tox_weights = {k: float(v) for k, v in tp.get("tox_weights", SPEPTOXPRED_WEIGHTS).items() if float(v) > 0}
    weight_sum = sum(tox_weights.values())
    tox_selected_indices: dict[str, list[int]] = {}
    tox_onnx_files: dict[str, str] = {}
    tox_scalers: dict[str, dict[str, list[float]]] = {}
    val_ensemble_probs = np.zeros(len(val_seqs), dtype=np.float64)

    (REF_DIR / "tox").mkdir(parents=True, exist_ok=True)
    (SERVE_DIR / "tox").mkdir(parents=True, exist_ok=True)

    setup_mlflow()
    run_name = f"tastepepai-{dp['source']}-ep{tp['lavae_epochs']}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(
            {
                "data_source": dp["source"],
                "n_taste_peptides": len(taste_df),
                "n_tox_train": len(tox_train),
                "n_tox_val": len(tox_val),
                "lavae_epochs": int(tp["lavae_epochs"]),
                "lavae_extend_epochs": int(tp["lavae_extend_epochs"]),
                "lavae_latent_dim": int(tp["latent_dim"]),
                "lavae_conv_filters": int(tp["conv_filters"]),
                "lavae_lr": float(tp["lavae_lr"]),
                "case_study_pattern": str(tp["case_study_pattern"]),
                "tox_weights": json.dumps(tox_weights),
                "device": "cuda" if torch.cuda.is_available() else "cpu",
            }
        )

        t0 = time.time()
        # 1. Train SpepToxPred 5-model ensemble and export ONNX + reference pipelines
        for model_name, weight in tox_weights.items():
            pipe, sel_idx = train_tox_component(
                train_seqs,
                y_train,
                model_name=model_name,
                seed=seed,
                selector_estimators=int(tp.get("selector_estimators", 100)),
            )
            tox_selected_indices[model_name] = sel_idx
            joblib.dump(pipe, REF_DIR / "tox" / f"{model_name}.joblib")
            onnx_rel = f"tox/{model_name}.onnx"
            _, mean, scale = export_tox_component_to_onnx(pipe, len(sel_idx), SERVE_DIR / onnx_rel)
            tox_onnx_files[model_name] = onnx_rel
            tox_scalers[model_name] = {"mean": mean, "scale": scale}

            X_val_sel = compute_model_feature_matrix(val_seqs, model_name)[:, sel_idx]
            p_val = pipe.predict_proba(X_val_sel)[:, 1]
            val_ensemble_probs += (weight / weight_sum) * p_val
            comp_m = compute_binary_metrics(y_val, p_val)
            mlflow.log_metrics({f"val_{model_name}_mcc": comp_m["mcc"], f"val_{model_name}_acc": comp_m["accuracy"]})

        val_tox_metrics = compute_binary_metrics(y_val, val_ensemble_probs)
        mlflow.log_metrics(
            {
                "val_tox_accuracy": val_tox_metrics["accuracy"],
                "val_tox_mcc": val_tox_metrics["mcc"],
                "val_tox_f1": val_tox_metrics["f1"],
                "val_tox_specificity": val_tox_metrics["specificity"],
            }
        )
        print(f"SpepToxPred val metrics: {val_tox_metrics}")

        # 2. Train LA-VAE models: universal (all taste peptides) + case_study (paper Section 2.4)
        taste_records = list(zip(taste_df["taste_code"].astype(str), taste_df["sequence"].astype(str)))
        all_codes = [c for c, _ in taste_records]
        all_seqs = [s for _, s in taste_records]

        lavae_cfg: dict[str, dict] = {}
        case_pat = str(tp.get("case_study_pattern", "x10xx,xx01x,xx0x1"))
        case_pos, _ = partition_taste_peptides(taste_records, parse_taste_patterns(case_pat))
        lavae_specs = [
            ("universal", "xxxxx", all_seqs),
            ("case_study", case_pat, case_pos),
        ]

        quantize = bool(tp.get("quantize_onnx", False))
        for key, pattern_str, train_subset in lavae_specs:
            x_oh = encode_vae_sequences(train_subset, max_len=VAE_MAX_LEN)
            vae, summary = train_lavae(
                x_oh,
                epochs=int(tp["lavae_epochs"]),
                extend_epochs=int(tp["lavae_extend_epochs"]),
                batch_size=int(tp["lavae_batch_size"]),
                lr=float(tp["lavae_lr"]),
                latent_dim=int(tp["latent_dim"]),
                conv_filters=int(tp["conv_filters"]),
                dropout_rate=float(tp.get("dropout_rate", 0.0)),
                l1_reg=float(tp.get("l1_reg", 0.0)),
                seed=seed,
            )
            torch.save(vae.state_dict(), TORCH_DIR / f"lavae_{key}.pt")

            serve_subdir = SERVE_DIR / "lavae" / key
            export_lavae_to_onnx(vae, serve_subdir, quantize=quantize)

            # Store encoded latent embeddings for all 1,131 taste peptides for bilateral k-NN screening
            z_bank = _encode_latent_bank(vae, all_seqs, all_codes)
            np.savez_compressed(
                serve_subdir / "latent_bank.npz",
                z_mean=z_bank,
                taste_codes=np.array(all_codes),
                sequences=np.array(all_seqs),
            )

            # Log per-epoch loss curves in a single SQLite batch transaction
            ts_ms = int(time.time() * 1000)
            batch_metrics: list[Metric] = []
            for entry in summary["history"]:
                step = entry["epoch"] - 1
                batch_metrics.extend(
                    [
                        Metric(f"{key}_total_loss", float(entry["total_loss"]), ts_ms, step),
                        Metric(f"{key}_rec_loss", float(entry["rec_loss"]), ts_ms, step),
                        Metric(f"{key}_kl_loss", float(entry["kl_loss"]), ts_ms, step),
                    ]
                )
            MlflowClient().log_batch(run.info.run_id, metrics=batch_metrics)
            mlflow.log_metrics(
                {
                    f"{key}_best_total_loss": summary["best_total_loss"],
                    f"{key}_best_rec_loss": summary["best_rec_loss"],
                    f"{key}_best_kl_loss": summary["best_kl_loss"],
                    f"{key}_selected_epoch": summary["selected_epoch"],
                }
            )
            print(
                f"LA-VAE [{key}] ({pattern_str}): n={len(train_subset)}, phase={summary['stopped_phase']}, "
                f"ep={summary['selected_epoch']}, total={summary['best_total_loss']:.4f}, "
                f"rec={summary['best_rec_loss']:.4f}, kl={summary['best_kl_loss']:.4f}"
            )
            lavae_cfg[key] = {
                "pattern": ",".join(parse_taste_patterns(pattern_str)),
                "dir": f"lavae/{key}",
                "latent_dim": int(tp["latent_dim"]),
                "seq_len": VAE_MAX_LEN,
                "vocab_size": 21,
                "quantized_onnx": quantize,
                "n_train_sequences": len(train_subset),
                "selected_epoch": summary["selected_epoch"],
                "stopped_phase": summary["stopped_phase"],
                "best_total_loss": round(summary["best_total_loss"], 6),
            }

        train_seconds = time.time() - t0
        mlflow.log_metric("train_seconds", train_seconds)

        config = {
            "model_name": "tastepepai-platform",
            "mlflow_run_id": run.info.run_id,
            "data_source": dp["source"],
            "tox_threshold": 0.5,
            "tox_labels": ["non-toxic", "toxic"],
            "tox_weights": tox_weights,
            "tox_onnx_files": tox_onnx_files,
            "tox_selected_indices": tox_selected_indices,
            "tox_scalers": tox_scalers,
            "lavae_models": lavae_cfg,
        }
        with open(SERVE_DIR / "config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=TastePepAIModel(),
            artifacts={"model_dir": str(SERVE_DIR)},
            code_paths=["src"],
            pip_requirements=["numpy", "onnxruntime", "biopython"],
        )
        config["mlflow_model_uri"] = info.model_uri
        with open(SERVE_DIR / "config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        with open(MODEL_DIR / "config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

        print(f"Saved TastePepAI serving bundle to {SERVE_DIR}/ (run {run.info.run_id}) in {train_seconds:.1f}s")


if __name__ == "__main__":
    main()
