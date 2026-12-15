"""Stage 3: fine-tune ChemBERTa (FART), log to MLflow, save PyTorch + ONNX serving bundle."""
import json
import random
import shutil
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import yaml
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.features import LABEL_TO_ID, TASTE_LABELS, augment_dataframe
from src.mlflow_model import FartTasteModel
from src.model import WeightedTrainer, build_fart_model, compute_balanced_class_weights, export_to_onnx
from src.tracking import setup_mlflow

MODEL_DIR = Path("models")
HF_DIR = MODEL_DIR / "hf_model"
SERVE_DIR = MODEL_DIR / "serving"


def _compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def _to_hf_dataset(df: pd.DataFrame, smiles_col: str, tokenizer, max_length: int) -> Dataset:
    records = pd.DataFrame(
        {
            "smiles": df[smiles_col].astype(str).tolist(),
            "label": [LABEL_TO_ID[x] for x in df["label"]],
        }
    )
    ds = Dataset.from_pandas(records, preserve_index=False)
    ds = ds.map(
        lambda batch: tokenizer(batch["smiles"], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=["smiles"],
    )
    return ds


def main():
    params = yaml.safe_load(open("params.yaml"))
    dp, fp, tp = params["data"], params["features"], params["train"]

    seed = int(tp["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_seed(seed)

    train_df = pd.read_csv("data/prepared/train.csv")
    val_df = pd.read_csv("data/prepared/val.csv")
    base_col = "standardized_smiles" if fp.get("smiles_col") == "standardized" else "smiles"

    if fp.get("augmentation", False):
        train_df = augment_dataframe(
            train_df, factor=int(fp.get("augmentation_factor", 10)), smiles_col=base_col, seed=seed
        )
        train_col = "input_smiles"
        if fp.get("augment_val", False):
            val_df = augment_dataframe(
                val_df, factor=int(fp.get("augmentation_factor", 10)), smiles_col=base_col, seed=seed + 1
            )
            val_col = "input_smiles"
        else:
            val_col = base_col
    else:
        train_col = base_col
        val_col = base_col

    ckpt = tp["model_checkpoint"]
    tokenizer = AutoTokenizer.from_pretrained(ckpt, use_fast=True)
    max_len = int(tp.get("max_length", 256))
    train_ds = _to_hf_dataset(train_df, train_col, tokenizer, max_len)
    val_ds = _to_hf_dataset(val_df, val_col, tokenizer, max_len)

    model = build_fart_model(ckpt, num_labels=len(TASTE_LABELS))
    use_fp16 = bool(tp.get("fp16", True) and torch.cuda.is_available())
    ckpt_tmp = MODEL_DIR / "_checkpoints"
    if ckpt_tmp.exists():
        shutil.rmtree(ckpt_tmp)

    training_args = TrainingArguments(
        output_dir=str(ckpt_tmp),
        num_train_epochs=float(tp["epochs"]),
        max_steps=int(tp.get("max_steps", -1)),
        per_device_train_batch_size=int(tp["batch_size"]),
        per_device_eval_batch_size=int(tp["batch_size"]),
        learning_rate=float(tp["lr"]),
        weight_decay=float(tp.get("weight_decay", 0.01)),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=1,
        fp16=use_fp16,
        seed=seed,
        report_to="none",
        disable_tqdm=False,
    )

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    if tp.get("class_weights", False):
        weights = compute_balanced_class_weights(train_ds["label"], num_classes=len(TASTE_LABELS))
        trainer = WeightedTrainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=collator,
            compute_metrics=_compute_metrics,
            class_weights=weights,
        )
    else:
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=collator,
            compute_metrics=_compute_metrics,
        )

    run_name = f"fart-{'aug' if fp.get('augmentation') else 'canon'}-ep{tp['epochs']}"
    setup_mlflow()
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(
            {
                **{f"feat_{k}": v for k, v in fp.items()},
                **tp,
                "data_source": dp["source"],
                "n_train_rows": len(train_df),
                "n_val_rows": len(val_df),
                "device": "cuda" if torch.cuda.is_available() else "cpu",
            }
        )
        t0 = time.time()
        trainer.train()
        train_seconds = time.time() - t0
        mlflow.log_metric("train_seconds", train_seconds)

        # Log per-epoch training & validation metrics from HF trainer history
        epoch_train_loss: dict[int, float] = {}
        for entry in trainer.state.log_history:
            if "loss" in entry and "epoch" in entry:
                epoch_train_loss[int(round(entry["epoch"]))] = float(entry["loss"])
            if "eval_loss" in entry and "epoch" in entry:
                ep = max(0, int(round(entry["epoch"])) - 1)
                metrics_step = {
                    "val_loss": float(entry["eval_loss"]),
                    "val_accuracy": float(entry.get("eval_accuracy", 0.0)),
                    "val_macro_f1": float(entry.get("eval_macro_f1", 0.0)),
                }
                if int(round(entry["epoch"])) in epoch_train_loss:
                    metrics_step["train_loss"] = epoch_train_loss[int(round(entry["epoch"]))]
                mlflow.log_metrics(metrics_step, step=ep)

        val_out = trainer.evaluate(val_ds)
        print(f"best val metrics: {val_out}")

        if HF_DIR.exists():
            shutil.rmtree(HF_DIR)
        if SERVE_DIR.exists():
            shutil.rmtree(SERVE_DIR)
        HF_DIR.mkdir(parents=True, exist_ok=True)
        SERVE_DIR.mkdir(parents=True, exist_ok=True)

        trainer.model.save_pretrained(HF_DIR)
        tokenizer.save_pretrained(SERVE_DIR / "tokenizer")
        onnx_path = export_to_onnx(trainer.model, tokenizer, SERVE_DIR / "model.onnx", max_length=max_len)

        config = {
            "labels": TASTE_LABELS,
            "model_checkpoint": ckpt,
            "max_length": max_len,
            "pad_token_id": int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1),
            "pad_token": str(tokenizer.pad_token or "<pad>"),
            "mlflow_run_id": run.info.run_id,
            "data_source": dp["source"],
            "augmentation": bool(fp.get("augmentation", False)),
            "onnx_file": onnx_path.name,
        }
        with open(SERVE_DIR / "config.json", "w") as f:
            json.dump(config, f, indent=2)

        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=FartTasteModel(),
            artifacts={"model_dir": str(SERVE_DIR)},
            code_paths=["src"],
            pip_requirements=["numpy", "pandas", "onnxruntime", "tokenizers", "rdkit"],
        )
        config["mlflow_model_uri"] = info.model_uri
        with open(SERVE_DIR / "config.json", "w") as f:
            json.dump(config, f, indent=2)
        with open(MODEL_DIR / "config.json", "w") as f:
            json.dump(config, f, indent=2)

        if ckpt_tmp.exists():
            shutil.rmtree(ckpt_tmp)
        print(f"saved HF model to {HF_DIR}/ and ONNX serving bundle to {SERVE_DIR}/ (run {run.info.run_id})")


if __name__ == "__main__":
    main()
