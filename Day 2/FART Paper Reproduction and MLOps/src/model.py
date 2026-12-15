"""FART transformer model wrapper (ChemBERTa fine-tuning + class weights + ONNX export)."""
from pathlib import Path

import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from transformers import AutoModelForSequenceClassification, Trainer

from src.features import ID_TO_LABEL, LABEL_TO_ID, TASTE_LABELS


def build_fart_model(
    model_checkpoint: str = "seyonec/SMILES_tokenized_PubChem_shard00_160k",
    num_labels: int = len(TASTE_LABELS),
):
    """Initialize ChemBERTa sequence classification model for 5-class molecular taste prediction."""
    return AutoModelForSequenceClassification.from_pretrained(
        model_checkpoint,
        num_labels=num_labels,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )


def compute_balanced_class_weights(labels: list[int], num_classes: int = len(TASTE_LABELS)) -> torch.Tensor:
    """Compute inverse-frequency balanced class weights for imbalanced taste datasets."""
    present = np.unique(labels)
    raw = compute_class_weight(class_weight="balanced", classes=present, y=np.array(labels))
    weights = np.ones(num_classes, dtype=np.float32)
    for cls_id, w in zip(present, raw):
        weights[int(cls_id)] = float(w)
    return torch.tensor(weights, dtype=torch.float32)


class WeightedTrainer(Trainer):
    """HuggingFace Trainer subclass supporting class-weighted CrossEntropyLoss (paper CustomTrainer)."""

    def __init__(self, *args, class_weights: torch.Tensor | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss = nn.CrossEntropyLoss(weight=weight)(logits, labels)
        return (loss, outputs) if return_outputs else loss


class _OnnxWrapper(nn.Module):
    """Expose explicit tensor inputs/output for clean ONNX tracing."""

    def __init__(self, hf_model: nn.Module):
        super().__init__()
        self.model = hf_model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export_to_onnx(hf_model: nn.Module, tokenizer, onnx_path: Path, max_length: int = 256) -> Path:
    """Export fine-tuned ChemBERTa to ONNX so serving requires no PyTorch or Transformers."""
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = hf_model.to("cpu").eval()
    wrapper = _OnnxWrapper(cpu_model).eval()

    sample = tokenizer(
        ["CCO", "CC(=O)O"],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    torch.onnx.export(
        wrapper,
        (sample["input_ids"], sample["attention_mask"]),
        str(onnx_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    return onnx_path
