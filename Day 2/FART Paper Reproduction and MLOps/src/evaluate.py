"""Stage 4: evaluate the saved ONNX FART model on the held-out test set.

Computes paper Table 1 metrics: Accuracy, Macro Precision, Macro Recall, Macro-F1,
Weighted-F1, One-vs-Rest Macro AUROC, per-taste report, and inference latency.
Optionally runs 10-SMILES consensus voting (`eval.confidence_voting: true`).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.features import LABEL_TO_ID, TASTE_LABELS
from src.predictor import Predictor


def _safe_macro_auroc(y_true: np.ndarray, probs: np.ndarray) -> float:
    present = sorted(np.unique(y_true).tolist())
    if len(present) < 2:
        return 0.0
    if len(present) == probs.shape[1]:
        return float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    scores = []
    for c in present:
        y_bin = (y_true == c).astype(int)
        if 0 < y_bin.sum() < len(y_bin):
            scores.append(roc_auc_score(y_bin, probs[:, c]))
    return float(np.mean(scores)) if scores else 0.0


def _per_class_auroc_lines(y_true: np.ndarray, probs: np.ndarray, labels: list[str]) -> list[str]:
    lines = ["", "Per-class One-vs-Rest AUROC:"]
    for i, name in enumerate(labels):
        y_bin = (y_true == i).astype(int)
        if 0 < y_bin.sum() < len(y_bin):
            auc = roc_auc_score(y_bin, probs[:, i])
            lines.append(f"  {name:<12} AUROC={auc:.4f} (n={int(y_bin.sum())})")
        else:
            lines.append(f"  {name:<12} AUROC=N/A (n={int(y_bin.sum())})")
    return lines


def main():
    params = yaml.safe_load(open("params.yaml"))
    fp, ep = params["features"], params["eval"]
    test = pd.read_csv("data/prepared/test.csv")
    col = "standardized_smiles" if fp.get("smiles_col") == "standardized" else "smiles"
    smiles_list = test[col].astype(str).tolist()
    y_true = np.array([LABEL_TO_ID[x] for x in test["label"]])

    p = Predictor()
    batch_size = int(ep.get("batch_size", 32))
    t0 = time.time()
    probs = p.predict_proba(smiles_list, batch_size=batch_size, canonicalize=False)
    ms_per_molecule = (time.time() - t0) * 1000 / len(test)
    pred_ids = probs.argmax(axis=1)
    pred_labels = [p.labels[i] for i in pred_ids]

    m = {
        "accuracy": float(accuracy_score(y_true, pred_ids)),
        "macro_f1": float(f1_score(y_true, pred_ids, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, pred_ids, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, pred_ids, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, pred_ids, average="weighted", zero_division=0)),
        "macro_auroc": _safe_macro_auroc(y_true, probs),
        "ms_per_molecule": float(ms_per_molecule),
        "n_test": int(len(test)),
    }

    extra_lines: list[str] = []
    if ep.get("confidence_voting", False):
        ens_n = int(fp.get("augmentation_factor", 10))
        cons_mask: list[bool] = []
        cons_preds: list[int] = []
        cons_probs: list[list[float]] = []
        for s in smiles_list:
            res = p.predict(s, ensemble_n=ens_n)
            cons_mask.append(bool(res["consensus"]))
            cons_preds.append(LABEL_TO_ID[res["taste"]])
            cons_probs.append([res["probabilities"][lbl] for lbl in TASTE_LABELS])
        mask_arr = np.array(cons_mask, dtype=bool)
        if mask_arr.any():
            y_sub = y_true[mask_arr]
            p_sub = np.array(cons_preds)[mask_arr]
            prob_sub = np.array(cons_probs)[mask_arr]
            m["consensus_support"] = float(mask_arr.mean())
            m["consensus_accuracy"] = float(accuracy_score(y_sub, p_sub))
            m["consensus_macro_f1"] = float(f1_score(y_sub, p_sub, average="macro", zero_division=0))
            m["consensus_macro_auroc"] = _safe_macro_auroc(y_sub, prob_sub)
            extra_lines.append(
                f"\nConsensus voting (n={ens_n} SMILES, support={m['consensus_support']:.3f}): "
                f"acc={m['consensus_accuracy']:.4f}, macro_f1={m['consensus_macro_f1']:.4f}, "
                f"auroc={m['consensus_macro_auroc']:.4f}"
            )

    Path("metrics").mkdir(exist_ok=True)
    with open("metrics/eval.json", "w") as f:
        json.dump(m, f, indent=2)

    report = classification_report(
        test["label"],
        pred_labels,
        labels=TASTE_LABELS,
        digits=4,
        zero_division=0,
    )
    full_report = "\n".join([report] + _per_class_auroc_lines(y_true, probs, TASTE_LABELS) + extra_lines)
    Path("metrics/per_taste.txt").write_text(full_report)
    print(json.dumps(m, indent=2))
    print(full_report)


if __name__ == "__main__":
    main()
