"""Stage 2: single-model baselines for SpepToxPred (Paper Fig 4A comparison).

Evaluates individual classifiers (`rf`, `lgb`, `xgb`, `knn`, `lr`) with their exact
paper feature sets + RF feature selection on `data/prepared/tox_{train,test}.csv`,
logs comparison to MLflow, and records the primary baseline in `metrics/baseline.json`.
"""
import json
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.model import train_tox_component
from src.tracking import setup_mlflow


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    auroc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) == 2 else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, preds)),
        "auroc": auroc,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def main():
    params = yaml.safe_load(open("params.yaml"))
    bp = params["baseline"]
    seed = int(bp.get("seed", 42))
    primary = str(bp.get("model", "rf"))
    candidates = list(bp.get("compare_models", [primary]))
    if primary not in candidates:
        candidates.insert(0, primary)

    train_df = pd.read_csv("data/prepared/tox_train.csv")
    test_df = pd.read_csv("data/prepared/tox_test.csv")
    train_seqs = train_df["sequence"].astype(str).tolist()
    test_seqs = test_df["sequence"].astype(str).tolist()
    y_train = train_df["label"].to_numpy(dtype=int)
    y_test = test_df["label"].to_numpy(dtype=int)

    from src.features import compute_model_feature_matrix

    setup_mlflow()
    results: dict[str, dict] = {}
    for model_name in candidates:
        with mlflow.start_run(run_name=f"baseline-{model_name}"):
            t0 = time.time()
            pipe, sel_idx = train_tox_component(
                train_seqs,
                y_train,
                model_name=model_name,
                seed=seed,
                selector_estimators=int(bp.get("selector_estimators", 100)),
            )
            X_test = compute_model_feature_matrix(test_seqs, model_name)[:, sel_idx]
            probs = pipe.predict_proba(X_test)[:, 1]
            m = compute_binary_metrics(y_test, probs)
            m["train_seconds"] = float(time.time() - t0)
            m["n_features"] = len(sel_idx)
            mlflow.log_params(
                {
                    "model": model_name,
                    "data_source": params["data"]["source"],
                    "n_features": len(sel_idx),
                    "n_train": len(train_seqs),
                    "n_test": len(test_seqs),
                }
            )
            mlflow.log_metrics({k: float(v) for k, v in m.items() if isinstance(v, (int, float))})
            results[model_name] = m

    primary_metrics = dict(results[primary])
    primary_metrics["model"] = primary
    primary_metrics["all_baselines"] = results

    Path("metrics").mkdir(exist_ok=True)
    with open("metrics/baseline.json", "w", encoding="utf-8") as f:
        json.dump(primary_metrics, f, indent=2)
    print(json.dumps(primary_metrics, indent=2))


if __name__ == "__main__":
    main()
