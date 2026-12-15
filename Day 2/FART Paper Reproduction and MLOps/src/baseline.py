"""Stage 2: tree-based baseline (1024-bit Morgan fingerprints + XGBoost or RandomForest).

Matches the FART paper Table 1 tree baselines (`Tree-Baseline-Models.ipynb`),
using true predicted probabilities for One-vs-Rest macro AUROC.
"""
import json
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

from src.features import LABEL_TO_ID, TASTE_LABELS, batch_morgan_fps
from src.tracking import setup_mlflow


def _safe_macro_auroc(y_true: np.ndarray, probs: np.ndarray) -> float:
    present = sorted(np.unique(y_true).tolist())
    if len(present) < 2:
        return 0.0
    if len(present) == probs.shape[1]:
        return float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    # Handle subsets where a rare class is absent from a split
    scores = []
    for c in present:
        y_bin = (y_true == c).astype(int)
        if y_bin.sum() > 0 and y_bin.sum() < len(y_bin):
            scores.append(roc_auc_score(y_bin, probs[:, c]))
    return float(np.mean(scores)) if scores else 0.0


def _fit_xgboost(X_tr, y_tr, X_val, y_val, bp: dict):
    if bp.get("tune", False):
        grid = {
            "n_estimators": [100, 150, 200],
            "max_depth": [3, 5, 10, 15],
            "learning_rate": [0.01, 0.1],
            "subsample": [0.6, 0.8, 1.0],
        }
        best_acc = -1.0
        best_cfg = {}
        for n_est in grid["n_estimators"]:
            for depth in grid["max_depth"]:
                for lr in grid["learning_rate"]:
                    for sub in grid["subsample"]:
                        clf = XGBClassifier(
                            n_estimators=n_est,
                            max_depth=depth,
                            learning_rate=lr,
                            subsample=sub,
                            objective="multi:softprob",
                            num_class=len(TASTE_LABELS),
                            eval_metric="mlogloss",
                            random_state=bp["seed"],
                            tree_method="hist",
                            n_jobs=-1,
                        )
                        clf.fit(X_tr, y_tr)
                        acc = accuracy_score(y_val, clf.predict(X_val))
                        if acc > best_acc:
                            best_acc = acc
                            best_cfg = {
                                "n_estimators": n_est,
                                "max_depth": depth,
                                "learning_rate": lr,
                                "subsample": sub,
                            }
    else:
        best_cfg = {
            "n_estimators": bp.get("n_estimators", 150),
            "max_depth": bp.get("max_depth", 10),
            "learning_rate": bp.get("learning_rate", 0.1),
            "subsample": bp.get("subsample", 0.8),
        }

    clf = XGBClassifier(
        **best_cfg,
        objective="multi:softprob",
        num_class=len(TASTE_LABELS),
        eval_metric="mlogloss",
        random_state=bp["seed"],
        tree_method="hist",
        n_jobs=-1,
    )
    clf.fit(X_tr, y_tr)
    return clf, best_cfg


def main():
    params = yaml.safe_load(open("params.yaml"))
    fp, bp = params["features"], params["baseline"]
    train = pd.read_csv("data/prepared/train.csv")
    val = pd.read_csv("data/prepared/val.csv")
    test = pd.read_csv("data/prepared/test.csv")

    col = "standardized_smiles" if fp.get("smiles_col") == "standardized" else "smiles"
    X_tr = batch_morgan_fps(train[col].tolist(), n_bits=fp["fp_bits"], radius=fp["fp_radius"])
    X_val = batch_morgan_fps(val[col].tolist(), n_bits=fp["fp_bits"], radius=fp["fp_radius"])
    X_te = batch_morgan_fps(test[col].tolist(), n_bits=fp["fp_bits"], radius=fp["fp_radius"])

    y_tr = np.array([LABEL_TO_ID[x] for x in train["label"]])
    y_val = np.array([LABEL_TO_ID[x] for x in val["label"]])
    y_te = np.array([LABEL_TO_ID[x] for x in test["label"]])

    setup_mlflow()
    model_kind = bp.get("model", "xgboost")
    with mlflow.start_run(run_name=f"baseline-{model_kind}-morgan"):
        t0 = time.time()
        if model_kind == "random_forest":
            best_cfg = {"n_estimators": bp.get("n_estimators", 150), "max_depth": bp.get("max_depth", 15)}
            clf = RandomForestClassifier(
                **best_cfg, class_weight="balanced", random_state=bp["seed"], n_jobs=-1
            )
            clf.fit(X_tr, y_tr)
        else:
            clf, best_cfg = _fit_xgboost(X_tr, y_tr, X_val, y_val, bp)

        probs = clf.predict_proba(X_te)
        pred = probs.argmax(axis=1)
        m = {
            "accuracy": float(accuracy_score(y_te, pred)),
            "macro_f1": float(f1_score(y_te, pred, average="macro", zero_division=0)),
            "macro_precision": float(precision_score(y_te, pred, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y_te, pred, average="macro", zero_division=0)),
            "macro_auroc": _safe_macro_auroc(y_te, probs),
            "train_seconds": float(time.time() - t0),
        }
        mlflow.log_params(
            {
                "model": f"{model_kind}+morgan_fp",
                "data_source": params["data"]["source"],
                "fp_bits": fp["fp_bits"],
                "fp_radius": fp["fp_radius"],
                **best_cfg,
            }
        )
        mlflow.log_metrics(m)

    Path("metrics").mkdir(exist_ok=True)
    with open("metrics/baseline.json", "w") as f:
        json.dump(m, f, indent=2)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
