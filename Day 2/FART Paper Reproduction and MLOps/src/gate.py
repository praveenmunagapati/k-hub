"""Stage 5: release gate + MLflow Model Registry promotion.

A model reaches @champion only if it clears:
  1. accuracy >= gate.min_accuracy
  2. macro_f1 >= gate.min_macro_f1
  3. accuracy >= baseline_accuracy - gate.max_gap_to_baseline

On failure the script exits 1, failing `dvc repro` and CI.
"""
import json
import sys

import mlflow
import yaml
from mlflow import MlflowClient

from src.tracking import setup_mlflow

MODEL_NAME = "fart-taste-predictor"


def main():
    gate = yaml.safe_load(open("params.yaml"))["gate"]
    ev = json.load(open("metrics/eval.json"))
    base = json.load(open("metrics/baseline.json"))
    cfg = json.load(open("models/serving/config.json"))

    checks = {
        f"accuracy {ev['accuracy']:.3f} >= floor {gate['min_accuracy']}": ev["accuracy"] >= gate["min_accuracy"],
        f"macro_f1 {ev['macro_f1']:.3f} >= floor {gate['min_macro_f1']}": ev["macro_f1"] >= gate["min_macro_f1"],
        f"accuracy {ev['accuracy']:.3f} >= baseline {base['accuracy']:.3f} - {gate['max_gap_to_baseline']}": (
            ev["accuracy"] >= base["accuracy"] - gate["max_gap_to_baseline"]
        ),
    }
    for name, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + name)
    passed = all(checks.values())
    with open("metrics/gate.json", "w") as f:
        json.dump({"passed": passed, "checks": checks}, f, indent=2)
    if not passed:
        sys.exit(1)

    if gate.get("register", True):
        setup_mlflow()
        run_id = cfg["mlflow_run_id"]
        eval_metrics = {f"eval_{k}": float(v) for k, v in ev.items() if isinstance(v, (int, float))}
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(eval_metrics)
        mv = mlflow.register_model(cfg["mlflow_model_uri"], MODEL_NAME)
        MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", mv.version)
        print(f"registered {MODEL_NAME} v{mv.version} as @champion")


if __name__ == "__main__":
    main()
