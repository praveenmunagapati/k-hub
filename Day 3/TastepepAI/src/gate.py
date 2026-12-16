"""Stage 5: release gate + MLflow Model Registry promotion for TastePepAI."""
import json
import sys

import mlflow
import yaml
from mlflow import MlflowClient

from src.tracking import setup_mlflow

MODEL_NAME = "tastepepai-platform"


def main():
    gate = yaml.safe_load(open("params.yaml"))["gate"]
    ev = json.load(open("metrics/eval.json"))
    base = json.load(open("metrics/baseline.json"))
    cfg = json.load(open("models/serving/config.json"))

    checks = {
        f"tox_mcc {ev['tox_mcc']:.3f} >= floor {gate['min_tox_mcc']}": (
            ev["tox_mcc"] >= gate["min_tox_mcc"]
        ),
        f"tox_accuracy {ev['tox_accuracy']:.3f} >= floor {gate['min_tox_accuracy']}": (
            ev["tox_accuracy"] >= gate["min_tox_accuracy"]
        ),
        f"tox_mcc {ev['tox_mcc']:.3f} >= baseline {base['mcc']:.3f} - {gate['max_gap_to_baseline']}": (
            ev["tox_mcc"] >= base["mcc"] - gate["max_gap_to_baseline"]
        ),
        f"vae_validity {ev['vae_validity']:.3f} >= floor {gate['min_vae_validity']}": (
            ev["vae_validity"] >= gate["min_vae_validity"]
        ),
        f"vae_nontoxic_rate {ev['vae_nontoxic_rate']:.3f} >= floor {gate['min_nontoxic_rate']}": (
            ev["vae_nontoxic_rate"] >= gate["min_nontoxic_rate"]
        ),
    }

    for name, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + name)
    passed = all(checks.values())
    with open("metrics/gate.json", "w", encoding="utf-8") as f:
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
