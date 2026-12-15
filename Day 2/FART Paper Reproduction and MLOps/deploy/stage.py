"""Stage the @champion FART ONNX model + serving code into one folder any Docker host can build.

Only models that passed the release gate hold the @champion alias in MLflow.
"""
import shutil
from pathlib import Path

import mlflow

from src.tracking import setup_mlflow

SERVE_SRC = ["__init__.py", "features.py", "predictor.py"]
MODEL_NAME = "fart-taste-predictor"


def stage(dest: Path, alias: str = "champion") -> Path:
    setup_mlflow()
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "src").mkdir(parents=True)

    local = Path(mlflow.artifacts.download_artifacts(f"models:/{MODEL_NAME}@{alias}"))
    if (local / "artifacts" / "serving").exists():
        src_models = local / "artifacts" / "serving"
    elif (local / "artifacts" / "models").exists():
        src_models = local / "artifacts" / "models"
    else:
        src_models = local / "artifacts"
    shutil.copytree(src_models, dest / "models" / "serving")

    for f in SERVE_SRC:
        shutil.copy(Path("src") / f, dest / "src" / f)
    shutil.copytree("app", dest / "app", ignore=shutil.ignore_patterns("__pycache__"))
    for f in ["Dockerfile", "requirements-serve.txt"]:
        shutil.copy(f, dest / f)
    return dest
