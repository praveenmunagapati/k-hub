import os

import mlflow

EXPERIMENT = "tastepepai-platform"


def setup_mlflow():
    """Configure local SQLite MLflow tracking URI and experiment."""
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT)
