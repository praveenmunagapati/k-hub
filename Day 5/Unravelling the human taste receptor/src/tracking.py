import os

import mlflow

EXPERIMENT = "ticket-router"


def setup_mlflow():
    # A local SQLite file keeps runs AND the model registry with no server to run.
    # Point MLFLOW_TRACKING_URI at a shared server (e.g. http://mentor-pc:5000) to pool team runs.
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT)
