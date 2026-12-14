"""Wrap the trained model as an MLflow pyfunc so the registry can hold it and
anyone can load it with mlflow.pyfunc.load_model("models:/ticket-router@champion")."""
import mlflow.pyfunc


class TicketRouterModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from src.predictor import Predictor

        self.predictor = Predictor(context.artifacts["model_dir"])

    def predict(self, context, model_input, params=None):
        texts = model_input["text"].tolist() if hasattr(model_input, "columns") else list(model_input)
        return [self.predictor.predict(t)["queue"] for t in texts]
