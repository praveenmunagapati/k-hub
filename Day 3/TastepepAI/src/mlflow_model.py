"""Wrap the trained TastePepAI ONNX platform as an MLflow pyfunc for the Model Registry.

Load the promoted model with:
    mlflow.pyfunc.load_model("models:/tastepepai-platform@champion")
"""
import mlflow.pyfunc


class TastePepAIModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from src.predictor import Predictor

        self.predictor = Predictor(context.artifacts["model_dir"])

    def predict(self, context, model_input, params=None):
        if hasattr(model_input, "columns"):
            col = "sequence" if "sequence" in model_input.columns else model_input.columns[0]
            sequences = model_input[col].tolist()
        else:
            sequences = list(model_input)
        return [self.predictor.predict_toxicity(s)["toxicity_status"] for s in sequences]
