"""Wrap the trained FART ONNX model as an MLflow pyfunc for the Model Registry.

Anyone can load the promoted model with:
    mlflow.pyfunc.load_model("models:/fart-taste-predictor@champion")
"""
import mlflow.pyfunc


class FartTasteModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from src.predictor import Predictor

        self.predictor = Predictor(context.artifacts["model_dir"])

    def predict(self, context, model_input, params=None):
        if hasattr(model_input, "columns"):
            col = "smiles" if "smiles" in model_input.columns else model_input.columns[0]
            smiles_list = model_input[col].tolist()
        else:
            smiles_list = list(model_input)
        return [self.predictor.predict(s)["taste"] for s in smiles_list]
