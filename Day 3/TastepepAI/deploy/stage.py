"""Stage the @champion TastePepAI ONNX bundle + serving code for Docker / Render / HF Spaces.

Only models that passed `src/gate.py` carry the @champion alias in MLflow.
Automatically quantizes any ONNX file exceeding 95 MB so bundles stay GitHub- and Render-safe.
"""
import json
import os
import shutil
import stat
from pathlib import Path

import mlflow
from onnxruntime.quantization import QuantType, quantize_dynamic

from src.tracking import setup_mlflow

SERVE_SRC = ["__init__.py", "features.py", "predictor.py"]
MODEL_NAME = "tastepepai-platform"
GITHUB_SAFE_BYTES = 95 * 1024 * 1024


def _ensure_github_safe_onnx(serving_dir: Path) -> None:
    for onnx_path in serving_dir.rglob("*.onnx"):
        if onnx_path.stat().st_size > GITHUB_SAFE_BYTES:
            tmp_fp32 = onnx_path.with_suffix(".fp32.onnx")
            onnx_path.replace(tmp_fp32)
            quantize_dynamic(str(tmp_fp32), str(onnx_path), weight_type=QuantType.QInt8)
            tmp_fp32.unlink(missing_ok=True)
            cfg_path = serving_dir / "config.json"
            if cfg_path.exists():
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                cfg["quantized_oversize_onnx"] = True
                cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def _force_rmtree(path: Path) -> None:
    def _onexc(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)

    shutil.rmtree(path, onexc=_onexc)


def stage(dest: Path, alias: str = "champion") -> Path:
    setup_mlflow()
    if dest.exists():
        _force_rmtree(dest)
    (dest / "src").mkdir(parents=True)

    local = Path(mlflow.artifacts.download_artifacts(f"models:/{MODEL_NAME}@{alias}"))
    if (local / "artifacts" / "serving").exists():
        src_models = local / "artifacts" / "serving"
    elif (local / "artifacts" / "models").exists():
        src_models = local / "artifacts" / "models"
    else:
        src_models = local / "artifacts"
    shutil.copytree(src_models, dest / "models" / "serving")
    _ensure_github_safe_onnx(dest / "models" / "serving")

    for f in SERVE_SRC:
        shutil.copy(Path("src") / f, dest / "src" / f)
    shutil.copytree("app", dest / "app", ignore=shutil.ignore_patterns("__pycache__"))
    for f in ["Dockerfile", "requirements-serve.txt"]:
        shutil.copy(f, dest / f)
    return dest
