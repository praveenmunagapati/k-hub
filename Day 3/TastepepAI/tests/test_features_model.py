import ast
from pathlib import Path

import numpy as np
import torch

from src.features import (
    MODEL_FEATURE_MAP,
    cluster_sequences_nw,
    compute_model_feature_matrix,
    decode_vae_probs,
    encode_vae_sequences,
    nw_similarity,
    parse_taste_patterns,
    partition_taste_peptides,
    peptide_physchem,
    peptide_stats,
    validate_peptide,
    validate_taste_pattern,
)
from src.model import LAVAE, lavae_loss


def test_validate_peptide_standard_and_invalid():
    assert validate_peptide(" akdekel ") == "AKDEKEL"
    assert validate_peptide("VAEDLL", max_len=14) == "VAEDLL"
    assert validate_peptide("") is None
    assert validate_peptide("AKDXKEL") is None
    assert validate_peptide("A" * 26, max_len=25) is None


def test_taste_pattern_parsing_and_bilateral_partitioning():
    assert validate_taste_pattern(">X10xx") == "x10xx"
    assert validate_taste_pattern("12345") is None
    patterns = parse_taste_patterns("x10xx,xx01x,xx0x1")
    assert patterns == ["x10xx", "xx01x", "xx0x1"]

    records = [
        ("x1xxx", "VAEDLL"),   # sweet (matches x10xx)
        ("xx1xx", "RGPGPIIV"), # bitter (avoided -> negative)
        ("xxxx1", "ESPERPFL"), # umami (matches xx0x1)
        ("xx1x1", "GEG"),      # bitter + umami (has bitter=1 -> negative)
    ]
    pos, neg = partition_taste_peptides(records, patterns)
    assert pos == ["VAEDLL", "ESPERPFL"]
    assert neg == ["RGPGPIIV", "GEG"]


def test_vae_encode_decode_roundtrip():
    seqs = ["AKDEKEL", "VAEDLL", "GEG"]
    oh = encode_vae_sequences(seqs)
    assert oh.shape == (3, 14, 21)
    assert np.allclose(oh.sum(axis=-1), 1.0)
    decoded = decode_vae_probs(oh, min_len=2)
    assert decoded == seqs


def test_speptoxpred_feature_shapes():
    seqs = ["AKDEKEL", "KWKLFKKIGAVLKVL"]
    expected_dims = {"rf": 941, "lgb": 1568, "xgb": 1486, "knn": 1931, "lr": 8000}
    for name, dim in expected_dims.items():
        assert name in MODEL_FEATURE_MAP
        mat = compute_model_feature_matrix(seqs, name)
        assert mat.shape == (2, dim)
        assert np.isfinite(mat).all()


def test_nw_similarity_and_clustering():
    assert nw_similarity("AKDEKEL", "AKDEKEL") == 100.0
    assert nw_similarity("AKDEKEL", "WWWWWWW") < 50.0
    cands = [
        {"sequence": "AKDEKEL", "vae_confidence": 0.9},
        {"sequence": "AKDEKEV", "vae_confidence": 0.8},
        {"sequence": "WWWWWW", "vae_confidence": 0.7},
    ]
    reps = cluster_sequences_nw(cands, threshold=70.0)
    assert len(reps) == 2


def test_physchem_and_stats():
    props = peptide_physchem("AKDEKEL")
    assert props["length"] == 7
    assert props["molecular_weight"] > 700
    assert "aliphatic_index" in props
    assert "hydrophobic_moment" in props
    st = peptide_stats("AKDEKEL")
    assert set(st) == {"seq_length", "molecular_weight", "charge_at_ph7", "gravy"}


def test_lavae_forward_and_loss():
    x = torch.tensor(encode_vae_sequences(["AKDEKEL", "VAEDLL"]), dtype=torch.float32)
    vae = LAVAE()
    recon, zm, zlv = vae(x)
    assert recon.shape == (2, 14, 21)
    assert zm.shape == (2, 2000)
    assert zlv.shape == (2, 2000)
    tot, rec, kl = lavae_loss(x, recon, zm, zlv)
    assert torch.isfinite(tot) and tot.item() > 0


def test_serving_modules_have_no_heavy_top_level_imports():
    forbidden = {
        "pandas",
        "torch",
        "transformers",
        "xgboost",
        "lightgbm",
        "mlflow",
        "dvc",
        "evidently",
        "sklearn",
    }
    for path in ["src/features.py", "src/predictor.py", "app/main.py"]:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
        top_imports = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        assert not (top_imports & forbidden), f"{path} imports {top_imports & forbidden} at top level"
