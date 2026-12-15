import numpy as np
import pandas as pd
import pytest

from src.features import (
    TASTE_LABELS,
    augment_dataframe,
    batch_morgan_fps,
    canonicalize_smiles,
    molecule_stats,
    randomize_smiles,
    smiles_to_morgan_fp,
)
from src.model import compute_balanced_class_weights


def test_canonicalize_smiles_normalizes_equivalent_forms():
    assert canonicalize_smiles("OCC") == "CCO"
    assert canonicalize_smiles("C(O)C") == "CCO"


def test_invalid_smiles_returns_none():
    assert canonicalize_smiles("") is None
    assert canonicalize_smiles("not_a_smiles_123") is None
    assert canonicalize_smiles("C(C") is None


def test_randomize_smiles_produces_valid_unique_variants():
    caffeine = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
    variants = randomize_smiles(caffeine, n=8, seed=42)
    assert 2 <= len(variants) <= 8
    assert len(set(variants)) == len(variants)
    expected = canonicalize_smiles(caffeine)
    assert all(canonicalize_smiles(v) == expected for v in variants)


def test_randomize_smiles_rejects_invalid():
    with pytest.raises(ValueError):
        randomize_smiles("invalid_molecule")


def test_augment_dataframe_no_extra_duplication_bug():
    df = pd.DataFrame(
        {
            "smiles": ["Cn1cnc2c1c(=O)n(C)c(=O)n2C", "OC(=O)CC(O)(CC(=O)O)C(=O)O"],
            "label": ["bitter", "sour"],
        }
    )
    aug = augment_dataframe(df, factor=5, smiles_col="smiles", seed=42)
    # Must generate at most 5 variants per row (fixes FART_Models.ipynb 4x loop duplication bug)
    assert len(aug) <= 10
    assert set(aug["label"]) == {"bitter", "sour"}
    assert "input_smiles" in aug.columns


def test_morgan_fingerprint_shape_and_determinism():
    fp1 = smiles_to_morgan_fp("CCO", n_bits=1024, radius=2)
    fp2 = smiles_to_morgan_fp("OCC", n_bits=1024, radius=2)
    assert fp1.shape == (1024,)
    assert np.array_equal(fp1, fp2)
    assert smiles_to_morgan_fp("bad_smiles").sum() == 0.0
    batch = batch_morgan_fps(["CCO", "CC(=O)O"], n_bits=1024, radius=2)
    assert batch.shape == (2, 1024)


def test_molecule_stats_telemetry():
    stats = molecule_stats("Cn1cnc2c1c(=O)n(C)c(=O)n2C")
    assert stats["atom_count"] == 14
    assert 194.0 < stats["mol_weight"] < 195.0
    assert stats["smiles_length"] > 0


def test_balanced_class_weights():
    # Minority class 3 (umami) must receive a strictly higher weight than majority class 2 (sweet)
    labels = [2, 2, 2, 2, 2, 0, 1, 3, 4]
    w = compute_balanced_class_weights(labels, num_classes=len(TASTE_LABELS))
    assert w.shape == (5,)
    assert w[3] > w[2]
