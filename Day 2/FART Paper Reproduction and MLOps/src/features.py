"""Molecular featurization & SMILES augmentation utilities for FART.

Provides:
  * canonicalize_smiles: RDKit validation and canonicalization.
  * randomize_smiles: non-canonical SMILES enumeration without duplicates (FART augmented).
  * augment_dataframe: expands a prepared dataframe with up to N random SMILES per molecule.
  * smiles_to_morgan_fp / batch_morgan_fps: 1024-bit Morgan fingerprints (radius 2) for baselines.
  * molecule_stats: non-sensitive structural telemetry (length, atom count, molecular weight) for drift monitoring.
"""
import random

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

TASTE_LABELS = ["bitter", "sour", "sweet", "umami", "undefined"]
LABEL_TO_ID = {label: i for i, label in enumerate(TASTE_LABELS)}
ID_TO_LABEL = {i: label for i, label in enumerate(TASTE_LABELS)}


def canonicalize_smiles(smiles: str) -> str | None:
    """Validate and return RDKit canonical SMILES, or None if invalid/empty."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def randomize_smiles(smiles: str, n: int = 10, seed: int | None = None) -> list[str]:
    """Generate up to `n` unique random (non-canonical) SMILES representations for a molecule.

    Follows FART_Models.ipynb (originally from volkamerlab/maxsmi): generates candidate
    random SMILES via RDKit `doRandom=True`, deduplicates while preserving order, and always
    returns at least the canonical SMILES for single-atom / symmetric small molecules.
    """
    mol = Chem.MolFromSmiles(smiles.strip()) if isinstance(smiles, str) else None
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    if n <= 0:
        return [Chem.MolToSmiles(mol, canonical=True)]

    if seed is not None:
        random.seed(seed)
    # Oversample slightly to find up to `n` unique variants for small molecules
    attempts = max(n * 2, n)
    seen: dict[str, None] = {}
    for _ in range(attempts):
        variant = Chem.MolToSmiles(mol, canonical=False, doRandom=True)
        seen.setdefault(variant, None)
        if len(seen) >= n:
            break
    if not seen:
        seen[Chem.MolToSmiles(mol, canonical=True)] = None
    return list(seen.keys())[:n]


def augment_dataframe(
    df: pd.DataFrame,
    factor: int = 10,
    smiles_col: str = "smiles",
    seed: int = 42,
) -> pd.DataFrame:
    """Expand each molecule into up to `factor` unique random SMILES, preserving all metadata columns.

    Fixes the original FART_Models.ipynb Cell 5 bug where looping over taste categories
    inadvertently duplicated non-matching rows multiple times.
    """
    rng = random.Random(seed)
    rows: list[dict] = []
    for row in df.to_dict(orient="records"):
        smi = str(row[smiles_col])
        variants = randomize_smiles(smi, n=factor, seed=rng.randint(0, 2**31 - 1))
        for v in variants:
            new_row = dict(row)
            new_row["input_smiles"] = v
            rows.append(new_row)
    return pd.DataFrame(rows)


def smiles_to_morgan_fp(smiles: str, n_bits: int = 1024, radius: int = 2) -> np.ndarray:
    """Convert one SMILES string into a binary Morgan fingerprint numpy array."""
    mol = Chem.MolFromSmiles(smiles.strip()) if isinstance(smiles, str) else None
    if mol is None:
        return np.zeros(n_bits, dtype=np.float32)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return gen.GetFingerprintAsNumPy(mol).astype(np.float32)


def batch_morgan_fps(smiles_list: list[str], n_bits: int = 1024, radius: int = 2) -> np.ndarray:
    """Convert a list of SMILES strings into a 2-D float32 array of Morgan fingerprints."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi).strip())
        if mol is not None:
            out[i] = gen.GetFingerprintAsNumPy(mol)
    return out


def molecule_stats(smiles: str) -> dict[str, float | int]:
    """Extract structural telemetry (no sensitive customer data) for drift monitoring."""
    smi = str(smiles).strip()
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return {"smiles_length": len(smi), "atom_count": 0, "mol_weight": 0.0}
    return {
        "smiles_length": len(smi),
        "atom_count": int(mol.GetNumAtoms()),
        "mol_weight": round(float(Descriptors.MolWt(mol)), 2),
    }
