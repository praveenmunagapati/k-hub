"""Stage 1: prepare data/prepared/{train,val,test}.csv with columns:
  smiles, standardized_smiles, label, source, is_multiclass

Sources (params.yaml -> data.source):
  sample          250 RDKit-validated molecules in data/sample_molecules.csv (CI / offline)
  fart            Official FartDB splits from fart-lab/fart (10,517 / 2,254 / 2,254)
  fart_sanitized  2026 Matters Arising cleaned dataset (JacksonBurns/zimmermann_et_al_matters_arising)
  fart_alt        FART authors' alternate standardization robustness dataset (14,810 / 2,237 test)
"""
import urllib.request
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

RAW = Path("data/raw")
OUT = Path("data/prepared")

FART_URLS = {
    "fart_train.csv": "https://raw.githubusercontent.com/fart-lab/fart/main/dataset/splits/fart_train.csv",
    "fart_val.csv": "https://raw.githubusercontent.com/fart-lab/fart/main/dataset/splits/fart_val.csv",
    "fart_test.csv": "https://raw.githubusercontent.com/fart-lab/fart/main/dataset/splits/fart_test.csv",
    "test_alternate_standardization.csv": (
        "https://raw.githubusercontent.com/fart-lab/fart/main/"
        "dataset_alternate_standardization/test_alternate_standardization.csv"
    ),
    "fart_alternate_standardization.csv": (
        "https://raw.githubusercontent.com/fart-lab/fart/main/"
        "dataset_alternate_standardization/fart_alternate_standardization.csv"
    ),
    "zimmermann_et_al_flavors_sanitized.csv": (
        "https://raw.githubusercontent.com/JacksonBurns/zimmermann_et_al_matters_arising/main/"
        "data/zimmermann_et_al_flavors_sanitized.csv"
    ),
}

KEEP_COLS = ["smiles", "standardized_smiles", "label", "source", "is_multiclass"]


def _fetch_csv(filename: str) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    dest = RAW / filename
    if not dest.exists():
        url = FART_URLS[filename]
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    return dest


def _normalize_fart_df(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "smiles": df["Canonicalized SMILES"].astype(str),
            "standardized_smiles": df["Standardized SMILES"].astype(str),
            "label": df["Canonicalized Taste"].astype(str).str.lower(),
            "source": df["Source"].astype(str) if "Source" in df.columns else "fart",
            "is_multiclass": df["is_multiclass"].astype(int) if "is_multiclass" in df.columns else 0,
        }
    )


def _stratified_three_way_split(
    df: pd.DataFrame, val_size: float, test_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_val, test = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["label"]
    )
    rel_val = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val, test_size=rel_val, random_state=seed, stratify=train_val["label"]
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def load_fart(use_alt_test: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = _normalize_fart_df(pd.read_csv(_fetch_csv("fart_train.csv")))
    val_df = _normalize_fart_df(pd.read_csv(_fetch_csv("fart_val.csv")))
    test_file = "test_alternate_standardization.csv" if use_alt_test else "fart_test.csv"
    test_df = _normalize_fart_df(pd.read_csv(_fetch_csv(test_file)))
    return train_df, val_df, test_df


def load_fart_sanitized(p: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(_fetch_csv("zimmermann_et_al_flavors_sanitized.csv"))
    # Already deduplicated on sanitized_inchi by Burns et al.; drop any residual exact SMILES dupes
    df = _normalize_fart_df(raw).drop_duplicates(subset=["smiles"]).reset_index(drop=True)
    return _stratified_three_way_split(df, p["val_size"], p["test_size"], p["seed"])


def load_fart_alt(p: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    all_df = pd.read_csv(_fetch_csv("fart_alternate_standardization.csv"))
    test_raw = pd.read_csv(_fetch_csv("test_alternate_standardization.csv"))
    test_inchikeys = set(test_raw["InChiKey"].astype(str))
    train_pool = all_df[~all_df["InChiKey"].astype(str).isin(test_inchikeys)].copy()
    train_norm = _normalize_fart_df(train_pool).drop_duplicates(subset=["smiles"]).reset_index(drop=True)
    test_norm = _normalize_fart_df(test_raw).reset_index(drop=True)
    rel_val = p["val_size"] / (1.0 - p["test_size"])
    train_df, val_df = train_test_split(
        train_norm, test_size=rel_val, random_state=p["seed"], stratify=train_norm["label"]
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_norm


def main():
    p = yaml.safe_load(open("params.yaml"))["data"]
    src = p["source"]
    if src == "fart":
        train, val, test = load_fart(use_alt_test=p.get("use_alt_test", False))
    elif src == "fart_sanitized":
        train, val, test = load_fart_sanitized(p)
    elif src == "fart_alt":
        train, val, test = load_fart_alt(p)
    else:
        df = pd.read_csv("data/sample_molecules.csv").drop_duplicates(subset=["smiles"]).reset_index(drop=True)
        train, val, test = _stratified_three_way_split(df, p["val_size"], p["test_size"], p["seed"])

    OUT.mkdir(parents=True, exist_ok=True)
    for split_name, split_df in [("train", train), ("val", val), ("test", test)]:
        split_df[KEEP_COLS].to_csv(OUT / f"{split_name}.csv", index=False)

    print(f"source={src} train={len(train)} val={len(val)} test={len(test)}")
    print("train class distribution:")
    print(train["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
