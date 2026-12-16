"""Stage 1: prepare TastePepAI datasets into `data/prepared/`.

Sources (`params.yaml -> data.source`):
  tastepepai  Official TastePepAI datasets from `leleshidawang/TastePepAI` (1,131 taste peptides
              <= 14 AA + 2,538 toxic + 2,538 non-toxic peptides <= 25 AA + 332 generated test peptides).
  sample      Fast stratified subset for CI/offline verification.
"""
import urllib.request
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.features import TASTE_ORDER, TOX_MAX_LEN, VAE_MAX_LEN, read_fasta, validate_peptide

RAW = Path("data/raw")
OUT = Path("data/prepared")

UPSTREAM_URLS = {
    "Input_taste_peptides.fasta": (
        "https://raw.githubusercontent.com/leleshidawang/TastePepAI/main/Input_taste_peptides.fasta"
    ),
    "pos_train.fasta": (
        "https://raw.githubusercontent.com/leleshidawang/TastePepAI/main/TasToxPred/dataset/pos_train.fasta"
    ),
    "neg_train.fasta": (
        "https://raw.githubusercontent.com/leleshidawang/TastePepAI/main/TasToxPred/dataset/neg_train.fasta"
    ),
    "all_test.fasta": (
        "https://raw.githubusercontent.com/leleshidawang/TastePepAI/main/TasToxPred/dataset/all_test.fasta"
    ),
}


def _fetch_fasta(filename: str) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    dest = RAW / filename
    if not dest.exists():
        url = UPSTREAM_URLS[filename]
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    return dest


def load_taste_peptides() -> pd.DataFrame:
    records = read_fasta(_fetch_fasta("Input_taste_peptides.fasta"))
    rows = []
    for code, seq in records:
        clean = validate_peptide(seq, max_len=VAE_MAX_LEN, min_len=1)
        if clean is None or len(code) != 5:
            continue
        row = {
            "taste_code": code,
            "sequence": clean,
            "length": len(clean),
        }
        for i, taste_name in enumerate(TASTE_ORDER):
            row[taste_name] = 1 if code[i] == "1" else 0
        rows.append(row)
    return pd.DataFrame(rows)


def load_toxicity_peptides() -> pd.DataFrame:
    pos_records = read_fasta(_fetch_fasta("pos_train.fasta"))
    neg_records = read_fasta(_fetch_fasta("neg_train.fasta"))
    rows = []
    for label, records in [(1, pos_records), (0, neg_records)]:
        for rec_id, seq in records:
            clean = validate_peptide(seq, max_len=TOX_MAX_LEN, min_len=1)
            if clean is None:
                continue
            rows.append(
                {
                    "id": rec_id,
                    "sequence": clean,
                    "length": len(clean),
                    "label": label,
                }
            )
    return pd.DataFrame(rows)


def load_candidate_test() -> pd.DataFrame:
    records = read_fasta(_fetch_fasta("all_test.fasta"))
    rows = []
    for rec_id, seq in records:
        clean = validate_peptide(seq, max_len=TOX_MAX_LEN, min_len=1)
        if clean is not None:
            rows.append({"id": rec_id, "sequence": clean, "length": len(clean)})
    return pd.DataFrame(rows)


def _stratified_split(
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


def main():
    p = yaml.safe_load(open("params.yaml"))["data"]
    src = p["source"]
    seed = int(p.get("seed", 42))

    taste_df = load_taste_peptides()
    tox_df = load_toxicity_peptides()
    cand_df = load_candidate_test()

    if src == "sample":
        n_taste = min(int(p.get("sample_taste_n", 240)), len(taste_df))
        n_tox_per_class = min(int(p.get("sample_tox_per_class", 200)), len(tox_df) // 2)
        taste_df = taste_df.sample(n=n_taste, random_state=seed).reset_index(drop=True)
        tox_pos = tox_df[tox_df["label"] == 1].sample(n=n_tox_per_class, random_state=seed)
        tox_neg = tox_df[tox_df["label"] == 0].sample(n=n_tox_per_class, random_state=seed)
        tox_df = pd.concat([tox_pos, tox_neg], ignore_index=True).sample(frac=1.0, random_state=seed)
        cand_df = cand_df.head(50).reset_index(drop=True)

    tox_train, tox_val, tox_test = _stratified_split(
        tox_df,
        val_size=float(p.get("val_size", 0.10)),
        test_size=float(p.get("test_size", 0.10)),
        seed=seed,
    )

    OUT.mkdir(parents=True, exist_ok=True)
    taste_df.to_csv(OUT / "taste_peptides.csv", index=False)
    tox_train.to_csv(OUT / "tox_train.csv", index=False)
    tox_val.to_csv(OUT / "tox_val.csv", index=False)
    tox_test.to_csv(OUT / "tox_test.csv", index=False)
    cand_df.to_csv(OUT / "all_test.csv", index=False)

    print(
        f"source={src} taste={len(taste_df)} tox_train={len(tox_train)} "
        f"tox_val={len(tox_val)} tox_test={len(tox_test)} candidates={len(cand_df)}"
    )


if __name__ == "__main__":
    main()
