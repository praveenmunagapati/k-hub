"""Peptide validation, sequence encodings, clustering, and physicochemical descriptors for TastePepAI.

Implements the paper pipeline (`paper/journal.pcbi.1013602.pdf`):
  * 5-digit interactive taste pattern matching (`>abcde` for Sour, Sweet, Bitter, Salty, Umami).
  * One-hot `(14, 21)` sequence encoding/decoding for LA-VAE (`XACDEFGHIKLMNPQRSTVWY`).
  * All 20 sequence descriptors for SpepToxPred (`<= 25 AA`) matching `03-TasToxPred.py` & Fig 4A.
  * Needleman-Wunsch (`>= 70%`) similarity graph clustering for representative peptide selection.
  * Physicochemical analysis (BioPython ProteinAnalysis + aliphatic index, charge density,
    hydrophobic ratio, Eisenberg hydrophobic moment) and non-sensitive telemetry for drift checks.

Kept free of heavy top-level ML framework imports (`torch`, `pandas`, `sklearn`, `xgboost`,
`lightgbm`, `mlflow`, `dvc`, `evidently`) so serving containers stay lightweight.
"""
import math
from collections import Counter, deque
from pathlib import Path

import numpy as np

STANDARD_AAS = "ACDEFGHIKLMNPQRSTVWY"
STANDARD_AA_SET = set(STANDARD_AAS)
AA_TO_IDX = {aa: i for i, aa in enumerate(STANDARD_AAS)}

VAE_ALPHABET = "XACDEFGHIKLMNPQRSTVWY"
VAE_AA_TO_INT = {aa: i for i, aa in enumerate(VAE_ALPHABET)}
INT_TO_VAE_AA = {i: aa for i, aa in enumerate(VAE_ALPHABET)}

VAE_MAX_LEN = 14
VAE_NUM_TOKENS = len(VAE_ALPHABET)  # 21 -> 14 * 21 = 294
TOX_MAX_LEN = 25

TASTE_ORDER = ["sour", "sweet", "bitter", "salty", "umami"]
TOX_LABELS = ["non-toxic", "toxic"]

# Precomputed dipeptide and tripeptide vocabulary lookup maps for fast vectorized encoding.
_DIPEPTIDE_TO_IDX = {
    a + b: i * 20 + j for i, a in enumerate(STANDARD_AAS) for j, b in enumerate(STANDARD_AAS)
}
_TRIPEPTIDE_TO_IDX = {
    a + b + c: (i * 400) + (j * 20) + k
    for i, a in enumerate(STANDARD_AAS)
    for j, b in enumerate(STANDARD_AAS)
    for k, c in enumerate(STANDARD_AAS)
}

_GAAC_GROUPS = ("AVLIMC", "FWYH", "STNQ", "KR", "DE", "GP")
_GAAC_MAP = {aa: idx for idx, g in enumerate(_GAAC_GROUPS) for aa in g}

_CTRIAD_GROUPS = ("AGV", "ILFP", "YMTS", "HNQW", "RK", "DE", "C")
_CTRIAD_MAP = {aa: idx for idx, g in enumerate(_CTRIAD_GROUPS) for aa in g}

_CTD_GROUPS = ("RKEDQN", "GASTPHS", "CVLIMFW", "Y")
_CTD_MAP = {aa: idx + 1 for idx, g in enumerate(_CTD_GROUPS) for aa in g}
_CTDT_TRANSITIONS = ((1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4))

_GTPC_GROUPS = ("IVLM", "FYW", "ASTNQ", "RKH", "DE", "GP", "C")
_GTPC_MAP = {aa: idx for idx, g in enumerate(_GTPC_GROUPS) for aa in g}

_Z_SCALES = {
    "A": (-0.591, -1.302, -0.733),
    "R": (1.538, 1.502, -0.055),
    "N": (0.945, 0.828, 1.299),
    "D": (1.050, 0.302, -0.259),
    "C": (-1.343, 0.465, -0.862),
    "Q": (0.931, 1.169, -0.503),
    "E": (1.357, -1.453, 1.477),
    "G": (-0.384, 1.652, 1.330),
    "H": (0.336, -0.417, -1.673),
    "I": (-1.239, -0.547, 0.393),
    "L": (-1.019, -0.987, -0.663),
    "K": (1.831, -0.561, 0.533),
    "M": (-0.663, -1.524, 2.219),
    "F": (-1.006, -0.590, 1.891),
    "P": (0.189, 2.081, -1.628),
    "S": (-0.228, 1.399, -4.760),
    "T": (-0.032, 0.326, 2.213),
    "W": (-0.595, 0.009, 0.672),
    "Y": (0.260, 0.830, 3.097),
    "V": (-1.337, -0.279, -0.544),
}

_PAAC_H1 = {
    "A": 0.62, "R": -2.53, "N": -0.78, "D": -0.90, "C": 0.29,
    "Q": -0.85, "E": -0.74, "G": 0.48, "H": -0.40, "I": 1.38,
    "L": 1.06, "K": -1.50, "M": 0.64, "F": 1.19, "P": 0.12,
    "S": -0.18, "T": -0.05, "W": 0.81, "Y": 0.26, "V": 1.08,
}
_PAAC_H2 = {
    "A": -0.5, "R": 3.0, "N": 0.2, "D": 3.0, "C": -1.0,
    "Q": 0.2, "E": 3.0, "G": 0.0, "H": -0.5, "I": -1.8,
    "L": -1.8, "K": 3.0, "M": -1.3, "F": -2.5, "P": 0.0,
    "S": 0.3, "T": -0.4, "W": -3.4, "Y": -2.3, "V": -1.5,
}
_APAAC_M = {
    "A": 15, "R": 101, "N": 58, "D": 59, "C": 47,
    "Q": 72, "E": 73, "G": 1, "H": 82, "I": 57,
    "L": 57, "K": 73, "M": 75, "F": 91, "P": 42,
    "S": 31, "T": 45, "W": 130, "Y": 107, "V": 43,
}

_BLOSUM62 = {
    "A": [4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0],
    "R": [-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3],
    "N": [-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3],
    "D": [-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3],
    "C": [0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],
    "Q": [-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2],
    "E": [-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2],
    "G": [0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3],
    "H": [-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3],
    "I": [-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3],
    "L": [-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1],
    "K": [-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2],
    "M": [-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1],
    "F": [-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1],
    "P": [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2],
    "S": [1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2],
    "T": [0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0],
    "W": [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3],
    "Y": [-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1],
    "V": [0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4],
}

_CTDD_GROUPS = (
    ("RKEDQN", "GASTPHS", "CVLIMFW"),
    ("GASTPD", "NVEQIL", "MHKFRYW"),
    ("LIFWCMVY", "PATGS", "HQRKNED"),
    ("GASDT", "CPNVEQIL", "KMHFRYW"),
    ("KR", "ANCQGHILMFPSTWYV", "DE"),
    ("EALMQKRH", "VIYCWF", "GNPSD"),  # normalized below cleanly matching upstream
)
# Exact CTDD group tuple matching upstream 03-TasToxPred.py lines 406-442.
_CTDD_ALL_GROUPS = [
    group
    for prop_groups in (
        ("RKEDQN", "GASTPHY", "CLVIMFW"),
        ("GASDTPC", "NVEQIL", "MHKFRYW"),
        ("LIFWCMVY", "PATGS", "HQRKNED"),
        ("GASDT", "CPNVEQIL", "KMHFRYW"),
        ("KR", "ANCQGHILMFPSTWYV", "DE"),
        ("EALMQKRH", "VIYCWFT", "GNPSD"),
        ("ALFCGIVW", "RKQEND", "MSPTHY"),
    )
    for group in prop_groups
]

# Eisenberg consensus hydrophobicity scale for hydrophobic moment calculation.
_EISENBERG_HYDRO = {
    "A": 0.62, "C": 0.29, "D": -0.90, "E": -0.74, "F": 1.19,
    "G": 0.48, "H": -0.40, "I": 1.38, "K": -1.50, "L": 1.06,
    "M": 0.64, "N": -0.78, "P": 0.12, "Q": -0.85, "R": -2.53,
    "S": -0.18, "T": -0.05, "V": 1.08, "W": 0.81, "Y": 0.26,
}
_HYDROPHOBIC_RESIDUES = set("ACFILMVW")

# Paper Fig 4A / 03-TasToxPred.py exact feature sets & RF-selected feature counts per algorithm.
MODEL_FEATURE_MAP: dict[str, list[str]] = {
    "rf": ["blosum62", "ctdd", "dpc", "aac"],
    "ert": ["ctdd", "eaac", "gaac", "paac", "ctdc", "apaac", "z_scale"],
    "cab": ["blosum62", "aac", "ctdc", "ctdd", "tpc", "dde", "eaac"],
    "lgb": ["ctdc", "eaac", "gaac", "ctriad", "egaac", "binary"],
    "xgb": ["aac", "egaac", "ctdc", "gdpc", "blosum62", "dpc", "dde"],
    "svm": ["blosum62", "ctdd", "aac", "gtpc", "gaac"],
    "knn": ["ctdd", "binary", "ctriad", "gtpc", "apaac", "ctdc", "cksaap", "egaac"],
    "lr": ["tpc"],
    "adb": ["ctdc", "aac", "dpc", "binary", "tpc", "cksaap_k1"],
}

MODEL_FEATURE_COUNTS: dict[str, int] = {
    "rf": 439,
    "ert": 307,
    "cab": 213,
    "lgb": 391,
    "xgb": 105,
    "svm": 247,
    "knn": 422,
    "lr": 386,
    "adb": 133,
}

# Paper Fig 4A optimal SpepToxPred (Model 1) weights.
SPEPTOXPRED_WEIGHTS: dict[str, float] = {
    "rf": 0.3,
    "lgb": 0.1,
    "xgb": 0.2,
    "knn": 0.2,
    "lr": 0.2,
}


def validate_peptide(sequence: str, max_len: int = TOX_MAX_LEN, min_len: int = 1) -> str | None:
    """Clean and validate a peptide sequence of standard amino acids (`ACDEFGHIKLMNPQRSTVWY`)."""
    if not isinstance(sequence, str):
        return None
    seq = sequence.strip().upper()
    if len(seq) < min_len or len(seq) > max_len:
        return None
    if not all(aa in STANDARD_AA_SET for aa in seq):
        return None
    return seq


def parse_fasta_text(text: str) -> list[tuple[str, str]]:
    """Parse FASTA content into `(header, sequence)` tuples."""
    records: list[tuple[str, str]] = []
    header: str | None = None
    chunks: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(chunks).strip().upper()))
            header = line[1:].strip()
            chunks = []
        else:
            chunks.append(line)
    if header is not None:
        records.append((header, "".join(chunks).strip().upper()))
    return records


def read_fasta(path: str | Path) -> list[tuple[str, str]]:
    """Read a FASTA file into `(header, sequence)` tuples."""
    return parse_fasta_text(Path(path).read_text(encoding="utf-8"))


def validate_taste_pattern(pattern: str) -> str | None:
    """Validate a 5-character TastePepAI code (`0`, `1`, `x` for sour/sweet/bitter/salty/umami)."""
    if not isinstance(pattern, str):
        return None
    p = pattern.strip().lstrip(">").lower()
    if len(p) != 5 or not all(ch in "01x" for ch in p):
        return None
    return p


def parse_taste_patterns(pattern_str: str) -> list[str]:
    """Parse comma-separated taste patterns (single or multiple pattern mode)."""
    parts = [s.strip() for s in pattern_str.split(",") if s.strip()]
    if not parts:
        raise ValueError("Empty taste pattern.")
    cleaned: list[str] = []
    for part in parts:
        valid = validate_taste_pattern(part)
        if valid is None:
            raise ValueError(
                f"Invalid taste pattern {part!r}: must be 5 chars of '0', '1', or 'x' "
                "(sour, sweet, bitter, salty, umami)."
            )
        cleaned.append(valid)
    return cleaned


def match_taste_patterns(label_code: str, patterns: list[str]) -> bool:
    """Check whether a dataset `label_code` (e.g. 'x1xx1') matches any requested pattern."""
    for pattern in patterns:
        ok = True
        for i, ch in enumerate(pattern):
            if ch == "1" and label_code[i] != "1":
                ok = False
                break
            if ch == "0" and label_code[i] == "1":
                ok = False
                break
        if ok:
            return True
    return False


def partition_taste_peptides(
    records: list[tuple[str, str]], patterns: list[str]
) -> tuple[list[str], list[str]]:
    """Split taste peptides into `(positive_sequences, negative_sequences)` per paper Section 4.3.1."""
    use_negative = any("0" in p for p in patterns)
    positives: list[str] = []
    negatives: list[str] = []
    for label_code, seq in records:
        if match_taste_patterns(label_code, patterns):
            positives.append(seq)
        elif use_negative:
            negatives.append(seq)
    return positives, negatives


def taste_code_to_names(label_code: str) -> list[str]:
    """Convert a 5-char code (e.g. '1xxx1') to human-readable taste list."""
    return [name for ch, name in zip(label_code, TASTE_ORDER) if ch == "1"]


def encode_vae_sequences(sequences: list[str], max_len: int = VAE_MAX_LEN) -> np.ndarray:
    """One-hot encode peptide sequences into `(N, 14, 21)` float32 arrays."""
    out = np.zeros((len(sequences), max_len, VAE_NUM_TOKENS), dtype=np.float32)
    for i, seq in enumerate(sequences):
        padded = seq[:max_len].ljust(max_len, "X")
        for j, aa in enumerate(padded):
            out[i, j, VAE_AA_TO_INT.get(aa, 0)] = 1.0
    return out


def decode_vae_probs(probs: np.ndarray, min_len: int = 2) -> list[str]:
    """Argmax-decode `(N, 14, 21)` probability distributions into valid peptide sequences."""
    indices = np.argmax(probs, axis=-1)
    decoded: list[str] = []
    for row in indices:
        seq = "".join(INT_TO_VAE_AA[int(idx)] for idx in row).replace("X", "")
        if len(seq) >= min_len and all(aa in STANDARD_AA_SET for aa in seq):
            decoded.append(seq)
        else:
            decoded.append("")
    return decoded


def compute_aac(sequence: str, max_length: int = TOX_MAX_LEN) -> np.ndarray:
    padded = sequence[:max_length].ljust(max_length, "X")
    counts = Counter(padded)
    return np.array([counts[aa] / max_length for aa in STANDARD_AAS], dtype=np.float32)


def compute_dpc(sequence: str, max_length: int = TOX_MAX_LEN) -> np.ndarray:
    padded = sequence[:max_length].ljust(max_length, "X")
    vec = np.zeros(400, dtype=np.float32)
    for i in range(max_length - 1):
        idx = _DIPEPTIDE_TO_IDX.get(padded[i : i + 2])
        if idx is not None:
            vec[idx] += 1.0
    return vec / (max_length - 1)


def compute_tpc(sequence: str, max_length: int = TOX_MAX_LEN) -> np.ndarray:
    padded = sequence[:max_length].ljust(max_length, "X")
    vec = np.zeros(8000, dtype=np.float32)
    for i in range(max_length - 2):
        idx = _TRIPEPTIDE_TO_IDX.get(padded[i : i + 3])
        if idx is not None:
            vec[idx] += 1.0
    total = float(vec.sum())
    return vec / total if total > 0.0 else vec


def compute_gaac(sequence: str, max_length: int = TOX_MAX_LEN) -> np.ndarray:
    padded = sequence[:max_length].ljust(max_length, "X")
    vec = np.zeros(6, dtype=np.float32)
    for aa in padded:
        g = _GAAC_MAP.get(aa)
        if g is not None:
            vec[g] += 1.0
    return vec / max_length


def compute_gdpc(sequence: str, max_length: int = TOX_MAX_LEN) -> np.ndarray:
    padded = sequence[:max_length].ljust(max_length, "X")
    vec = np.zeros(36, dtype=np.float32)
    for i in range(max_length - 1):
        g1 = _GAAC_MAP.get(padded[i])
        g2 = _GAAC_MAP.get(padded[i + 1])
        if g1 is not None and g2 is not None:
            vec[g1 * 6 + g2] += 1.0
    return vec / (max_length - 1)


def compute_gtpc(sequence: str, max_length: int = TOX_MAX_LEN) -> np.ndarray:
    padded = sequence[:max_length].ljust(max_length, "X")
    vec = np.zeros(343, dtype=np.float32)
    for i in range(max_length - 2):
        g1 = _GTPC_MAP.get(padded[i])
        g2 = _GTPC_MAP.get(padded[i + 1])
        g3 = _GTPC_MAP.get(padded[i + 2])
        if g1 is not None and g2 is not None and g3 is not None:
            vec[g1 * 49 + g2 * 7 + g3] += 1.0
    total = float(vec.sum())
    return vec / total if total > 0.0 else vec


def compute_ctdc(sequence: str, max_length: int = TOX_MAX_LEN) -> np.ndarray:
    padded = sequence[:max_length].ljust(max_length, "X")
    vec = np.zeros(4, dtype=np.float32)
    for aa in padded:
        g = _CTD_MAP.get(aa)
        if g is not None:
            vec[g - 1] += 1.0
    return vec / max_length


def compute_ctdt(sequence: str, max_length: int = TOX_MAX_LEN) -> np.ndarray:
    padded = sequence[:max_length].ljust(max_length, "X")
    groups = [_CTD_MAP.get(aa, 0) for aa in padded]
    vec = np.zeros(len(_CTDT_TRANSITIONS), dtype=np.float32)
    for idx, (t1, t2) in enumerate(_CTDT_TRANSITIONS):
        count = sum(
            1
            for i in range(max_length - 1)
            if (groups[i] == t1 and groups[i + 1] == t2) or (groups[i] == t2 and groups[i + 1] == t1)
        )
        vec[idx] = count / (max_length - 1)
    return vec


def compute_ctdd(sequence: str) -> np.ndarray:
    n = max(1, len(sequence))
    return np.array(
        [sum(1 for aa in sequence if aa in group) / n for group in _CTDD_ALL_GROUPS],
        dtype=np.float32,
    )


def compute_ctriad(sequence: str, max_length: int = TOX_MAX_LEN) -> np.ndarray:
    padded = sequence[:max_length].ljust(max_length, "X")
    vec = np.zeros(512, dtype=np.float32)
    for i in range(max_length - 2):
        g1 = _CTRIAD_MAP.get(padded[i], 7)
        g2 = _CTRIAD_MAP.get(padded[i + 1], 7)
        g3 = _CTRIAD_MAP.get(padded[i + 2], 7)
        vec[g1 * 64 + g2 * 8 + g3] += 1.0
    return vec / (max_length - 2)


def compute_eaac(sequence: str, max_length: int = TOX_MAX_LEN, window_size: int = 5) -> np.ndarray:
    padded = sequence[:max_length].ljust(max_length, "X")
    out: list[float] = []
    for i in range(0, max_length - window_size + 1):
        counts = Counter(padded[i : i + window_size])
        out.extend(counts[aa] / window_size for aa in STANDARD_AAS)
    return np.array(out, dtype=np.float32)


def compute_egaac(sequence: str, max_length: int = TOX_MAX_LEN, window_size: int = 5) -> np.ndarray:
    padded = sequence[:max_length].ljust(max_length, "X")
    out: list[float] = []
    for i in range(0, max_length - window_size + 1):
        counts = Counter(padded[i : i + window_size])
        for group in _GAAC_GROUPS:
            out.append(sum(counts[aa] for aa in group) / window_size)
    return np.array(out, dtype=np.float32)


def compute_cksaap(sequence: str, k: int = 5, max_length: int = TOX_MAX_LEN) -> np.ndarray:
    padded = sequence[:max_length].ljust(max_length, "X")
    vec = np.zeros(400, dtype=np.float32)
    denom = max_length - k
    for i in range(denom):
        a1, a2 = AA_TO_IDX.get(padded[i]), AA_TO_IDX.get(padded[i + k])
        if a1 is not None and a2 is not None:
            vec[a1 * 20 + a2] += 1.0
    return vec / denom


def compute_binary(sequence: str, max_length: int = TOX_MAX_LEN) -> np.ndarray:
    padded = sequence[:max_length].ljust(max_length, "X")
    vec = np.zeros(max_length * 20, dtype=np.float32)
    for i, aa in enumerate(padded):
        idx = AA_TO_IDX.get(aa)
        if idx is not None:
            vec[i * 20 + idx] = 1.0
    return vec


def compute_blosum62(sequence: str, max_length: int = TOX_MAX_LEN) -> np.ndarray:
    padded = sequence[:max_length].ljust(max_length, "X")
    out: list[int] = []
    zero_pad = [0] * 20
    for aa in padded:
        out.extend(_BLOSUM62.get(aa, zero_pad))
    return np.array(out, dtype=np.float32)


def compute_dde(sequence: str, max_length: int = TOX_MAX_LEN) -> np.ndarray:
    padded = sequence[:max_length].ljust(max_length, "X")
    aa_counts = Counter(padded)
    actual_counts = Counter(padded[i : i + 2] for i in range(max_length - 1))
    out = np.full(400, -1.0, dtype=np.float32)
    for i, aa1 in enumerate(STANDARD_AAS):
        c1 = aa_counts[aa1]
        for j, aa2 in enumerate(STANDARD_AAS):
            dp = aa1 + aa2
            if dp in actual_counts:
                theo = (c1 * aa_counts[aa2]) / (max_length * max_length)
                if theo > 0.0:
                    out[i * 20 + j] = (actual_counts[dp] - theo) / theo
    return out


def compute_paac(
    sequence: str, max_length: int = TOX_MAX_LEN, lambda_: int = 5, w: float = 0.1
) -> np.ndarray:
    padded = sequence[:max_length].ljust(max_length, "X")
    aac = Counter(padded)
    paac = [aac[aa] / max_length for aa in STANDARD_AAS]
    for lag in range(1, lambda_ + 1):
        denom = max_length - lag
        h1 = sum((_PAAC_H1.get(padded[j], 0.0) - _PAAC_H1.get(padded[j + lag], 0.0)) ** 2 for j in range(denom)) / denom
        h2 = sum((_PAAC_H2.get(padded[j], 0.0) - _PAAC_H2.get(padded[j + lag], 0.0)) ** 2 for j in range(denom)) / denom
        paac.append(w * (h1 + h2))
    return np.array(paac, dtype=np.float32) / (1.0 + w * lambda_ * 2.0)


def compute_apaac(
    sequence: str, max_length: int = TOX_MAX_LEN, lambda_: int = 5, w: float = 0.1
) -> np.ndarray:
    padded = sequence[:max_length].ljust(max_length, "X")
    aac = compute_aac(padded, max_length).tolist()
    corr: list[float] = []
    for lag in range(1, lambda_ + 1):
        denom = max_length - lag
        h = (
            sum((_PAAC_H1.get(padded[j], 0.0) - _PAAC_H1.get(padded[j + lag], 0.0)) ** 2 for j in range(denom))
            / denom
        )
        l_corr = (
            sum((_PAAC_H2.get(padded[j], 0.0) - _PAAC_H2.get(padded[j + lag], 0.0)) ** 2 for j in range(denom))
            / denom
        )
        m = sum((_APAAC_M.get(padded[j], 0) - _APAAC_M.get(padded[j + lag], 0)) ** 2 for j in range(denom)) / denom
        corr.append(w * (h + l_corr + m))
    return np.array(aac + corr, dtype=np.float32) / (1.0 + w * lambda_ * 3.0)


def compute_z_scale(sequence: str, max_length: int = TOX_MAX_LEN) -> np.ndarray:
    padded = sequence[:max_length].ljust(max_length, "X")
    out: list[float] = []
    zero_pad = (0.0, 0.0, 0.0)
    for aa in padded:
        out.extend(_Z_SCALES.get(aa, zero_pad))
    return np.array(out, dtype=np.float32)


_DESCRIPTOR_FUNCS = {
    "aac": compute_aac,
    "dpc": compute_dpc,
    "tpc": compute_tpc,
    "gaac": compute_gaac,
    "gdpc": compute_gdpc,
    "gtpc": compute_gtpc,
    "ctdc": compute_ctdc,
    "ctdt": compute_ctdt,
    "ctdd": compute_ctdd,
    "ctriad": compute_ctriad,
    "eaac": compute_eaac,
    "egaac": compute_egaac,
    "cksaap": lambda s: compute_cksaap(s, k=5),
    "cksaap_k1": lambda s: compute_cksaap(s, k=1),
    "binary": compute_binary,
    "blosum62": compute_blosum62,
    "dde": compute_dde,
    "paac": compute_paac,
    "apaac": compute_apaac,
    "z_scale": compute_z_scale,
}


def compute_model_features(sequence: str, model_name: str) -> np.ndarray:
    """Compute concatenated raw sequence feature vector for a given SpepToxPred model."""
    seq = sequence.strip().upper()
    parts = [_DESCRIPTOR_FUNCS[desc](seq) for desc in MODEL_FEATURE_MAP[model_name]]
    return np.concatenate(parts).astype(np.float32)


def compute_model_feature_matrix(sequences: list[str], model_name: str) -> np.ndarray:
    """Compute `(N, D)` float32 feature matrix for a batch of peptides."""
    if not sequences:
        dim = sum(len(_DESCRIPTOR_FUNCS[d]("A")) for d in MODEL_FEATURE_MAP[model_name])
        return np.empty((0, dim), dtype=np.float32)
    return np.vstack([compute_model_features(seq, model_name) for seq in sequences]).astype(np.float32)


def nw_similarity(seq1: str, seq2: str) -> float:
    """Enhanced Needleman-Wunsch similarity percentage (`0..100`) per paper Section 4.3.3."""
    from Bio import Align

    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -0.5
    aligner.extend_gap_score = -0.1
    max_len = max(len(seq1), len(seq2))
    if max_len == 0:
        return 0.0
    score = float(aligner.score(seq1, seq2))
    return (score / (2.0 * max_len)) * 100.0


def cluster_sequences_nw(candidates: list[dict], threshold: float = 70.0) -> list[dict]:
    """Graph-based hierarchical clustering via Needleman-Wunsch homology (`>= 70%` similarity)."""
    n = len(candidates)
    if n <= 1:
        return list(candidates)

    adj: list[list[int]] = [[] for _ in range(n)]
    sim_cache: dict[tuple[int, int], float] = {}
    for i in range(n):
        s1 = candidates[i]["sequence"]
        for j in range(i + 1, n):
            sim = nw_similarity(s1, candidates[j]["sequence"])
            sim_cache[(i, j)] = sim
            sim_cache[(j, i)] = sim
            if sim >= threshold:
                adj[i].append(j)
                adj[j].append(i)

    visited = [False] * n
    representatives: list[dict] = []
    for start in range(n):
        if visited[start]:
            continue
        comp: list[int] = []
        queue = deque([start])
        visited[start] = True
        while queue:
            u = queue.popleft()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    queue.append(v)

        if len(comp) == 1:
            rep = dict(candidates[comp[0]])
            rep["cluster_size"] = 1
            representatives.append(rep)
            continue

        best_idx = comp[0]
        best_avg = float("-inf")
        for u in comp:
            avg_sim = sum(sim_cache[(u, v)] for v in comp if v != u) / (len(comp) - 1)
            if avg_sim > best_avg:
                best_avg = avg_sim
                best_idx = u
        rep = dict(candidates[best_idx])
        rep["cluster_size"] = len(comp)
        representatives.append(rep)

    return representatives


def peptide_physchem(sequence: str) -> dict[str, float]:
    """Compute multidimensional physicochemical properties per paper Section 4.3.5."""
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    seq = sequence.strip().upper()
    n = max(1, len(seq))
    pa = ProteinAnalysis(seq)
    mw = float(pa.molecular_weight())
    charge = float(pa.charge_at_pH(7.0))
    helix, turn, sheet = pa.secondary_structure_fraction()
    ext_red, ext_ox = pa.molar_extinction_coefficient()

    counts = Counter(seq)
    aliphatic_index = (
        100.0 * (counts["A"] + 2.9 * counts["V"] + 3.9 * (counts["I"] + counts["L"])) / n
    )
    hydrophobic_ratio = sum(1 for aa in seq if aa in _HYDROPHOBIC_RESIDUES) / n

    angle = math.radians(100.0)
    cos_sum = sum(_EISENBERG_HYDRO.get(aa, 0.0) * math.cos(i * angle) for i, aa in enumerate(seq))
    sin_sum = sum(_EISENBERG_HYDRO.get(aa, 0.0) * math.sin(i * angle) for i, aa in enumerate(seq))
    hydrophobic_moment = math.hypot(cos_sum, sin_sum) / n

    return {
        "length": int(len(seq)),
        "molecular_weight": round(mw, 2),
        "isoelectric_point": round(float(pa.isoelectric_point()), 4),
        "charge_at_ph7": round(charge, 4),
        "charge_density": round(charge / mw if mw > 0 else 0.0, 6),
        "gravy": round(float(pa.gravy()), 4),
        "aromaticity": round(float(pa.aromaticity()), 4),
        "instability_index": round(float(pa.instability_index()), 4),
        "aliphatic_index": round(aliphatic_index, 4),
        "hydrophobic_ratio": round(hydrophobic_ratio, 4),
        "hydrophobic_moment": round(hydrophobic_moment, 4),
        "helix_fraction": round(float(helix), 4),
        "turn_fraction": round(float(turn), 4),
        "sheet_fraction": round(float(sheet), 4),
        "extinction_reduced": int(ext_red),
        "extinction_oxidized": int(ext_ox),
    }


def peptide_stats(sequence: str) -> dict[str, float | int]:
    """Extract non-sensitive structural telemetry for live drift monitoring."""
    seq = validate_peptide(sequence)
    if seq is None:
        return {"seq_length": 0, "molecular_weight": 0.0, "charge_at_ph7": 0.0, "gravy": 0.0}
    props = peptide_physchem(seq)
    return {
        "seq_length": props["length"],
        "molecular_weight": props["molecular_weight"],
        "charge_at_ph7": props["charge_at_ph7"],
        "gravy": props["gravy"],
    }
