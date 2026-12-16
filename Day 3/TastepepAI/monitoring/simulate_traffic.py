"""Send peptide sequence requests to a running TastePepAI API for drift monitoring.

  python -m monitoring.simulate_traffic --url http://localhost:8000 --n 150
  python -m monitoring.simulate_traffic --url http://localhost:8000 --n 150 --drift

--drift sends strongly cationic/hydrophobic membrane-active peptide motifs near 22-25 AA
to shift sequence length, molecular weight, charge, GRAVY, and predicted toxicity.
"""
import argparse
import random

import httpx
import pandas as pd

DRIFT_PEPTIDES = [
    "KWKLFKKIGAVLKVLTTGLPALIS",
    "GIGKFLHSAKKFGKAFVGEIMNS",
    "KKKKKKKKKKKKKKKKKKKKKKK",
    "WWWWWWWWWWCCCCCCCCCCWWW",
    "RRRRRRRRRIIIIIIIIIILLLL",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--drift", action="store_true")
    args = ap.parse_args()

    rng = random.Random(0)
    seq_pool = pd.read_csv("data/prepared/tox_test.csv")["sequence"].tolist()
    with httpx.Client(base_url=args.url, timeout=30) as client:
        for _ in range(args.n):
            seq = rng.choice(DRIFT_PEPTIDES) if args.drift else rng.choice(seq_pool)
            r = client.post("/predict", json={"sequence": seq})
            r.raise_for_status()
    print(f"sent {args.n} {'drifted ' if args.drift else ''}peptides to {args.url}")


if __name__ == "__main__":
    main()
