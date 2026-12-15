"""Send molecular SMILES requests to a running FART API for drift monitoring.

  python -m monitoring.simulate_traffic --url http://localhost:8000 --n 150
  python -m monitoring.simulate_traffic --url http://localhost:8000 --n 150 --drift

--drift sends larger, structurally shifted molecules (polyethers, peptides,
macrolides, fluorinated aromatics) to trigger structural & confidence drift.
"""
import argparse
import random

import httpx
import pandas as pd

DRIFT_MOLECULES = [
    # Macrocyclic / large polyether & peptide-like molecules (MW >> FartDB mean)
    "CC(O)COCC(C)OCC(C)OCC(C)OCC(C)OCC(C)OCC(C)OCC(C)OCC(C)O",
    "CC(C)C[C@H](NC(=O)[C@H](Cc1ccccc1)NC(=O)[C@@H](N)CCC(=O)O)C(=O)N[C@@H](CC(C)C)C(=O)N[C@@H](Cc1ccc(O)cc1)C(=O)O",
    "Fc1c(F)c(F)c(C(=O)Nc2c(F)c(F)c(F)c(F)c2F)c(F)c1F",
    "CCCCCCCCCCCCCCCCCCCCCC(=O)OCC(COC(=O)CCCCCCCCCCCCCCCCC)OC(=O)CCCCCCCCCCCCCCCCC",
    "COc1cc2c(cc1OC)C(=O)C(CCc1ccc(OC)c(OC)c1)=Cc1cc(OC)c(OC)cc1-2",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--drift", action="store_true")
    args = ap.parse_args()

    rng = random.Random(0)
    smiles_pool = pd.read_csv("data/prepared/test.csv")["smiles"].tolist()
    with httpx.Client(base_url=args.url, timeout=30) as client:
        for _ in range(args.n):
            smi = rng.choice(DRIFT_MOLECULES) if args.drift else rng.choice(smiles_pool)
            r = client.post("/predict", json={"smiles": smi, "use_ensemble": False})
            r.raise_for_status()
    print(f"sent {args.n} {'drifted ' if args.drift else ''}molecules to {args.url}")


if __name__ == "__main__":
    main()
