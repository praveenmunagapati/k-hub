"""Compare live prediction telemetry (logs/predictions.jsonl) against the test set
and write an Evidently data-drift report to reports/drift.html.

Usage:  python -m monitoring.drift_report [--log logs/predictions.jsonl] [--tail 150] [--fail-on-drift]
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.features import molecule_stats
from src.predictor import Predictor

COLS = ["smiles_length", "atom_count", "mol_weight", "confidence", "taste"]


def reference_frame(model_dir="models") -> pd.DataFrame:
    test = pd.read_csv("data/prepared/test.csv")
    smiles_list = test["smiles"].astype(str).tolist()
    p = Predictor(model_dir)
    probs = p.predict_proba(smiles_list, canonicalize=False)
    stats = [molecule_stats(s) for s in smiles_list]
    return pd.DataFrame(
        {
            "smiles_length": [s["smiles_length"] for s in stats],
            "atom_count": [s["atom_count"] for s in stats],
            "mol_weight": [s["mol_weight"] for s in stats],
            "confidence": probs.max(axis=1).round(4),
            "taste": [p.labels[i] for i in probs.argmax(axis=1).tolist()],
        }
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="logs/predictions.jsonl")
    ap.add_argument("--tail", type=int, default=0, help="only the last N predictions")
    ap.add_argument("--fail-on-drift", action="store_true", help="exit 1 if >=50% of columns drift")
    args = ap.parse_args()

    current = pd.DataFrame([json.loads(line) for line in open(args.log)])[COLS]
    if args.tail:
        current = current.tail(args.tail)
    reference = reference_frame()[COLS]

    snapshot = Report([DataDriftPreset()]).run(current_data=current, reference_data=reference)
    Path("reports").mkdir(exist_ok=True)
    snapshot.save_html("reports/drift.html")
    print(f"compared {len(current)} live predictions with {len(reference)} reference molecules")

    drifted = None
    for m in snapshot.dict()["metrics"]:
        name, value = str(m.get("metric_name")), m.get("value")
        if name.startswith("DriftedColumnsCount"):
            drifted = value
            print(f"drifted columns: {int(value['count'])} of {len(COLS)} (share {value['share']:.2f})")
        elif name.startswith("ValueDrift"):
            col_name = name.split("column=")[1].split(",")[0]
            print(f"  {col_name:<15} p-value {value:.4f}" + ("  DRIFT" if value < 0.05 else ""))
    print("wrote reports/drift.html")

    if args.fail_on_drift and drifted and drifted["share"] >= 0.5:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
